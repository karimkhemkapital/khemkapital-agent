"""Chirurgie neuronale hors-ligne (profilage, permutation et cartes ``NeuronAttributionMap``).

Chemin:
    cli.py surgery -> probe_neurons() -> plan_neuron_layout() -> permute_model_neurons()
        -> export_surgery_bundle() (+ export_neuron_store())
        -> AttributionRegistry (agent/router.py) & RoleEngine (core/engine.py)

Contrats:
    - Permutation exacte des lignes/colonnes FFN préservant la fonction complète du modèle non quantifié.
    - Partitionnement contigu en tranches ``CORE`` (Tier 0), ``TASK`` (Tier 1) et ``DORMANT`` (Tier 2).

Math:
    - Neurones pivots protégés dans ``CORE``: colonnes aberrantes vérifiant ||W_down[:, j]||_2 > mu + 3 * sigma.
    - Évaluation de dégradation par perplexité: PPL = exp(NLL moyenne) sur chaque tranche.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from core.engine import AttributionController, MlpHandle, find_mlp_modules, measure_model_bytes
from core.runtime import LayerNeuronSlice, NeuronAttributionMap, NeuronTier, PrecisionTier, Role


def _role_key(role: Role | str) -> str:
    return role.value if isinstance(role, Role) else str(role)


def _tensor_dtype_bytes(dtype) -> int:
    import torch

    sizes = {
        torch.float32: 4,
        torch.float16: 2,
        torch.bfloat16: 2,
        torch.int8: 1,
        torch.uint8: 1,
    }
    return sizes.get(dtype, 2)


def _is_permutable_handle(h: MlpHandle) -> bool:
    import torch

    if h.kind not in ("gated_split", "mlp_2layer"):
        return False
    attrs = [a for a in (h.gate_attr, h.up_attr, h.down_attr) if a is not None]
    for name in attrs:
        lin = getattr(h.module, name, None)
        w = getattr(lin, "weight", None)
        if w is None or getattr(w, "quant_state", None) is not None:
            return False
        if w.ndim != 2 or w.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return False
    return True


def _neuron_slice_bytes(h: MlpHandle, count: int, precision: PrecisionTier) -> int:
    """Estimate storage bytes for ``count`` neurons across gate/up/down projections."""
    bpe = {
        PrecisionTier.UNLOADED: 0.0,
        PrecisionTier.NF4: 0.5,
        PrecisionTier.INT8: 1.0,
        PrecisionTier.FP16: 2.0,
        PrecisionTier.BF16: 2.0,
    }[precision]
    down = getattr(h.module, h.down_attr)
    hidden = int(getattr(down, "out_features", 0))
    n_mats = 3 if h.kind in ("gated_split", "gated_fused") else 2
    return int(round(n_mats * hidden * count * bpe))


@dataclass(frozen=True)
class NeuronProfile:
    """Accumulated per-layer, per-task neuron importance scores."""

    task_names: tuple[str, ...]
    scores: dict[str, list]       # task -> list[Tensor(intermediate_size)] in float32 CPU
    token_counts: dict[str, int]
    handles: tuple[MlpHandle, ...]


def probe_neurons(
    model,
    tokenizer,
    task_prompts: dict[str, list[str]],
    *,
    device=None,
    max_length: int | None = None,
    use_down_norm: bool = True,
) -> NeuronProfile:
    """Score every discovered FFN neuron across tasks using a single hook on ``down_proj``/``fc2`` input."""
    import torch

    if not task_prompts:
        raise ValueError("task_prompts must contain at least one task")

    handles = find_mlp_modules(model)
    if not handles:
        raise ValueError("No compatible MLP/FFN modules found in model")

    target_device = device if device is not None else getattr(model, "device", torch.device("cpu"))
    was_training = model.training
    model.eval()

    # Precompute column L2 norms of down_proj when available (unquantized weights).
    down_norms: list[torch.Tensor | None] = []
    for h in handles:
        if not use_down_norm:
            down_norms.append(None)
            continue
        down = getattr(h.module, h.down_attr, None)
        w = getattr(down, "weight", None)
        if (
            w is not None
            and getattr(w, "quant_state", None) is None
            and w.ndim == 2
            and w.dtype in (torch.float16, torch.bfloat16, torch.float32)
        ):
            with torch.no_grad():
                down_norms.append(w.detach().float().norm(dim=0).cpu())
        else:
            down_norms.append(None)

    task_names = tuple(task_prompts.keys())
    scores: dict[str, list[torch.Tensor]] = {}
    token_counts: dict[str, int] = {}

    for task in task_names:
        prompts = task_prompts[task]
        if not prompts:
            raise ValueError(f"Task '{task}' has no calibration prompts")

        accum = [torch.zeros(h.intermediate_size, dtype=torch.float64) for h in handles]
        seen_tokens = 0
        hook_handles = []

        def _make_hook(layer_i: int):
            def _hook(_mod, inputs):
                if not inputs:
                    return
                x = inputs[0]
                if not isinstance(x, torch.Tensor) or x.shape[-1] != handles[layer_i].intermediate_size:
                    return
                flat = x.detach().float().reshape(-1, x.shape[-1])
                accum[layer_i] += flat.abs().sum(dim=0).cpu().double()

            return _hook

        for i, h in enumerate(handles):
            down = getattr(h.module, h.down_attr)
            hook_handles.append(down.register_forward_pre_hook(_make_hook(i)))

        try:
            with torch.inference_mode():
                for prompt in prompts:
                    tok_kw = {"return_tensors": "pt"}
                    if max_length is not None:
                        tok_kw["truncation"] = True
                        tok_kw["max_length"] = int(max_length)
                    encoded = tokenizer(prompt, **tok_kw)
                    input_ids = encoded["input_ids"].to(target_device)
                    attention_mask = encoded.get("attention_mask")
                    if attention_mask is not None:
                        attention_mask = attention_mask.to(target_device)
                    model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                    seen_tokens += int(input_ids.numel())
        finally:
            for hh in hook_handles:
                hh.remove()

        denom = max(1, seen_tokens)
        layer_scores: list[torch.Tensor] = []
        for i, total in enumerate(accum):
            s = (total / denom).float()
            norm = down_norms[i]
            if norm is not None:
                s = s * norm
            layer_scores.append(s)
        scores[task] = layer_scores
        token_counts[task] = seen_tokens

    if was_training:
        model.train()

    return NeuronProfile(
        task_names=task_names,
        scores=scores,
        token_counts=token_counts,
        handles=tuple(handles),
    )


def plan_neuron_layout(
    model,
    profile: NeuronProfile,
    *,
    role: Role | str,
    core_ratio: float = 0.25,
    task_budget_ratio: float = 0.25,
    core_mode: str = "min",
    precision_core: PrecisionTier = PrecisionTier.FP16,
    precision_task: PrecisionTier = PrecisionTier.FP16,
    precision_dormant: PrecisionTier = PrecisionTier.NF4,
) -> tuple[dict[int, list[int]], dict[str, NeuronAttributionMap]]:
    """Build one contiguous neuron permutation per layer and matching per-task ``NeuronAttributionMap`` objects.

    Layout inside every permuted FFN layer:
        [ CORE (Tier 0) | TASK_0 bucket | TASK_1 bucket | ... | DORMANT tail ]
    """
    import torch

    if not (0.0 <= core_ratio <= 1.0):
        raise ValueError("core_ratio must be in [0, 1]")
    if not (0.0 <= task_budget_ratio <= 1.0):
        raise ValueError("task_budget_ratio must be in [0, 1]")
    if core_mode not in ("min", "mean"):
        raise ValueError("core_mode must be 'min' or 'mean'")

    role_id = _role_key(role)
    handles = profile.handles
    tasks = profile.task_names

    # Estimate non-FFN base weight bytes (embeddings, attention, norms, lm_head).
    total_model_bytes = measure_model_bytes(model)
    total_ffn_bytes = 0
    for h in handles:
        down = getattr(h.module, h.down_attr)
        w = getattr(down, "weight", None)
        bpe = _tensor_dtype_bytes(w.dtype) if w is not None else 2
        n_mats = 3 if h.kind in ("gated_split", "gated_fused") else 2
        total_ffn_bytes += n_mats * int(down.out_features) * h.intermediate_size * bpe
    base_bytes = max(0, total_model_bytes - total_ffn_bytes)

    permutations: dict[int, list[int]] = {}
    task_slices: dict[str, list[LayerNeuronSlice]] = {t: [] for t in tasks}

    for h in handles:
        width = h.intermediate_size
        stacked = []
        for t in tasks:
            vec = profile.scores[t][h.layer_idx].float()
            vmax = float(vec.max().item())
            stacked.append(vec / vmax if vmax > 0 else vec)
        mat = torch.stack(stacked, dim=0)  # [n_tasks, width]

        if core_mode == "min":
            core_score = mat.min(dim=0).values
        else:
            core_score = mat.mean(dim=0)

        n_core = min(width, max(0, int(round(width * core_ratio))))
        # Pin statistical outlier hub neurons (||W_down[:, j]||_2 > mean + 3*std) inside CORE.
        pinned_hubs: list[int] = []
        if n_core > 0:
            down_mod = getattr(h.module, h.down_attr, None)
            dw = getattr(down_mod, "weight", None)
            if dw is not None and getattr(dw, "quant_state", None) is None and dw.ndim == 2 and dw.dtype in (torch.float16, torch.bfloat16, torch.float32):
                with torch.no_grad():
                    col_norms = dw.detach().float().norm(dim=0).cpu()
                cn_mean = float(col_norms.mean().item())
                cn_std = float(col_norms.std(unbiased=False).item())
                outliers = torch.nonzero(col_norms > (cn_mean + 3.0 * cn_std), as_tuple=False).flatten()
                if outliers.numel() > 0:
                    order = torch.argsort(col_norms[outliers], descending=True)
                    pinned_hubs = outliers[order[:n_core]].tolist()
        pinned_set = set(pinned_hubs)
        order_core = [j for j in torch.argsort(core_score, descending=True).tolist() if j not in pinned_set]
        core_idx = pinned_hubs + order_core[: max(0, n_core - len(pinned_hubs))]
        remaining = order_core[max(0, n_core - len(pinned_hubs)) :]

        # Assign every remaining neuron to its strongest task (deterministic tie-break).
        buckets: dict[str, list[int]] = {t: [] for t in tasks}
        if remaining:
            rem_t = torch.tensor(remaining, dtype=torch.long)
            rem_scores = mat[:, rem_t]  # [n_tasks, len(remaining)]
            owners = torch.argmax(rem_scores, dim=0).tolist()
            for pos, neuron_j in enumerate(remaining):
                buckets[tasks[owners[pos]]].append(neuron_j)
            # Sort each task bucket internally by descending importance for that task.
            for ti, t in enumerate(tasks):
                buckets[t].sort(key=lambda j, _ti=ti: float(mat[_ti, j].item()), reverse=True)

        perm = list(core_idx)
        bucket_ranges: dict[str, tuple[int, int]] = {}
        max_task_keep = max(0, int(round(width * task_budget_ratio)))

        # Active sub-bucket for each task sits contiguously at the start of its bucket.
        active_ranges: dict[str, tuple[int, int]] = {}
        dormant_tail: list[int] = []
        for t in tasks:
            b = buckets[t]
            keep = min(len(b), max_task_keep)
            start = len(perm)
            perm.extend(b[:keep])
            active_ranges[t] = (start, keep)
            bucket_ranges[t] = (start, keep)
            dormant_tail.extend(b[keep:])
        tail_start = len(perm)
        perm.extend(dormant_tail)
        tail_count = len(dormant_tail)

        assert len(perm) == width
        permutations[h.layer_idx] = perm

        for t in tasks:
            layer_list = task_slices[t]
            if n_core > 0:
                layer_list.append(
                    LayerNeuronSlice(
                        layer_idx=h.layer_idx,
                        kind="ffn",
                        tier=NeuronTier.CORE,
                        offset=0,
                        count=n_core,
                        precision=precision_core,
                        byte_size=_neuron_slice_bytes(h, n_core, precision_core),
                    )
                )
            for other_t in tasks:
                start, count = active_ranges[other_t]
                if count <= 0:
                    continue
                tier = NeuronTier.TASK if other_t == t else NeuronTier.DORMANT
                prec = precision_task if other_t == t else precision_dormant
                layer_list.append(
                    LayerNeuronSlice(
                        layer_idx=h.layer_idx,
                        kind="ffn",
                        tier=tier,
                        offset=start,
                        count=count,
                        precision=prec,
                        byte_size=_neuron_slice_bytes(h, count, prec),
                    )
                )
            if tail_count > 0:
                layer_list.append(
                    LayerNeuronSlice(
                        layer_idx=h.layer_idx,
                        kind="ffn",
                        tier=NeuronTier.DORMANT,
                        offset=tail_start,
                        count=tail_count,
                        precision=precision_dormant,
                        byte_size=_neuron_slice_bytes(h, tail_count, precision_dormant),
                    )
                )

    maps = {
        t: NeuronAttributionMap(
            role=role_id,
            task_signature=t,
            slices=tuple(task_slices[t]),
            base_weight_bytes=base_bytes,
        )
        for t in tasks
    }
    return permutations, maps


def permute_model_neurons(model, permutations: dict[int, list[int]]) -> int:
    """Apply neuron permutations in place on unquantized FFN layers (exact function preservation).

    Returns the number of layers permuted.
    """
    import torch

    handles = find_mlp_modules(model)
    permuted = 0
    with torch.no_grad():
        for h in handles:
            perm = permutations.get(h.layer_idx)
            if perm is None:
                continue
            if not _is_permutable_handle(h):
                continue
            if len(perm) != h.intermediate_size:
                raise ValueError(
                    f"Layer {h.layer_idx}: permutation length {len(perm)} != width {h.intermediate_size}"
                )
            if h.kind == "gated_split":
                gate = getattr(h.module, h.gate_attr)
                up = getattr(h.module, h.up_attr)
                down = getattr(h.module, h.down_attr)
                idx_t = torch.tensor(perm, dtype=torch.long, device=gate.weight.device)
                gate.weight.copy_(gate.weight.index_select(0, idx_t))
                if gate.bias is not None:
                    gate.bias.copy_(gate.bias.index_select(0, idx_t))
                up.weight.copy_(up.weight.index_select(0, idx_t))
                if up.bias is not None:
                    up.bias.copy_(up.bias.index_select(0, idx_t))
                down.weight.copy_(down.weight.index_select(1, idx_t))
                permuted += 1
            elif h.kind == "mlp_2layer":
                fc1 = getattr(h.module, h.up_attr)
                fc2 = getattr(h.module, h.down_attr)
                idx_t = torch.tensor(perm, dtype=torch.long, device=fc1.weight.device)
                fc1.weight.copy_(fc1.weight.index_select(0, idx_t))
                if fc1.bias is not None:
                    fc1.bias.copy_(fc1.bias.index_select(0, idx_t))
                fc2.weight.copy_(fc2.weight.index_select(1, idx_t))
                permuted += 1
    return permuted


def evaluate_perplexity(
    model,
    tokenizer,
    prompts: list[str],
    *,
    device=None,
    max_length: int | None = None,
) -> float:
    """Compute token-weighted perplexity across ``prompts`` for quality verification."""
    import torch

    target_device = device if device is not None else getattr(model, "device", torch.device("cpu"))
    was_training = model.training
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    with torch.inference_mode():
        for prompt in prompts:
            tok_kw = {"return_tensors": "pt"}
            if max_length is not None:
                tok_kw["truncation"] = True
                tok_kw["max_length"] = int(max_length)
            encoded = tokenizer(prompt, **tok_kw)
            input_ids = encoded["input_ids"].to(target_device)
            if input_ids.shape[1] < 2:
                continue
            out = model(input_ids=input_ids, labels=input_ids, use_cache=False)
            n_tok = int(input_ids.shape[1] - 1)
            total_nll += float(out.loss.item()) * n_tok
            total_tokens += n_tok
    if was_training:
        model.train()
    if total_tokens == 0:
        return float("nan")
    return float(math.exp(min(50.0, total_nll / total_tokens)))


def measure_sparsity_curve(
    model,
    tokenizer,
    prompts: list[str],
    candidates: list[tuple[str, NeuronAttributionMap | None]],
    *,
    device=None,
    max_length: int | None = None,
) -> list[dict]:
    """Evaluate real perplexity and active FFN bytes across candidate attribution maps."""
    ctrl = AttributionController(model)
    results: list[dict] = []
    try:
        for label, attr in candidates:
            info = ctrl.apply(attr)
            ppl = evaluate_perplexity(model, tokenizer, prompts, device=device, max_length=max_length)
            results.append(
                {
                    "label": label,
                    "perplexity": round(ppl, 4),
                    "active_slice_bytes": 0 if attr is None else attr.active_slice_bytes,
                    "total_vram_bytes": measure_model_bytes(model) if attr is None else attr.total_vram_bytes,
                    "layers_sliced": info["layers_sliced"],
                    "layers_masked": info["layers_masked"],
                }
            )
    finally:
        ctrl.restore()
    return results


def export_surgery_bundle(
    out_dir: str | Path,
    model,
    *,
    role: Role | str,
    permutations: dict[int, list[int]],
    maps: dict[str, NeuronAttributionMap],
    save_weights: bool = True,
) -> Path:
    """Export attribution maps, surgery manifest and optional permuted weights."""
    root = Path(out_dir)
    maps_dir = root / "maps"
    maps_dir.mkdir(parents=True, exist_ok=True)

    map_files: dict[str, str] = {}
    for task, attr in maps.items():
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in task)
        path = maps_dir / f"{safe}.json"
        attr.save_json(path)
        map_files[task] = str(path.relative_to(root))

    weights_file: str | None = None
    if save_weights:
        state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        try:
            from safetensors.torch import save_file

            w_path = root / "model_permuted.safetensors"
            save_file(state, str(w_path))
            weights_file = w_path.name
        except Exception:
            import torch

            w_path = root / "model_permuted.pt"
            torch.save(state, w_path)
            weights_file = w_path.name

    manifest = {
        "schema": "surgery_bundle_v1",
        "role": _role_key(role),
        "weights_file": weights_file,
        "maps": map_files,
        "permutations": {str(k): v for k, v in permutations.items()},
        "summary": {
            task: {
                "active_slice_bytes": attr.active_slice_bytes,
                "total_vram_bytes": attr.total_vram_bytes,
                "total_offload_bytes": attr.total_offload_bytes,
            }
            for task, attr in maps.items()
        },
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path
