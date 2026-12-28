"""Routeur et contrôleur d'attention neuronale dynamique sur les couches FFN (compatible graphes CUDA).

Chemin:
    ZurekPointerMembrane.role_uncertainty(role) -> NeuronAttentionController.prepare_budget(unc)
        -> attach() -> forward hooks FFN (masque / sparse / sparse_nf4) -> detach()
        -> measure_flops_ratio() -> Membrane.record_neuron_budget() & Feedback.generation()

Contrats:
    - Toute variation |unc - last_unc| < ``budget_hysteresis`` sans changement de layout évite une recapture CUDA.
    - Les neurones protégés à zéro (``_protected_zero``) restent strictement masqués et validés dans ``[0, width)``.
    - ``top_mass`` doit appartenir à ``(0, 1]``; lève ``ValueError`` sinon.

Math:
    - Fraction active: frac = clamp(base_active_fraction + uncertainty_gain * max(0, unc), 0, 1).
    - Nombre de clusters actifs: k = min(n, max(1, min_active_clusters, ceil(frac * n))) (ou sélection top-mass cumulative).
    - Supporte également le seuillage TEAL (magnitude) et CATS (|act| symétrique).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from core.engine import MlpHandle, find_mlp_modules
from core.runtime import LayerNeuronSlice, NeuronAttributionMap, NeuronTier, PrecisionTier


@dataclass(frozen=True)
class NeuronCluster:
    """One contiguous FFN neuron cluster with its normalized attention key."""

    layer_idx: int
    cluster_idx: int
    offset: int
    count: int


@dataclass(frozen=True)
class NeuronAttentionConfig:
    cluster_size: int = 256
    base_active_fraction: float = 0.50     # fraction of neurons/clusters kept when uncertainty is low
    uncertainty_gain: float = 0.75         # extra fraction per unit of membrane sigma^2
    temperature: float = 1.0               # softmax temperature for cluster attention weights
    min_active_clusters: int = 1
    top_mass: float | None = None          # optional nucleus cutoff in (0, 1]; None = use fraction
    gate_by_attention: bool = False        # if True, scale active clusters by normalized attention weight
    mode: str = "contextual"               # "contextual" (per-neuron |x|*||W_down||) | "cluster" (dot-product blocks)
    execution_mode: str = "auto"           # "auto" | "sparse" | "sparse_nf4" (NVRTC u2_64 kernel) | "mask" (CUDA Graph)
    budget_hysteresis: float = 0.05        # ignore uncertainty changes smaller than this to avoid redundant CUDA Graph recaptures
    teal_sparsity: float = 0.0
    cats_threshold: float = 0.0            # optional CATS symmetric |act| threshold (>0 applies sparse_silu_threshold)
    cache_aware: bool = True               # use cache_aware_select when a resident cluster/neuron mask is registered


@dataclass
class _LayerStats:
    steps: int = 0
    active_fraction_sum: float = 0.0
    entropy_sum: float = 0.0
    expansions: int = 0
    last_active_indices: list[int] = field(default_factory=list)


def _dequantize_if_needed(weight, out_dtype):
    """Dequantize bitsandbytes 4-bit weights cleanly when calibrating cluster keys."""
    qs = getattr(weight, "quant_state", None)
    if qs is not None:
        import bitsandbytes.functional as bnb_f

        return bnb_f.dequantize_4bit(weight.data, qs).to(dtype=out_dtype)
    return weight.detach().to(dtype=out_dtype)


class NeuronAttentionRouter:
    """Scaled dot-product attention router over FFN neuron clusters of any causal LM."""

    def __init__(self, model, config: NeuronAttentionConfig | None = None):
        import torch

        self.model = model
        self.config = config or NeuronAttentionConfig()
        self.handles: list[MlpHandle] = find_mlp_modules(model)
        self.device = getattr(model, "device", torch.device("cpu"))
        self.clusters: dict[int, list[NeuronCluster]] = {}
        self.keys: dict[int, torch.Tensor] = {}          # layer_idx -> [num_clusters, key_dim] (L2-normalized)
        self.down_norms: dict[int, torch.Tensor] = {}    # layer_idx -> [intermediate_size] L2 column norms of W_down
        self._stats: dict[int, _LayerStats] = {}
        self._protected_zero: dict[int, list[int]] = {}  # optional permanently-zeroed repaired columns
        self._resident_masks: dict[int, object] = {}     # optional VRAM residency masks for cache_aware_select
        self.calibrate_from_weights()

    def set_resident_mask(self, layer_idx: int, resident_mask) -> None:
        """Register a boolean VRAM-residency mask (per cluster or per neuron) for ``cache_aware_select``."""
        self._resident_masks[int(layer_idx)] = resident_mask

    def set_protected_zero_neurons(self, layer_idx: int, neuron_indices: list[int]) -> None:
        """Keep repaired/ablated neuron columns strictly at 0.0 during dynamic attention masking."""
        idx = int(layer_idx)
        width = next((h.intermediate_size for h in self.handles if h.layer_idx == idx), None)
        values = sorted(set(map(int, neuron_indices)))
        if width is None or any(i < 0 or i >= width for i in values):
            raise ValueError(f"Invalid protected neuron in layer {idx} of width {width}")
        self._protected_zero[idx] = values

    def load_protected_from_patch(self, patch_json_path: str, *, only_zeroed: bool = True) -> int:
        """Load zeroed FFN column indices from a surgery ``patch.json`` (supports ``contrastive_patch_v1``).

        When ``only_zeroed=True`` (default), skips non-zero dampening/inversion patches (e.g. ``alpha=-0.5``)
        so only ablated columns (``alpha == 0.0``) are locked to ``0.0`` at runtime.
        """
        import json
        from pathlib import Path

        data = json.loads(Path(patch_json_path).read_text(encoding="utf-8"))
        if only_zeroed and "alpha" in data:
            try:
                if float(data["alpha"]) != 0.0:
                    return 0
            except (TypeError, ValueError):
                pass
        items = data.get("culprits") if isinstance(data.get("culprits"), list) else data.get("neurons", [])
        by_layer: dict[int, list[int]] = {}
        count = 0
        for item in items:
            lidx = item.get("layer_idx") if "layer_idx" in item else item.get("layer")
            nidx = item.get("neuron_idx") if "neuron_idx" in item else item.get("neuron", item.get("index"))
            if lidx is not None and nidx is not None:
                by_layer.setdefault(int(lidx), []).append(int(nidx))
                count += 1
        for lidx, idxs in by_layer.items():
            merged = sorted(set(self._protected_zero.get(lidx, [])) | set(idxs))
            self.set_protected_zero_neurons(lidx, merged)
        return count

    def apply_to_store(
        self,
        model,
        applier,
        role: str,
        task_signature: str,
        layer_queries: dict[int, object],
        *,
        uncertainty: float = 0.0,
        precision: PrecisionTier = PrecisionTier.NF4,
    ) -> dict:
        """Route neurons dynamically, update VRAM residency masks, and mount slices via ``NeuronStoreApplier``."""
        import torch

        attr_map = self.build_attribution_map(
            role,
            task_signature,
            layer_queries,
            uncertainty=uncertainty,
            precision=precision,
        )
        for lidx, cls_list in self.clusters.items():
            act_offsets = {s.offset for s in attr_map.active_slices_for(lidx, kind="ffn")}
            if act_offsets and cls_list:
                rmask = torch.tensor(
                    [c.offset in act_offsets for c in cls_list],
                    dtype=torch.bool,
                    device=self.device,
                )
                self.set_resident_mask(lidx, rmask)
        return applier(model, attr_map)

    def calibrate_from_weights(self) -> int:
        """Build L2-normalized cluster keys directly from ``W_gate``/``W_up``/``fc1`` rows (zero dataset needed)."""
        import torch
        import torch.nn.functional as F

        total_clusters = 0
        csize = max(1, int(self.config.cluster_size))

        with torch.no_grad():
            for h in self.handles:
                inter = h.intermediate_size
                clusters: list[NeuronCluster] = []
                cidx = 0
                for off in range(0, inter, csize):
                    cnt = min(csize, inter - off)
                    clusters.append(NeuronCluster(h.layer_idx, cidx, off, cnt))
                    cidx += 1
                self.clusters[h.layer_idx] = clusters

                # Contextual mode only needs W_down L2 column norms; skip dequantizing W_gate/W_up.
                if self.config.mode != "contextual":
                    proj = getattr(h.module, h.gate_attr if h.kind == "gated_split" else h.up_attr, None)
                    if proj is None or getattr(proj, "weight", None) is None:
                        continue
                    w = _dequantize_if_needed(proj.weight, torch.float32)
                    key_rows: list[torch.Tensor] = []
                    for c in clusters:
                        centroid = w[c.offset : c.offset + c.count, :].mean(dim=0)
                        key_rows.append(F.normalize(centroid, dim=0, eps=1e-8))
                    self.keys[h.layer_idx] = torch.stack(key_rows, dim=0).to(device=self.device, dtype=torch.float32)

                down = getattr(h.module, h.down_attr, None)
                if down is not None and getattr(down, "weight", None) is not None:
                    wd = _dequantize_if_needed(down.weight, torch.float32)
                    self.down_norms[h.layer_idx] = torch.linalg.vector_norm(wd, dim=0).to(device=self.device, dtype=torch.float32)
                self._stats[h.layer_idx] = _LayerStats()
                total_clusters += len(clusters)
        return total_clusters

    def calibrate_from_activations(self, model_inputs: list[dict], *, ema: float = 0.0) -> int:
        """Refine cluster keys using real hidden-state activation profiles from representative prompts."""
        import torch
        import torch.nn.functional as F

        for h in self.handles:
            self._ensure_layer_keys(h.layer_idx)
        acc: dict[int, list[torch.Tensor]] = {
            h.layer_idx: [torch.zeros(k.shape[0], device=self.device, dtype=torch.float64) for k in self.keys[h.layer_idx]]
            for h in self.handles
            if h.layer_idx in self.keys
        }
        norm_acc: dict[int, torch.Tensor] = {
            h.layer_idx: torch.zeros(len(self.clusters[h.layer_idx]), device=self.device, dtype=torch.float64)
            for h in self.handles
            if h.layer_idx in self.clusters
        }

        hooks = []
        for h in self.handles:
            if h.layer_idx not in self.keys:
                continue
            proj = getattr(h.module, h.gate_attr if h.kind == "gated_split" else h.up_attr)
            down = getattr(h.module, h.down_attr)
            latest_q = [None]

            def _mk_q(holder):
                def _hk(_m, inputs):
                    if inputs and isinstance(inputs[0], torch.Tensor):
                        holder[0] = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float()

                return _hk

            def _mk_a(lidx, holder):
                def _hk(_m, inputs):
                    q = holder[0]
                    if q is None or not inputs or not isinstance(inputs[0], torch.Tensor):
                        return
                    a = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).abs().float()
                    for c in self.clusters[lidx]:
                        w = a[:, c.offset : c.offset + c.count].mean(dim=1)  # [T]
                        acc[lidx][c.cluster_idx].add_((w.unsqueeze(1) * q).sum(dim=0).double())
                        norm_acc[lidx][c.cluster_idx] += w.sum().double()

                return _hk

            hooks.append(proj.register_forward_pre_hook(_mk_q(latest_q)))
            hooks.append(down.register_forward_pre_hook(_mk_a(h.layer_idx, latest_q)))

        updated = 0
        try:
            with torch.inference_mode():
                for batch in model_inputs:
                    self.model(**batch)
            for lidx, rows in acc.items():
                new_keys = []
                for cidx, vec in enumerate(rows):
                    denom = float(norm_acc[lidx][cidx].item())
                    if denom > 1e-8:
                        cand = F.normalize(vec.float() / denom, dim=0, eps=1e-8)
                        if ema > 0.0:
                            cand = F.normalize(ema * self.keys[lidx][cidx] + (1.0 - ema) * cand, dim=0, eps=1e-8)
                        new_keys.append(cand)
                        updated += 1
                    else:
                        new_keys.append(self.keys[lidx][cidx])
                self.keys[lidx] = torch.stack(new_keys, dim=0)
        finally:
            for hk in hooks:
                hk.remove()
        return updated

    def _ensure_layer_keys(self, layer_idx: int) -> None:
        if layer_idx in self.keys:
            return
        import torch
        import torch.nn.functional as F

        handles_by_idx = {h.layer_idx: h for h in self.handles}
        h = handles_by_idx.get(layer_idx)
        if h is None or layer_idx not in self.clusters:
            return
        proj = getattr(h.module, h.gate_attr if h.kind == "gated_split" else h.up_attr, None)
        if proj is None or getattr(proj, "weight", None) is None:
            return
        with torch.no_grad():
            w = _dequantize_if_needed(proj.weight, torch.float32)
            key_rows = [
                F.normalize(w[c.offset : c.offset + c.count, :].mean(dim=0), dim=0, eps=1e-8)
                for c in self.clusters[layer_idx]
            ]
            self.keys[layer_idx] = torch.stack(key_rows, dim=0).to(device=self.device, dtype=torch.float32)

    def score_clusters(self, layer_idx: int, query) -> tuple["object", float]:
        """Compute scaled dot-product attention probabilities over clusters and normalized entropy."""
        import torch
        import torch.nn.functional as F

        self._ensure_layer_keys(layer_idx)
        keys = self.keys[layer_idx]  # [C, D]
        q = query.detach().float()
        if q.ndim > 1:
            q = q.reshape(-1, q.shape[-1]).mean(dim=0)
        q = F.normalize(q, dim=0, eps=1e-8)
        scale = math.sqrt(float(keys.shape[1])) * max(float(self.config.temperature), 1e-4)
        logits = torch.mv(keys, q) / scale
        probs = torch.softmax(logits, dim=0)
        eps = 1e-12
        h = float(-(probs * torch.log(probs.clamp(min=eps))).sum().item())
        h_max = math.log(float(probs.numel())) if probs.numel() > 1 else 1.0
        norm_h = max(0.0, min(1.0, h / h_max)) if h_max > 0 else 0.0
        return probs, norm_h

    def select_clusters(
        self,
        layer_idx: int,
        query,
        *,
        uncertainty: float = 0.0,
    ) -> tuple[list[NeuronCluster], "object", float]:
        """Select active clusters for ``layer_idx`` guided by query attention and membrane uncertainty ``sigma^2``."""
        import torch

        probs, norm_h = self.score_clusters(layer_idx, query)
        clusters = self.clusters[layer_idx]
        n = len(clusters)

        if self.config.top_mass is not None and 0.0 < self.config.top_mass < 1.0:
            sorted_p, sorted_idx = torch.sort(probs, descending=True)
            target = min(1.0, float(self.config.top_mass) + self.config.uncertainty_gain * max(0.0, uncertainty))
            csum = torch.cumsum(sorted_p, dim=0)
            k = int((csum < target).sum().item()) + 1
            k = max(self.config.min_active_clusters, min(n, k))
            chosen_idx = sorted_idx[:k].tolist()
        else:
            frac = min(1.0, max(0.0, self.config.base_active_fraction + self.config.uncertainty_gain * max(0.0, uncertainty)))
            k = min(n, max(1, self.config.min_active_clusters, int(math.ceil(frac * n))))
            res_mask = self._resident_masks.get(layer_idx)
            if self.config.cache_aware and res_mask is not None and int(getattr(res_mask, "numel", lambda: 0)()) == n:
                from core.sparse_nf4_cuda import cache_aware_select

                sel_bool = cache_aware_select(probs, res_mask, top_k=k)
                chosen_idx = torch.nonzero(sel_bool, as_tuple=False).flatten().tolist()
            else:
                chosen_idx = torch.topk(probs, k=k).indices.tolist()

        chosen_idx.sort()
        st = self._stats[layer_idx]
        st.steps += 1
        st.active_fraction_sum += len(chosen_idx) / max(1, n)
        st.entropy_sum += norm_h
        base_k = max(self.config.min_active_clusters, min(n, int(math.ceil(self.config.base_active_fraction * n))))
        if len(chosen_idx) > base_k:
            st.expansions += 1
        st.last_active_indices = chosen_idx
        return [clusters[i] for i in chosen_idx], probs, norm_h

    def build_attribution_map(
        self,
        role: str,
        task_signature: str,
        layer_queries: dict[int, object],
        *,
        uncertainty: float = 0.0,
        precision: PrecisionTier = PrecisionTier.FP16,
    ) -> NeuronAttributionMap:
        """Emit an exact ``NeuronAttributionMap`` compatible with ``surgery/neuron_store.py``."""
        handles_by_idx = {h.layer_idx: h for h in self.handles}
        elem_bytes = {
            PrecisionTier.UNLOADED: 0,
            PrecisionTier.NF4: 0.5,
            PrecisionTier.INT8: 1,
            PrecisionTier.FP16: 2,
            PrecisionTier.BF16: 2,
        }.get(precision, 2)
        slices: list[LayerNeuronSlice] = []
        for lidx, q in sorted(layer_queries.items()):
            if lidx not in self.clusters:
                continue
            self._ensure_layer_keys(lidx)
            if lidx not in self.keys:
                continue
            h = handles_by_idx[lidx]
            n_proj = 3 if h.kind == "gated_split" else 2
            hidden = int(self.keys[lidx].shape[1])
            active, _probs, _ent = self.select_clusters(lidx, q, uncertainty=uncertainty)
            active_set = {c.cluster_idx for c in active}
            for c in self.clusters[lidx]:
                is_active = c.cluster_idx in active_set
                bs = int(round(n_proj * hidden * c.count * elem_bytes)) if is_active else 0
                slices.append(
                    LayerNeuronSlice(
                        layer_idx=lidx,
                        kind="ffn",
                        offset=c.offset,
                        count=c.count,
                        tier=NeuronTier.TASK if is_active else NeuronTier.DORMANT,
                        precision=precision if is_active else PrecisionTier.UNLOADED,
                        byte_size=bs,
                    )
                )
        return NeuronAttributionMap(
            role=str(role),
            task_signature=str(task_signature),
            slices=tuple(slices),
        )

    def stats(self) -> dict:
        out = {}
        total_steps = 0
        frac_sum = 0.0
        for lidx, st in sorted(self._stats.items()):
            if st.steps == 0:
                continue
            total_steps += st.steps
            avg_f = st.active_fraction_sum / st.steps
            frac_sum += avg_f
            out[str(lidx)] = {
                "steps": st.steps,
                "avg_active_fraction": round(avg_f, 4),
                "avg_entropy": round(st.entropy_sum / st.steps, 4),
                "expansions": st.expansions,
                "last_active_count": len(st.last_active_indices),
                "total_clusters": len(self.clusters[lidx]),
            }
        n_layers = len(out)
        return {
            "cluster_size": self.config.cluster_size,
            "base_active_fraction": self.config.base_active_fraction,
            "uncertainty_gain": self.config.uncertainty_gain,
            "mean_active_fraction": round(frac_sum / n_layers, 4) if n_layers else 0.0,
            "total_layer_steps": total_steps,
            "layers": out,
        }


class NeuronAttentionController:
    """CUDA-graph-safe reversible hook attaching ``NeuronAttentionRouter`` directly to a live causal LM.

    Works seamlessly inside Khemkapital Agent's ``ResidentDecode`` / ``SafeResidentDecode`` CUDA Graph capture
    and replay:
    - ``prepare_budget(uncertainty)`` runs ONCE before each request (outside graph capture) to compute
      the fixed per-layer ``k`` and pre-allocate static GPU masks (``protected_mask`` and, in cluster
      mode, ``cluster_basis``). It returns ``True`` only when ``k`` changed, signaling Khemkapital Agent to
      recapture cleanly; otherwise the existing CUDA Graph and KV prefix cache are reused in place.
    - During forward passes inside capture/replay, hooks execute pure static-shape tensor ops only
      (zero ``.item()``, zero host sync, zero Python branching on GPU tensors).
    - ``record_turn(num_tokens)`` updates layer statistics in Python once the request finishes.
    """

    def __init__(self, router: NeuronAttentionRouter, *, membrane=None):
        self.router = router
        self.membrane = membrane
        self._hooks = []
        self._saved_forwards = []
        self._sparse_layers: set[int] = set()
        self._sparse_nf4_downs: dict[int, object] = {}
        self._enabled = False
        self._active_k: dict[int, int] = {}
        self._active_k_clusters: dict[int, int] = {}
        self._prot_masks: dict[int, object] = {}
        self._cluster_basis: dict[int, object] = {}
        self._last_uncertainty: float | None = None
        self._prepared = False
        self._layout = None
        self._mass = None

    def _compute_k(self, inter: int, uncertainty: float) -> int:
        frac = min(
            1.0,
            max(
                0.0,
                self.router.config.base_active_fraction
                + self.router.config.uncertainty_gain * max(0.0, float(uncertainty)),
            ),
        )
        return max(1, min(inter, int(math.ceil(frac * inter))))

    def _compute_k_clusters(self, n_clusters: int, uncertainty: float) -> int:
        frac = min(
            1.0,
            max(
                0.0,
                self.router.config.base_active_fraction
                + self.router.config.uncertainty_gain * max(0.0, float(uncertainty)),
            ),
        )
        min_c = max(1, int(self.router.config.min_active_clusters))
        return min(n_clusters, max(min_c, int(math.ceil(frac * n_clusters))))

    def _build_prot_mask(self, lidx: int, inter: int, device):
        import torch

        prot = self.router._protected_zero.get(lidx)
        if not prot:
            return None
        m = torch.ones(inter, device=device, dtype=torch.float32)
        m[prot] = 0.0
        return m

    def _build_cluster_basis(self, lidx: int, inter: int, device):
        import torch

        clusters = self.router.clusters.get(lidx, [])
        if not clusters:
            return None
        basis = torch.zeros((len(clusters), inter), device=device, dtype=torch.float32)
        for c in clusters:
            basis[c.cluster_idx, c.offset : c.offset + c.count] = 1.0
        return basis

    def prepare_budget(self, uncertainty: float | None = None) -> bool:
        """Update static per-layer ``k`` budgets from ``uncertainty`` BEFORE graph capture.

        Returns ``True`` if any layer's active budget or protected mask changed (caller should
        call ``decoder.forget()`` so Khemkapital Agent recaptures with the new static shape).
        """
        if uncertainty is None:
            uncertainty = self.membrane.global_uncertainty() if self.membrane is not None else 0.0
        uncertainty = float(uncertainty)
        hyst = max(0.0, float(self.router.config.budget_hysteresis))
        # Skip unnecessary CUDA Graph recaptures when uncertainty shift is tiny.
        cfg = self.router.config
        is_contextual = cfg.mode == "contextual"
        if not is_contextual:
            for h in self.router.handles:
                self.router._ensure_layer_keys(h.layer_idx)
        layout = (repr(cfg), tuple((h.layer_idx, h.intermediate_size,
                    tuple(self.router._protected_zero.get(h.layer_idx, ())),
                    id(self.router._resident_masks.get(h.layer_idx)),
                    id(self.router.keys.get(h.layer_idx)), id(self.router.down_norms.get(h.layer_idx)))
                    for h in self.router.handles))
        changed = layout != self._layout
        if self._prepared and not changed and abs(uncertainty - self._last_uncertainty) < hyst:
            return False
        if changed:
            self._cluster_basis.clear()
            self._prot_masks.clear()
        mass = None
        if not is_contextual and cfg.top_mass is not None:
            if not 0 < cfg.top_mass <= 1:
                raise ValueError("top_mass must be in (0, 1]")
            mass = min(1., cfg.top_mass + cfg.uncertainty_gain * max(0., uncertainty))
        changed |= mass != self._mass
        self._mass = mass
        for h in self.router.handles:
            lidx = h.layer_idx
            if lidx not in self.router._stats:
                continue
            inter = h.intermediate_size
            dev = self.router.device
            if is_contextual:
                new_k = self._compute_k(inter, uncertainty)
                if self._active_k.get(lidx) != new_k:
                    self._active_k[lidx] = new_k
                    changed = True
            else:
                self.router._ensure_layer_keys(lidx)
                n_c = len(self.router.clusters.get(lidx, []))
                if n_c == 0:
                    continue
                new_kc = n_c if mass is not None else self._compute_k_clusters(n_c, uncertainty)
                if self._active_k_clusters.get(lidx) != new_kc:
                    self._active_k_clusters[lidx] = new_kc
                    changed = True
                if lidx not in self._cluster_basis:
                    basis = self._build_cluster_basis(lidx, inter, dev)
                    if basis is not None:
                        self._cluster_basis[lidx] = basis
                        changed = True
            new_prot = self.router._protected_zero.get(lidx)
            if new_prot and lidx not in self._prot_masks:
                self._prot_masks[lidx] = self._build_prot_mask(lidx, inter, dev)

        self._layout = layout
        self._last_uncertainty = uncertainty
        # Re-bind hooks cleanly only if budget changed while already attached.
        if changed and self._enabled:
            self.detach()
            self.attach()
        self._prepared = True
        return changed

    def record_turn(self, steps: int = 1) -> None:
        """Accumulate layer activation statistics once per completed turn (zero per-token sync)."""
        steps = max(1, int(steps))
        is_contextual = self.router.config.mode == "contextual"
        for h in self.router.handles:
            lidx = h.layer_idx
            st = self.router._stats.get(lidx)
            if st is None:
                continue
            inter = max(1, h.intermediate_size)
            if is_contextual:
                k = self._active_k.get(lidx, inter)
                base_k = self._compute_k(inter, 0.0)
                st.steps += steps
                st.active_fraction_sum += (k / inter) * steps
                if k > base_k:
                    st.expansions += steps
            else:
                n_c = max(1, len(self.router.clusters.get(lidx, [])))
                kc = self._active_k_clusters.get(lidx, n_c)
                base_kc = self._compute_k_clusters(n_c, 0.0)
                st.steps += steps
                st.active_fraction_sum += (kc / n_c) * steps
                if kc > base_kc:
                    st.expansions += steps

    def attach(self) -> None:
        import torch
        import torch.nn.functional as F

        if self._enabled:
            return
        if not self._prepared:
            self.prepare_budget()

        is_contextual = self.router.config.mode == "contextual"
        teal = self.router.config.teal_sparsity
        if not 0 <= teal < 1:
            raise ValueError("teal_sparsity must be in [0, 1)")
        def sparsify(module, args):
            from core.sparse_nf4_cuda import teal_magnitude
            return (teal_magnitude(args[0], teal), *args[1:]) if args else None
        self._sparse_layers.clear()
        temp = max(float(self.router.config.temperature), 1e-4)
        gate_by_attn = bool(self.router.config.gate_by_attention)

        for h in self.router.handles:
            lidx = h.layer_idx
            if not is_contextual and lidx not in self.router.keys:
                continue
            if is_contextual and lidx not in self.router._stats:
                continue
            proj = getattr(h.module, h.gate_attr if h.kind == "gated_split" else h.up_attr)
            down = getattr(h.module, h.down_attr)
            inter = h.intermediate_size
            prot_mask = self._prot_masks.get(lidx)
            n_vec = self.router.down_norms.get(lidx)
            if teal:
                self._hooks.append(h.module.register_forward_pre_hook(sparsify))
                self._hooks.append(down.register_forward_pre_hook(sparsify))
            holder = [None]

            def _mk_q(buf):
                def _hk(_m, inputs):
                    if inputs and isinstance(inputs[0], torch.Tensor):
                        buf[0] = inputs[0].detach()

                return _hk

            if is_contextual:
                k_val = int(self._active_k.get(lidx, inter))
                cats_thr = float(getattr(self.router.config, "cats_threshold", 0.0) or 0.0)
                exec_mode_ctx = str(self.router.config.execution_mode or "auto").lower()
                res_mask_ctx = self.router._resident_masks.get(lidx)
                use_ca_ctx = bool(
                    self.router.config.cache_aware
                    and res_mask_ctx is not None
                    and int(getattr(res_mask_ctx, "numel", lambda: 0)()) == inter
                )
                can_sparse_nf4 = False
                auto_sparse_profitable = (
                    exec_mode_ctx == "auto"
                    and k_val < inter
                    and (float(k_val) / max(1.0, float(inter))) <= 0.70
                    and getattr(getattr(down, "weight", None), "quant_state", None) is not None
                )
                if (
                    (exec_mode_ctx == "sparse_nf4" or auto_sparse_profitable)
                    and k_val < inter
                    and getattr(getattr(down, "weight", None), "device", torch.device("cpu")).type == "cuda"
                ):
                    from core.sparse_nf4_cuda import SparseNF4DownLinear, is_sparse_nf4_cuda_available

                    if is_sparse_nf4_cuda_available():
                        if lidx not in self._sparse_nf4_downs:
                            self._sparse_nf4_downs[lidx] = SparseNF4DownLinear.from_linear4bit(down)
                        can_sparse_nf4 = True

                if can_sparse_nf4:
                    sparse_down = self._sparse_nf4_downs[lidx]
                    had_fwd_d = "forward" in down.__dict__
                    orig_fwd_d = down.__dict__.get("forward")
                    native_down_fwd = down.forward
                    self._saved_forwards.append((down, had_fwd_d, orig_fwd_d))
                    self._sparse_layers.add(lidx)

                    def _mk_sparse_nf4_down(k_fixed, inter_w, norms_t, p_mask, s_down, orig_fn, c_thr, r_mask, use_ca):
                        from core.sparse_nf4_cuda import cache_aware_select, sparse_silu_threshold

                        def _down_fwd(x):
                            if x.shape[-1] != inter_w:
                                return orig_fn(x)
                            x_work = sparse_silu_threshold(x, c_thr) if c_thr > 0.0 else x
                            is_capturing = bool(torch.cuda.is_available() and torch.cuda.is_current_stream_capturing())
                            if not is_capturing and int(x_work.numel()) == inter_w:
                                flat_x = x_work.reshape(-1)
                                if p_mask is not None:
                                    pm = p_mask if p_mask.device == flat_x.device else p_mask.to(flat_x.device)
                                    flat_x = flat_x * pm.to(flat_x.dtype)
                                score = flat_x.detach().abs().float()
                                if norms_t is not None:
                                    nv = norms_t if norms_t.device == flat_x.device else norms_t.to(flat_x.device)
                                    score = score * nv
                                if p_mask is not None:
                                    score = score.masked_fill(pm == 0, -torch.inf)
                                if use_ca and r_mask is not None:
                                    act_idx = cache_aware_select(score, r_mask, top_k=k_fixed, return_indices=True)
                                else:
                                    act_idx = torch.topk(score, k=k_fixed, dim=-1).indices
                                out_1d = s_down.forward_active(flat_x, act_idx)
                                return out_1d.reshape(*x.shape[:-1], s_down.out_features)
                            # Batched prefill or CUDA-graph capture falls back to static-shape masked dense matmul.
                            score = x_work.detach().abs().float()
                            if norms_t is not None:
                                nv = norms_t if norms_t.device == x_work.device else norms_t.to(x_work.device)
                                score = score * nv
                            if p_mask is not None:
                                score = score.masked_fill(p_mask.to(x_work.device) == 0, -torch.inf)
                            idx = torch.topk(score, k=k_fixed, dim=-1).indices
                            mask = torch.zeros_like(x_work)
                            mask.scatter_(-1, idx, 1.0)
                            if p_mask is not None:
                                pm = p_mask if p_mask.device == x_work.device else p_mask.to(x_work.device)
                                mask = mask * pm.to(x_work.dtype)
                            return orig_fn(x_work * mask)

                        return _down_fwd

                    down.forward = _mk_sparse_nf4_down(
                        k_val, inter, n_vec, prot_mask, sparse_down, native_down_fwd, cats_thr, res_mask_ctx, use_ca_ctx
                    )
                    continue

                def _mk_ctx(k_fixed, inter_w, norms_t, p_mask, c_thr):
                    from core.sparse_nf4_cuda import sparse_silu_threshold

                    def _hk(_m, inputs):
                        if not inputs or not isinstance(inputs[0], torch.Tensor):
                            return None
                        x = inputs[0]
                        if x.shape[-1] != inter_w:
                            return None
                        if c_thr > 0.0:
                            x = sparse_silu_threshold(x, c_thr)
                        if k_fixed >= inter_w:
                            if p_mask is None:
                                return (x,) + inputs[1:] if c_thr > 0.0 else None
                            pm = p_mask if p_mask.device == x.device else p_mask.to(x.device)
                            return (x * pm.to(x.dtype),) + inputs[1:]
                        # Pure static-shape ops: 100% safe inside CUDA Graph capture & replay.
                        score = x.detach().abs().float()
                        if norms_t is not None:
                            nv = norms_t if norms_t.device == x.device else norms_t.to(x.device)
                            score = score * nv
                        if p_mask is not None:
                            score = score.masked_fill(p_mask.to(x.device) == 0, -torch.inf)
                        idx = torch.topk(score, k=k_fixed, dim=-1).indices
                        mask = torch.zeros_like(x)
                        mask.scatter_(-1, idx, 1.0)
                        if p_mask is not None:
                            pm = p_mask if p_mask.device == x.device else p_mask.to(x.device)
                            mask = mask * pm.to(x.dtype)
                        return (x * mask,) + inputs[1:]

                    return _hk

                self._hooks.append(down.register_forward_pre_hook(_mk_ctx(k_val, inter, n_vec, prot_mask, cats_thr)))
            else:
                kc_val = int(self._active_k_clusters.get(lidx, max(1, len(self.router.clusters.get(lidx, [])))))
                keys_t = self.router.keys[lidx]
                basis_t = self._cluster_basis.get(lidx)
                scale = math.sqrt(float(keys_t.shape[1])) * temp
                exec_mode = str(self.router.config.execution_mode or "auto").lower()
                can_sparse = (
                    exec_mode == "sparse" and not teal
                    and h.kind == "gated_split"
                    and hasattr(h.module, "act_fn")
                    and not hasattr(getattr(getattr(h.module, h.gate_attr), "weight", None), "quant_state")
                    and not hasattr(getattr(getattr(h.module, h.up_attr), "weight", None), "quant_state")
                    and not hasattr(getattr(down, "weight", None), "quant_state")
                )
                if can_sparse and basis_t is not None and kc_val < len(self.router.clusters.get(lidx, [])):
                    gate_m = getattr(h.module, h.gate_attr)
                    up_m = getattr(h.module, h.up_attr)
                    act_fn = h.module.act_fn
                    clusters_l = self.router.clusters[lidx]
                    had_fwd = "forward" in h.module.__dict__
                    orig_fwd = h.module.__dict__.get("forward")
                    self._saved_forwards.append((h.module, had_fwd, orig_fwd))
                    self._sparse_layers.add(lidx)

                    def _mk_sparse(kc_fixed, k_mat, cls_list, sc, p_mask, gm, um, dm, afn, gated):
                        width = max(c.count for c in cls_list)
                        columns = torch.tensor([[c.offset + j if j < c.count else 0 for j in range(width)]
                                                for c in cls_list], device=k_mat.device, dtype=torch.long)
                        valid = torch.tensor([[j < c.count for j in range(width)] for c in cls_list],
                                             device=k_mat.device)
                        def _sparse_fwd(x):
                            q = x.float()
                            q = F.normalize(q.reshape(-1, q.shape[-1]).mean(dim=0), dim=0, eps=1e-8)
                            km = k_mat if k_mat.device == q.device else k_mat.to(q.device)
                            logits = torch.mv(km, q) / sc
                            probs = torch.softmax(logits, dim=0)
                            weights, top_idx = torch.topk(probs, k=kc_fixed, dim=0)
                            idx_t = columns.index_select(0, top_idx).flatten()
                            mul = valid.index_select(0, top_idx)
                            if gated:
                                mul = mul * (weights * kc_fixed / weights.sum().clamp_min(1e-8))[:, None]
                            wg = gm.weight.index_select(0, idx_t)
                            bg = gm.bias.index_select(0, idx_t) if gm.bias is not None else None
                            wu = um.weight.index_select(0, idx_t)
                            bu = um.bias.index_select(0, idx_t) if um.bias is not None else None
                            wd = dm.weight.index_select(1, idx_t)
                            bd = dm.bias
                            h_act = afn(F.linear(x, wg, bg)) * F.linear(x, wu, bu)
                            h_act = h_act * mul.flatten().to(h_act.dtype)
                            if p_mask is not None:
                                pm = p_mask if p_mask.device == h_act.device else p_mask.to(h_act.device)
                                h_act = h_act * pm.index_select(0, idx_t).to(h_act.dtype)
                            return F.linear(h_act, wd, bd)

                        return _sparse_fwd

                    h.module.forward = _mk_sparse(
                        kc_val, keys_t, clusters_l, scale, prot_mask, gate_m, up_m, down, act_fn, gate_by_attn
                    )
                    continue

                def _mk_cls(kc_fixed, inter_w, k_mat, basis_mat, sc, p_mask, buf, gated):
                    def _hk(_m, inputs):
                        if not inputs or not isinstance(inputs[0], torch.Tensor) or buf[0] is None or basis_mat is None:
                            return None
                        x = inputs[0]
                        if x.shape[-1] != inter_w:
                            return None
                        # Pure static-shape cluster attention: zero .item(), zero Python loop.
                        q = buf[0].float()
                        q = F.normalize(q.reshape(-1, q.shape[-1]).mean(dim=0), dim=0, eps=1e-8)
                        km = k_mat if k_mat.device == q.device else k_mat.to(q.device)
                        bm = basis_mat if basis_mat.device == x.device else basis_mat.to(x.device)
                        logits = torch.mv(km, q) / sc
                        probs = torch.softmax(logits, dim=0)
                        weights, top_idx = torch.topk(probs, k=kc_fixed, sorted=True)
                        keep = torch.ones_like(weights)
                        if self._mass is not None and self._mass < 1:
                            minimum = max(1, self.router.config.min_active_clusters)
                            keep = ((weights.cumsum(0) - weights < self._mass) |
                                    (torch.arange(kc_fixed, device=x.device) < minimum)).float()
                        if gated:
                            weights = weights * keep
                            keep = weights * keep.sum() / weights.sum().clamp_min(1e-8)
                        mask = torch.mv(bm.t(), torch.zeros_like(probs).scatter(0, top_idx, keep))
                        if p_mask is not None:
                            pm = p_mask if p_mask.device == x.device else p_mask.to(x.device)
                            mask = mask * pm
                        return (x * mask.to(x.dtype),) + inputs[1:]

                    return _hk

                self._hooks.append(proj.register_forward_pre_hook(_mk_q(holder)))
                self._hooks.append(
                    down.register_forward_pre_hook(
                        _mk_cls(kc_val, inter, keys_t, basis_t, scale, prot_mask, holder, gate_by_attn)
                    )
                )

        self._enabled = True

    def measure_flops_ratio(self) -> dict[str, object]:
        """Report how many layers run truly sparse indexed matmuls and their active FLOPs ratio."""
        total_n = 0
        active_n = 0
        for h in self.router.handles:
            inter = h.intermediate_size
            total_n += inter
            if self.router.config.mode == "contextual":
                active_n += min(inter - len(self.router._protected_zero.get(h.layer_idx, ())), int(self._active_k.get(h.layer_idx, inter)))
            else:
                cls_list = self.router.clusters.get(h.layer_idx, [])
                kc = int(self._active_k_clusters.get(h.layer_idx, len(cls_list)))
                active_n += sum(c.count for c in cls_list[:kc]) if cls_list else inter
        sparse_active = len(self._sparse_layers)
        total_layers = len(self.router.handles)
        eff_ratio = (active_n / max(1, total_n)) if sparse_active > 0 else 1.0
        sparse_nf4_bytes = sum(int(sd.nbytes()) for sd in self._sparse_nf4_downs.values())
        return {
            "execution_mode": self.router.config.execution_mode,
            "sparse_layers": sparse_active,
            "total_layers": total_layers,
            "top_mass": self._mass,
            "teal_sparsity": self.router.config.teal_sparsity,
            "active_neurons": active_n,
            "resident_neurons": total_n,
            "active_neuron_fraction": round(active_n / max(1, total_n), 4),
            "executed_flops_ratio": round(eff_ratio, 4),
            "sparse_nf4_bytes": sparse_nf4_bytes,
        }

    def detach(self) -> None:
        for hk in self._hooks:
            hk.remove()
        self._hooks.clear()
        for mod, had_fwd, orig_fwd in self._saved_forwards:
            if had_fwd:
                mod.forward = orig_fwd
            elif "forward" in mod.__dict__:
                delattr(mod, "forward")
        self._saved_forwards.clear()
        self._enabled = False

    def __enter__(self) -> NeuronAttentionController:
        self.attach()
        return self

    def __exit__(self, *_) -> bool:
        self.detach()
        return False
