"""Moteur d'exécution multi-rôles reliant ``ResidencyManager``, graphes CUDA et rétroaction.

Chemin:
    CLI / API / UI / FractalAgent / Council -> RoleEngine.generate() [@observe_generation]
        -> _validate_role_vocab() -> AttributionController / NeuronStoreApplier
        -> NeuronAttentionController.prepare_budget(membrane.role_uncertainty(role))
        -> SafeResidentDecode (LLM_1 Ministral) | JetDecode (LLM_2 Jet-Nemotron)
        -> Constrained JSON DFA / exact_choice / _DegenerateLoopStopper
        -> Feedback.generation() (reçu matériel + latence p90 + growth p90) & ZurekPointerMembrane

Contrats:
    - Détection automatique de la géométrie d'attention (FULL, SLIDING_WINDOW, HYBRID_LINEAR) et des blocs MLP.
    - Validation stricte du vocabulaire tokenizer face aux dimensions embeddings/lm_head avant exécution.
    - ``_DegenerateLoopStopper`` stoppe en vol les boucles par répétition de n-grammes ou ``lz_compression_ratio < 0.22``.
    - Libération propre des poids/caches lors des bascules et erreurs; les tranches neuronales hors bornes ou chevauchantes lèvent ``ValueError``.

Math:
    - Entropie/variance de sortie sur les logits finaux complets: softmax -> logit_entropy_variance().
    - Budget neuronal effectif corrigé du ratio d'élagage NF4 réel: retained_width / original_width.
"""

from __future__ import annotations

import gc
import json
import logging
import sys
import threading
import warnings
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Callable


class _KnownOptionalNoticeFilter(logging.Filter):
    """Filter strictly known harmless optional-kernel startup notices without hiding real errors."""

    _PREFIXES = (
        "The fast path is not available because one of the required library is not installed.",
        "triton not found; flop counting will not work for triton kernels",
    )

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        return not any(p in msg for p in self._PREFIXES)


def _install_quiet_optional_filters() -> None:
    warnings.filterwarnings("ignore", message=".*_check_is_size.*", category=FutureWarning)
    flt = _KnownOptionalNoticeFilter()
    for name in ("transformers", "transformers.models", "torch.utils.flop_counter"):
        lg = logging.getLogger(name)
        if not any(isinstance(f, _KnownOptionalNoticeFilter) for f in lg.filters):
            lg.addFilter(flt)
        for h in lg.handlers:
            if not any(isinstance(f, _KnownOptionalNoticeFilter) for f in h.filters):
                h.addFilter(flt)
    try:
        import transformers.utils.logging as _tlog

        rlg = _tlog.get_logger()
        if not any(isinstance(f, _KnownOptionalNoticeFilter) for f in rlg.filters):
            rlg.addFilter(flt)
        for h in rlg.handlers:
            if not any(isinstance(f, _KnownOptionalNoticeFilter) for f in h.filters):
                h.addFilter(flt)
    except Exception:
        pass


_install_quiet_optional_filters()

import math
from core.alloc import (
    ActivationModel,
    TokenizerDensityTracker,
    adaptive_repetition_penalty,
    lz_compression_ratio,
)
from core.graph_decode import ResidentDecode, _prefill_views, _roll_update, precompute_nested_absmax
from core.runtime import (
    AttentionKind,
    MemoryBudget,
    MemoryBudgetError,
    NeuronAttributionMap,
    ResidencyManager,
    Role,
    RoleSpec,
    infer_attention_kind,
    infer_kv_bytes_per_token,
    infer_native_context,
)


def _role_key(role: Role | str) -> str:
    return role.value if isinstance(role, Role) else str(role)


def measure_model_bytes(model) -> int:
    """Total resident storage bytes of a model's parameters and buffers (including packed quantized weights)."""
    seen: set[int] = set()
    total = 0
    for tensor in list(model.parameters()) + list(model.buffers()):
        if tensor is None or not hasattr(tensor, "untyped_storage"):
            continue
        storage = tensor.untyped_storage()
        ptr = storage.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        total += int(storage.nbytes())
    return total


@dataclass(frozen=True)
class MlpHandle:
    """Structurally discovered feed-forward block inside any transformer layer."""

    layer_idx: int
    module: object
    kind: str                    # "gated_split" | "gated_fused" | "mlp_2layer"
    intermediate_size: int
    gate_attr: str | None = None
    up_attr: str | None = None
    down_attr: str | None = None


def find_mlp_modules(model) -> list[MlpHandle]:
    """Discover FFN/MLP blocks generically without hardcoding model class or layer names."""
    handles: list[MlpHandle] = []
    idx = 0
    for module in model.modules():
        if all(hasattr(module, name) for name in ("gate_proj", "up_proj", "down_proj")):
            w = getattr(module.gate_proj, "weight", None)
            if w is not None and hasattr(w, "shape") and len(w.shape) >= 1:
                handles.append(
                    MlpHandle(
                        layer_idx=idx,
                        module=module,
                        kind="gated_split",
                        intermediate_size=int(module.down_proj.in_features),
                        gate_attr="gate_proj",
                        up_attr="up_proj",
                        down_attr="down_proj",
                    )
                )
                idx += 1
        elif hasattr(module, "gate_up_proj") and hasattr(module, "down_proj"):
            handles.append(
                MlpHandle(
                    layer_idx=idx,
                    module=module,
                    kind="gated_fused",
                    intermediate_size=int(module.down_proj.in_features),
                    gate_attr="gate_up_proj",
                    down_attr="down_proj",
                )
            )
            idx += 1
        elif hasattr(module, "fc1") and hasattr(module, "fc2"):
            handles.append(
                MlpHandle(
                    layer_idx=idx,
                    module=module,
                    kind="mlp_2layer",
                    intermediate_size=int(module.fc2.in_features),
                    up_attr="fc1",
                    down_attr="fc2",
                )
            )
            idx += 1
    return handles


def _active_neuron_indices(attribution: NeuronAttributionMap, layer_idx: int, width: int) -> list[int] | None:
    """Return sorted active neuron indices for a layer, or ``None`` if the layer is untouched."""
    layer_slices = [s for s in attribution.slices if s.layer_idx == layer_idx and s.kind == "ffn"]
    if not layer_slices:
        return None
    active = attribution.active_slices_for(layer_idx, kind="ffn")
    indices: list[int] = []
    for s in active:
        start = int(s.offset)
        end = start + int(s.count)
        if start < 0 or end > width or end <= start:
            raise ValueError(f"Invalid neuron slice {start}:{end} in layer {layer_idx}")
        if end > start:
            indices.extend(range(start, end))
    if len(indices) != len(set(indices)):
        raise ValueError(f"Overlapping neuron slices in layer {layer_idx}")
    return indices


class AttributionController:
    """Applies and cleanly reverts neuron-level attribution slices on a loaded model.

    Supports exact weight slicing on standard unquantized ``nn.Linear`` layers (real FLOP & intermediate
    reduction) and falls back to a pre-allocated activation mask on quantized/packed layers until a
    repacked ``neuron_store`` loader is attached.
    """

    def __init__(self, model):
        self.model = model
        self.handles = find_mlp_modules(model)
        self._saved: list[tuple[object, dict[str, object], bool, object | None]] = []
        self.active_signature: str = "full"

    def restore(self) -> None:
        """Undo any active neuron slice or hook, returning the model to its unmodified state."""
        for module, saved_attrs, had_fwd, orig_fwd in reversed(self._saved):
            for name, value in saved_attrs.items():
                setattr(module, name, value)
            if had_fwd:
                module.forward = orig_fwd
            else:
                module.__dict__.pop("forward", None)
        self._saved.clear()
        self.active_signature = "full"

    def apply(self, attribution: NeuronAttributionMap | None) -> dict:
        """Apply ``attribution`` cleanly. Restores first if another signature is active."""
        import torch
        import torch.nn as nn

        self.restore()
        if attribution is None:
            return {"signature": "full", "layers_sliced": 0, "layers_masked": 0}

        sliced = 0
        masked = 0
        for h in self.handles:
            indices = _active_neuron_indices(attribution, h.layer_idx, h.intermediate_size)
            if indices is None or len(indices) == h.intermediate_size:
                continue
            if not indices:
                # Completely dormant FFN: skip block compute, return zeros matching input shape/dtype.
                had_fwd = "forward" in h.module.__dict__
                orig_fwd = h.module.__dict__.get("forward")
                self._saved.append((h.module, {}, had_fwd, orig_fwd))
                h.module.forward = lambda x, *a, **kw: torch.zeros_like(x)
                masked += 1
                continue

            if h.kind == "gated_split" and _is_sliceable_linear(getattr(h.module, h.gate_attr)) and _is_sliceable_linear(getattr(h.module, h.up_attr)) and _is_sliceable_linear(getattr(h.module, h.down_attr)):
                gate = getattr(h.module, h.gate_attr)
                up = getattr(h.module, h.up_attr)
                down = getattr(h.module, h.down_attr)
                idx_t = torch.tensor(indices, dtype=torch.long, device=gate.weight.device)
                saved = {h.gate_attr: gate, h.up_attr: up, h.down_attr: down}
                setattr(h.module, h.gate_attr, _slice_linear_out(gate, idx_t, nn))
                setattr(h.module, h.up_attr, _slice_linear_out(up, idx_t, nn))
                setattr(h.module, h.down_attr, _slice_linear_in(down, idx_t, nn))
                self._saved.append((h.module, saved, False, None))
                sliced += 1
            elif h.kind == "mlp_2layer" and _is_sliceable_linear(getattr(h.module, h.up_attr)) and _is_sliceable_linear(getattr(h.module, h.down_attr)):
                fc1 = getattr(h.module, h.up_attr)
                fc2 = getattr(h.module, h.down_attr)
                idx_t = torch.tensor(indices, dtype=torch.long, device=fc1.weight.device)
                saved = {h.up_attr: fc1, h.down_attr: fc2}
                setattr(h.module, h.up_attr, _slice_linear_out(fc1, idx_t, nn))
                setattr(h.module, h.down_attr, _slice_linear_in(fc2, idx_t, nn))
                self._saved.append((h.module, saved, False, None))
                sliced += 1
            else:
                # Packed/quantized or fused layer: apply a fixed device mask at down_proj input.
                down = getattr(h.module, h.down_attr)
                dev = getattr(down.weight, "device", torch.device("cpu"))
                dtype = getattr(down.weight, "dtype", torch.float16)
                if dtype not in (torch.float16, torch.bfloat16, torch.float32):
                    dtype = torch.float16
                mask = torch.zeros(h.intermediate_size, device=dev, dtype=dtype)
                mask[indices] = 1
                had_fwd = "forward" in down.__dict__
                orig_fwd = down.__dict__.get("forward")
                native_fwd = down.forward

                def masked_down(x, _mask=mask, _fwd=native_fwd):
                    return _fwd(x * _mask.to(x.dtype))

                self._saved.append((down, {}, had_fwd, orig_fwd))
                down.forward = masked_down
                masked += 1

        self.active_signature = attribution.task_signature
        return {
            "signature": self.active_signature,
            "layers_sliced": sliced,
            "layers_masked": masked,
        }


def _is_sliceable_linear(module) -> bool:
    import torch

    weight = getattr(module, "weight", None)
    if weight is None or getattr(weight, "quant_state", None) is not None:
        return False
    return weight.dtype in (torch.float16, torch.bfloat16, torch.float32) and weight.ndim == 2


def _slice_linear_out(linear, idx_t, nn):
    out = nn.Linear(linear.in_features, int(idx_t.numel()), bias=linear.bias is not None, device=linear.weight.device, dtype=linear.weight.dtype)
    with __import__("torch").no_grad():
        out.weight.copy_(linear.weight.index_select(0, idx_t))
        if linear.bias is not None:
            out.bias.copy_(linear.bias.index_select(0, idx_t))
    return out


def _slice_linear_in(linear, idx_t, nn):
    out = nn.Linear(int(idx_t.numel()), linear.out_features, bias=linear.bias is not None, device=linear.weight.device, dtype=linear.weight.dtype)
    with __import__("torch").no_grad():
        out.weight.copy_(linear.weight.index_select(1, idx_t))
        if linear.bias is not None:
            out.bias.copy_(linear.bias)
    return out


class SafeResidentDecode(ResidentDecode):
    """Peak-safe extension of ``ResidentDecode`` for tight VRAM budgets (e.g. 4 GB GPUs).

    - Frees the old GPU ``StaticCache`` before allocating a larger one (staging any reused prefix in host RAM).
    - Patches sliding-window layers with ``_roll_update`` so rolling updates stay graph-capturable.
    - Disables unsafe prefix reuse when a sliding window has evicted earlier tokens.
    """

    def __init__(self, base, attention_kind: AttentionKind = AttentionKind.FULL, *, granule: int | None = None):
        super().__init__(base, granule=granule)
        self.attention_kind = attention_kind
        self._cpu_staged_prefix = False
        self._patched_sliding: list = []

    def _patch_sliding_layers(self) -> None:
        torch = self._torch
        for layer in self._layers():
            if getattr(layer, "is_sliding", False) and not getattr(layer, "_khemkapital_agent_roll_patched", False):
                dev = getattr(getattr(layer, "keys", None), "device", None) or getattr(self.base, "device", "cpu")
                layer.update = _roll_update(layer, torch.tensor([-1], dtype=torch.long, device=dev))
                layer._khemkapital_agent_roll_patched = True
                self._patched_sliding.append(layer)

    def prepare(self, key, tokens, needed: int) -> dict:
        from transformers import StaticCache

        torch = self._torch
        tokens = list(tokens)
        common = 0
        self._cpu_staged_prefix = False
        # Hybrid linear-attention models fold prior history into fixed conv/recurrent states that cannot be
        # rolled back to an arbitrary token index, so we reset them cleanly per request while still reusing
        # the static cache + CUDA graph buffers.
        is_hybrid = self.attention_kind == AttentionKind.HYBRID_LINEAR
        if not is_hybrid and key is not None and key == self.key and self.cache is not None:
            # Sliding-window layers discard older tokens; skip partial rollback if any sliding layer rolled.
            sliding_rolled = any(
                getattr(layer, "is_sliding", False)
                and int(getattr(layer, "cumulative_length_int", 0)) >= float(getattr(layer, "max_cache_len", math.inf))
                for layer in self._layers()
            )
            if not sliding_rolled:
                for old, new in zip(self.tokens, tokens[:-1]):
                    if old != new:
                        break
                    common += 1

        self._grown = needed > self.capacity
        if self._grown:
            step_g = max(64, int(getattr(self, "granule", self.GRANULE)))
            capacity = -(-int(needed) // step_g) * step_g
            staged: list[tuple[int, object, object]] = []
            if common and self.cache is not None and not is_hybrid:
                with torch.inference_mode():
                    for index, layer in enumerate(self._layers()):
                        k = getattr(layer, "keys", None)
                        v = getattr(layer, "values", None)
                        if k is not None and v is not None:
                            staged.append((index, k[..., :common, :].detach().cpu(), v[..., :common, :].detach().cpu()))
                self._cpu_staged_prefix = bool(staged)

            # Drop old graph and cache FIRST so old + new StaticCache never coexist on VRAM.
            self._drop_graph()
            self.cache = None
            self._patched_sliding.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            grown = StaticCache(config=self.base.config, max_cache_len=capacity)
            _prefill_views(grown)
            if staged:
                with torch.inference_mode():
                    target_dev = getattr(self.base, "device", "cpu")
                    for index, k_cpu, v_cpu in staged:
                        if str(target_dev).startswith("cuda") and hasattr(k_cpu, "pin_memory"):
                            k_cpu = k_cpu.pin_memory()
                            v_cpu = v_cpu.pin_memory()
                            grown.update(k_cpu.to(target_dev, non_blocking=True), v_cpu.to(target_dev, non_blocking=True), index)
                        else:
                            grown.update(k_cpu.to(target_dev, non_blocking=False), v_cpu.to(target_dev, non_blocking=False), index)
                del staged
            self.cache, self.capacity = grown, capacity
            self.failed = None
            self._patch_sliding_layers()
            if not common:
                self._set_length(0)
        else:
            if is_hybrid and self.cache is not None:
                # Reset recurrent/conv states cleanly on each fresh hybrid request while keeping static buffers alive.
                for layer in self._layers():
                    if hasattr(layer, "conv_states") and hasattr(layer, "is_conv_states_initialized"):
                        for i in range(len(layer.conv_states)):
                            if layer.is_conv_states_initialized[i] and layer.conv_states[i] is not None:
                                layer.conv_states[i].zero_()
                    if hasattr(layer, "recurrent_states") and hasattr(layer, "is_recurrent_states_initialized"):
                        for i in range(len(layer.recurrent_states)):
                            if layer.is_recurrent_states_initialized[i] and layer.recurrent_states[i] is not None:
                                layer.recurrent_states[i].zero_()
            self._set_length(common)

        self.key = key
        self.tokens = tuple(tokens[:common])
        self._reused = common
        self._fresh = True
        self._request_replays = 0
        self._segmented = None
        return {
            "schema": "khemkapital_agent_resident_kv_v2",
            "reused_tokens": common,
            "capacity_tokens": self.capacity,
            "grown": self._grown,
            "cpu_staged_prefix": self._cpu_staged_prefix,
            "resident_bytes": self.nbytes(),
            "binding_sha256": key,
        }

    def _capture(self, input_ids, position: int):
        if self.attention_kind != AttentionKind.HYBRID_LINEAR or self.cache is None:
            return super()._capture(input_ids, position)
        # Snapshot recurrent & conv states before warmup + graph capture so the same decode token
        # is not folded 3x into the GatedDeltaNet state before real replay begins.
        saved_states: list[tuple[object, list, list]] = []
        for layer in self._layers():
            cs = []
            rs = []
            if hasattr(layer, "conv_states") and hasattr(layer, "is_conv_states_initialized"):
                cs = [
                    (i, layer.conv_states[i].detach().clone())
                    for i in range(len(layer.conv_states))
                    if layer.is_conv_states_initialized[i] and layer.conv_states[i] is not None
                ]
            if hasattr(layer, "recurrent_states") and hasattr(layer, "is_recurrent_states_initialized"):
                rs = [
                    (i, layer.recurrent_states[i].detach().clone())
                    for i in range(len(layer.recurrent_states))
                    if layer.is_recurrent_states_initialized[i] and layer.recurrent_states[i] is not None
                ]
            if cs or rs:
                saved_states.append((layer, cs, rs))

        def _restore():
            for layer, cs, rs in saved_states:
                for i, t in cs:
                    layer.conv_states[i].copy_(t)
                for i, t in rs:
                    layer.recurrent_states[i].copy_(t)

        try:
            super()._capture(input_ids, position)
        finally:
            _restore()
            del saved_states

    def forget(self):
        self._patched_sliding.clear()
        super().forget()

    @property
    def receipt(self):
        data = super().receipt
        data["cpu_staged_prefix"] = self._cpu_staged_prefix
        data["attention_kind"] = self.attention_kind.value
        return data


@dataclass(frozen=True)
class GenerationResult:
    role: str
    task_signature: str
    text: str
    output_ids: object
    prompt_tokens: int
    new_tokens: int
    cached_tokens: int
    receipt: dict
    allocation_plan: object


@dataclass
class _RoleHandle:
    model: object
    tokenizer: object
    attention_kind: AttentionKind
    decoder: ResidentDecode | None
    attribution_ctrl: AttributionController
    weight_bytes: int
    neuron_attn_ctrl: object | None = None
    full_ctrl: object | None = None
    applier: object | None = None

    def __post_init__(self):
        self.full_ctrl = self.neuron_attn_ctrl


_TEXT_KEY_PREFIXES = (
    ("model.language_model.", "model."),
    ("language_model.model.", "model."),
    ("language_model.lm_head.", "lm_head."),
    ("language_model.", ""),
)


def _remap_text_only_key(key: str) -> str | None:
    """Map multimodal checkpoint keys to text-only CausalLM keys, returning ``None`` for non-text weights."""
    for src, dst in _TEXT_KEY_PREFIXES:
        if key.startswith(src):
            return dst + key[len(src) :]
    return None


def _resolve_model_dir(model_ref: str) -> str:
    from pathlib import Path

    p = Path(model_ref)
    if p.is_dir():
        return str(p)
    from huggingface_hub import snapshot_download

    return snapshot_download(model_ref, ignore_patterns=["consolidated.safetensors", "*.md", "figures/*"])


def _load_safetensors_key_map(model_dir: str) -> tuple[dict[str, str], dict[str, str]]:
    """Return ``(rekeyed_to_orig_key, orig_key_to_shard_path)`` for text-only safetensors weights."""
    import json
    from pathlib import Path

    root = Path(model_dir)
    index_path = root / "model.safetensors.index.json"
    if index_path.exists():
        raw_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        orig_to_shard = {k: str(root / v) for k, v in raw_map.items()}
    else:
        single = root / "model.safetensors"
        if not single.exists():
            raise FileNotFoundError(f"No safetensors weights found in {model_dir}")
        from safetensors import safe_open

        with safe_open(str(single), framework="pt", device="cpu") as fh:
            orig_to_shard = {k: str(single) for k in fh.keys()}

    rekeyed: dict[str, str] = {}
    for orig in orig_to_shard:
        mapped = _remap_text_only_key(orig)
        if mapped is not None:
            rekeyed[mapped] = orig
    return rekeyed, orig_to_shard


def _set_nested_module(root, dotted_name: str, new_module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def _load_multimodal_text_only(
    model_ref: str,
    config,
    tokenizer,
    *,
    device: str,
    torch_dtype,
    quant_nf4: bool,
    trust_remote_code: bool,
):
    """Stream strictly the language backbone from a multimodal safetensors checkpoint (zero vision RAM/VRAM)."""
    import torch
    import torch.nn as nn
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM

    text_cfg = config.text_config
    model_dir = _resolve_model_dir(model_ref)
    rekeyed, orig_to_shard = _load_safetensors_key_map(model_dir)
    if not rekeyed:
        raise ValueError(f"No language_model tensors found in {model_dir}")

    # Instantiate skeleton on meta device (zero memory allocated).
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(text_cfg, trust_remote_code=trust_remote_code)
    # Match config dtype for non-quantized params/buffers.
    model.to_empty(device="meta")

    bnb_linear = None
    if quant_nf4 and device.startswith("cuda"):
        import bitsandbytes as bnb

        bnb_linear = bnb.nn.Linear4bit

    # Pre-index shard files to avoid reopening them per tensor.
    shard_to_pairs: dict[str, list[tuple[str, str]]] = {}
    for new_key, orig_key in rekeyed.items():
        shard = orig_to_shard[orig_key]
        shard_to_pairs.setdefault(shard, []).append((new_key, orig_key))

    param_names = {name for name, _ in model.named_parameters()}
    buffer_names = {name for name, _ in model.named_buffers()}
    modules_by_name = dict(model.named_modules())

    loaded_keys: set[str] = set()
    replaced_linear: set[str] = set()

    for shard_path, pairs in shard_to_pairs.items():
        with safe_open(shard_path, framework="pt", device="cpu") as fh:
            for new_key, orig_key in pairs:
                if new_key not in param_names and new_key not in buffer_names:
                    continue
                tensor = fh.get_tensor(orig_key)
                mod_name, _, attr = new_key.rpartition(".")
                if (
                    bnb_linear is not None
                    and attr == "weight"
                    and mod_name in modules_by_name
                    and isinstance(modules_by_name[mod_name], nn.Linear)
                    and mod_name != "lm_head"
                    and not mod_name.endswith(".embed_tokens")
                ):
                    orig_lin = modules_by_name[mod_name]
                    bias_data = None
                    bias_key = f"{mod_name}.bias"
                    if orig_lin.bias is not None and bias_key in rekeyed:
                        b_orig = rekeyed[bias_key]
                        b_shard = orig_to_shard[b_orig]
                        if b_shard == shard_path:
                            bias_data = fh.get_tensor(b_orig)
                        else:
                            with safe_open(b_shard, framework="pt", device="cpu") as bfh:
                                bias_data = bfh.get_tensor(b_orig)
                    q_lin = bnb_linear(
                        orig_lin.in_features,
                        orig_lin.out_features,
                        bias=(bias_data is not None),
                        compute_dtype=torch_dtype,
                        compress_statistics=True,
                        quant_type="nf4",
                    )
                    q_lin.weight = bnb.nn.Params4bit(
                        tensor.to(torch_dtype),
                        requires_grad=False,
                        quant_type="nf4",
                        compress_statistics=True,
                    ).to(device)
                    if bias_data is not None:
                        q_lin.bias = nn.Parameter(bias_data.to(device=device, dtype=torch_dtype), requires_grad=False)
                    _set_nested_module(model, mod_name, q_lin)
                    replaced_linear.add(mod_name)
                    loaded_keys.add(new_key)
                    if bias_data is not None:
                        loaded_keys.add(bias_key)
                    del tensor, bias_data
                    continue

                if new_key in param_names:
                    if mod_name in replaced_linear and attr == "bias":
                        continue
                    parent = modules_by_name[mod_name] if mod_name else model
                    target_dt = torch_dtype if tensor.is_floating_point() else tensor.dtype
                    setattr(parent, attr, nn.Parameter(tensor.to(device=device, dtype=target_dt), requires_grad=False))
                    loaded_keys.add(new_key)
                    del tensor
                elif new_key in buffer_names:
                    parent = modules_by_name[mod_name] if mod_name else model
                    target_dt = torch_dtype if tensor.is_floating_point() else tensor.dtype
                    parent.register_buffer(attr, tensor.to(device=device, dtype=target_dt))
                    loaded_keys.add(new_key)
                    del tensor

    # Recompute non-persistent rotary embeddings natively (exact inv_freq, original_inv_freq & attention_scaling).
    for name, mod in list(model.named_modules()):
        inv = getattr(mod, "inv_freq", None)
        if isinstance(inv, torch.Tensor) and inv.device.type == "meta" and hasattr(mod, "config"):
            fresh = None
            try:
                fresh = type(mod)(config=mod.config, device=device)
            except Exception:
                try:
                    fresh = type(mod)(mod.config)
                    fresh = fresh.to(device)
                except Exception:
                    fresh = None
            if fresh is not None:
                _set_nested_module(model, name, fresh)
                continue

    # Re-materialize any other remaining meta buffers on target device.
    for name, buf in list(model.named_buffers()):
        if buf.device.type == "meta":
            mod_name, _, attr = name.rpartition(".")
            parent = dict(model.named_modules())[mod_name] if mod_name else model
            parent.register_buffer(attr, torch.zeros_like(buf, device=device))

    # Materialize tied lm_head cleanly when missing from checkpoint.
    if getattr(text_cfg, "tie_word_embeddings", False):
        emb = model.get_input_embeddings()
        if emb is not None and emb.weight.device.type != "meta":
            head = model.get_output_embeddings()
            if head is None or head.weight.device.type == "meta":
                out_lin = nn.Linear(emb.weight.shape[1], emb.weight.shape[0], bias=False, device="meta")
                out_lin.weight = emb.weight
                model.set_output_embeddings(out_lin)
        model.tie_weights()

    model.eval()
    if quant_nf4:
        try:
            precompute_nested_absmax(model)
        except Exception:
            pass
    return model, tokenizer, text_cfg


def _nf4_cache_key(
    model_ref: str,
    dtype: str,
    *,
    tied_embed_nf4: bool = False,
    ffn_keep_ratio: float | None = None,
) -> str:
    extra = ""
    if tied_embed_nf4 or (ffn_keep_ratio is not None and float(ffn_keep_ratio) < 0.999):
        kr = f"{float(ffn_keep_ratio):.3f}" if ffn_keep_ratio is not None else "1.000"
        extra = f"|emb={int(bool(tied_embed_nf4))}|ffn={kr}"
    raw = f"{Path(model_ref).resolve() if Path(model_ref).exists() else model_ref}|{dtype}|nf4_v1{extra}"
    slug = "".join(c if (c.isalnum() or c in "-_") else "_" for c in Path(model_ref).name).strip("_") or "model"
    tag = "_slim" if extra else ""
    return f"{slug}{tag}_{sha256(raw.encode('utf-8')).hexdigest()[:32]}"


def _source_fingerprint(model_ref: str) -> dict:
    p = Path(model_ref)
    if not p.exists():
        return {"ref": model_ref, "exists": False}
    cfg = p / "config.json"
    st_files = sorted(p.glob("*.safetensors"))
    return {
        "ref": str(p.resolve()),
        "exists": True,
        "config_mtime_ns": cfg.stat().st_mtime_ns if cfg.is_file() else 0,
        "shards": [[f.name, f.stat().st_size, f.stat().st_mtime_ns] for f in st_files],
    }


def save_nf4_cache(
    model,
    model_ref: str,
    *,
    dtype: str = "float16",
    cache_dir: str | Path = ".nf4_cache",
    config=None,
    tied_embed_nf4: bool = False,
    ffn_keep_ratio: float | None = None,
) -> Path:
    """Persist an already-quantized NF4 model (including slim tied-embed/FFN variants) for fast direct GPU reload."""
    import bitsandbytes as bnb
    import torch

    root = Path(cache_dir) / _nf4_cache_key(
        model_ref, dtype, tied_embed_nf4=tied_embed_nf4, ffn_keep_ratio=ffn_keep_ratio
    )
    root.mkdir(parents=True, exist_ok=True)
    emb_mod = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    has_shared_nf4_emb = bool(emb_mod is not None and getattr(emb_mod, "qweight", None) is not None)

    quant_layers: dict[str, dict] = {}
    tensors: dict[str, torch.Tensor] = {}
    quant_names: set[str] = set()
    for name, mod in model.named_modules():
        if isinstance(mod, bnb.nn.Linear4bit):
            quant_names.add(name)
            w = mod.weight
            qs = getattr(w, "quant_state", None)
            if qs is None:
                continue
            qs_dict = qs.as_dict(packed=True)
            cpu_stats = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in qs_dict.items()}
            tensors[f"{name}.__qweight__"] = w.data.detach().cpu()
            quant_layers[name] = {
                "in_features": int(mod.in_features),
                "out_features": int(mod.out_features),
                "has_bias": mod.bias is not None,
                "compress_statistics": bool(getattr(qs, "nested", False)),
                "stats": cpu_stats,
            }
            if mod.bias is not None:
                tensors[f"{name}.__qbias__"] = mod.bias.detach().cpu()

    non_quant_params: list[str] = []
    for name, param in model.named_parameters():
        mod_name, _, _ = name.rpartition(".")
        if mod_name in quant_names:
            continue
        if has_shared_nf4_emb and ("embed_tokens" in name):
            continue
        tensors[f"param::{name}"] = param.detach().cpu()
        non_quant_params.append(name)

    non_quant_buffers: list[str] = []
    for name, buf in model.named_buffers():
        mod_name, _, _ = name.rpartition(".")
        if mod_name in quant_names:
            continue
        if has_shared_nf4_emb and ("embed_tokens" in name):
            continue
        if buf.device.type == "meta":
            continue
        tensors[f"buf::{name}"] = buf.detach().cpu()
        non_quant_buffers.append(name)

    eff_cfg = config if config is not None else model.config
    meta = {
        "schema": "nf4_cache_v1",
        "model_ref": model_ref,
        "dtype": dtype,
        "fingerprint": _source_fingerprint(model_ref),
        "tie_word_embeddings": bool(getattr(eff_cfg, "tie_word_embeddings", False)),
        "tied_embed_nf4": has_shared_nf4_emb,
        "ffn_keep_ratio": (float(ffn_keep_ratio) if ffn_keep_ratio is not None else None),
        "quant_layer_count": len(quant_layers),
        "non_quant_params": non_quant_params,
        "non_quant_buffers": non_quant_buffers,
    }
    torch.save({"tensors": tensors, "quant_layers": quant_layers}, root / "weights.pt")
    (root / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return root


def _cached_nf4_files(model_ref, dtype, cache_dir, tied_embed_nf4, ffn_keep_ratio):
    root = Path(cache_dir) / _nf4_cache_key(
        model_ref, dtype, tied_embed_nf4=tied_embed_nf4, ffn_keep_ratio=ffn_keep_ratio
    )
    # Legacy caches used a ten-character digest. Verify the complete metadata below.
    if not root.exists():
        slug, digest = root.name.rsplit("_", 1)
        root = root.with_name(f"{slug}_{digest[:10]}")
    meta_path = root / "meta.json"
    weights_path = root / "weights.pt"
    if not meta_path.is_file() or not weights_path.is_file():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("schema") != "nf4_cache_v1" or meta.get("dtype") != dtype:
        return None
    if (bool(meta.get("tied_embed_nf4", False)) != bool(tied_embed_nf4)
            or meta.get("ffn_keep_ratio") != ffn_keep_ratio):
        return None
    if meta.get("fingerprint") != _source_fingerprint(model_ref):
        return None

    return weights_path, meta


def load_nf4_cache(
    model_ref: str,
    *,
    device: str = "cuda",
    dtype: str = "float16",
    cache_dir: str | Path = ".nf4_cache",
    trust_remote_code: bool = False,
    tied_embed_nf4: bool = False,
    ffn_keep_ratio: float | None = None,
    shared_weights=None,
):
    """Fast-load a pre-quantized NF4 cache directly onto GPU (zero bitsandbytes re-quantization)."""
    import bitsandbytes as bnb
    import torch
    import torch.nn as nn
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

    _install_quiet_optional_filters()

    entry = _cached_nf4_files(model_ref, dtype, cache_dir, tied_embed_nf4, ffn_keep_ratio)
    if entry is None:
        return None
    weights_path, meta = entry

    from core.jet_nemotron_compat import install_jet_nemotron_compat, is_jet_nemotron_dir

    if is_jet_nemotron_dir(model_ref):
        install_jet_nemotron_compat()
    torch_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
    config = AutoConfig.from_pretrained(model_ref, trust_remote_code=trust_remote_code)
    _mtypes_load = (
        str(getattr(config, "model_type", "") or "").lower(),
        str(getattr(getattr(config, "text_config", None), "model_type", "") or "").lower(),
    )
    if any("jet_nemotron" in mt or "jet-nemotron" in mt for mt in _mtypes_load):
        install_jet_nemotron_compat(config)
    tok_kwargs = {"trust_remote_code": trust_remote_code}
    _mtypes = (
        str(getattr(config, "model_type", "") or "").lower(),
        str(getattr(getattr(config, "text_config", None), "model_type", "") or "").lower(),
    )
    if any("mistral" in mt or "ministral" in mt for mt in _mtypes):
        tok_kwargs["fix_mistral_regex"] = True
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_ref, **tok_kwargs)
    except TypeError:
        tok_kwargs.pop("fix_mistral_regex", None)
        tokenizer = AutoTokenizer.from_pretrained(model_ref, **tok_kwargs)

    text_cfg = getattr(config, "text_config", None)
    eff_cfg = (
        text_cfg
        if (text_cfg is not None and getattr(text_cfg, "model_type", None) in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES)
        else config
    )

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(eff_cfg, trust_remote_code=trust_remote_code)
    model.to_empty(device="meta")

    blob = torch.load(weights_path, map_location="cpu", weights_only=False, mmap=True)
    tensors = blob["tensors"]
    quant_layers = blob["quant_layers"]
    modules_by_name = dict(model.named_modules())

    shared = {}
    if shared_weights is not None:
        bank, role = shared_weights
        shared = bank.bind(role, tensors, device)

    for name, qinfo in quant_layers.items():
        q_lin = bnb.nn.Linear4bit(
            int(qinfo["in_features"]),
            int(qinfo["out_features"]),
            bias=bool(qinfo["has_bias"]),
            compute_dtype=torch_dtype,
            compress_statistics=bool(qinfo.get("compress_statistics", qinfo.get("stats", {}).get("nested", False))),
            quant_type="nf4",
            device="meta",  # Replace immediately with the packed cache view.
        )
        q_data = shared.get(name, tensors[f"{name}.__qweight__"])
        q_stats = qinfo["stats"]
        q_lin.weight = bnb.nn.Params4bit.from_prequantized(
            q_data,
            q_stats,
            requires_grad=False,
            device=device,
            module=q_lin,
        )
        if qinfo["has_bias"]:
            b_t = tensors[f"{name}.__qbias__"]
            q_lin.bias = nn.Parameter(b_t.to(device=device, dtype=torch_dtype, non_blocking=True), requires_grad=False)
        _set_nested_module(model, name, q_lin)

    modules_by_name = dict(model.named_modules())
    for name in meta.get("non_quant_params", []):
        t = tensors[f"param::{name}"]
        mod_name, _, attr = name.rpartition(".")
        parent = modules_by_name[mod_name] if mod_name else model
        setattr(parent, attr, nn.Parameter(t.to(device=device, dtype=(torch_dtype if t.is_floating_point() else t.dtype), non_blocking=True), requires_grad=False))

    for name in meta.get("non_quant_buffers", []):
        t = tensors[f"buf::{name}"]
        mod_name, _, attr = name.rpartition(".")
        parent = modules_by_name[mod_name] if mod_name else model
        parent.register_buffer(attr, t.to(device=device, dtype=(torch_dtype if t.is_floating_point() else t.dtype), non_blocking=True))

    # Rebuild any non-persistent rotary modules still on meta.
    for name, mod in list(model.named_modules()):
        inv = getattr(mod, "inv_freq", None)
        if isinstance(inv, torch.Tensor) and inv.device.type == "meta" and hasattr(mod, "config"):
            try:
                fresh = type(mod)(config=mod.config, device=device)
            except Exception:
                try:
                    fresh = type(mod)(mod.config).to(device)
                except Exception:
                    fresh = None
            if fresh is not None:
                _set_nested_module(model, name, fresh)

    for name, buf in list(model.named_buffers()):
        if buf.device.type == "meta":
            mod_name, _, attr = name.rpartition(".")
            parent = dict(model.named_modules())[mod_name] if mod_name else model
            parent.register_buffer(attr, torch.zeros_like(buf, device=device))

    if meta.get("tied_embed_nf4"):
        head = model.get_output_embeddings()
        if head is not None and getattr(head.weight, "quant_state", None) is not None:
            from core.sparse_nf4_cuda import wrap_shared_nf4_embedding_from_head

            model.set_input_embeddings(wrap_shared_nf4_embedding_from_head(head))
    elif meta.get("tie_word_embeddings"):
        emb = model.get_input_embeddings()
        if emb is not None and emb.weight.device.type != "meta":
            head = model.get_output_embeddings()
            if head is None or head.weight.device.type == "meta":
                out_lin = nn.Linear(emb.weight.shape[1], emb.weight.shape[0], bias=False, device="meta")
                out_lin.weight = emb.weight
                model.set_output_embeddings(out_lin)
        model.tie_weights()

    del blob, tensors
    model.eval()
    try:
        from core.jet_nemotron_compat import patch_jet_nemotron_model

        patch_jet_nemotron_model(model)
        if "jet" in type(model).__name__.lower():
            tokenizer._khemkapital_agent_base_qa_mode = True
    except Exception:
        pass
    try:
        precompute_nested_absmax(model)
    except Exception:
        pass
    return model, tokenizer, eff_cfg


def load_text_model(
    model_ref: str,
    *,
    device: str = "cuda",
    dtype: str = "float16",
    quant_nf4: bool = False,
    tied_embed_nf4: bool = False,
    ffn_keep_ratio: float | None = None,
    trust_remote_code: bool = False,
    nf4_cache_dir: str | Path | None = ".nf4_cache",
    auto_cache_nf4: bool = False,
    shared_weights=None,
):
    """Load any Hugging Face causal LM in text-only eval mode with optional NF4 quantization and fast disk cache.

    When a valid pre-quantized NF4 cache exists under ``nf4_cache_dir``, reloads packed 4-bit weights
    directly onto GPU with zero re-quantization. For multimodal checkpoints exposing ``text_config``,
    streams strictly the language backbone from safetensors so vision/audio weights never touch RAM or VRAM.
    """
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

    _install_quiet_optional_filters()

    # Auto-enable trust_remote_code for local checkpoints exposing auto_map (e.g. Jet-Nemotron).
    cfg_json = Path(model_ref) / "config.json"
    if not trust_remote_code and cfg_json.is_file():
        try:
            if "auto_map" in json.loads(cfg_json.read_text(encoding="utf-8")):
                trust_remote_code = True
        except Exception:
            pass
    torch_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]

    def _apply_slim_opts(m, t):
        if not (quant_nf4 and device.startswith("cuda")):
            return m
        if tied_embed_nf4:
            from core.sparse_nf4_cuda import quantize_tied_embeddings_nf4

            quantize_tied_embeddings_nf4(m, device=device, compute_dtype=torch_dtype)
        if ffn_keep_ratio is not None and float(ffn_keep_ratio) < 0.999:
            from core.sparse_nf4_cuda import calibrate_and_prune_ffn_nf4

            calibrate_and_prune_ffn_nf4(
                m,
                t,
                keep_ratio=float(ffn_keep_ratio),
                device=device,
                compute_dtype=torch_dtype,
            )
        return m

    is_slim = bool(tied_embed_nf4 or (ffn_keep_ratio is not None and float(ffn_keep_ratio) < 0.999))
    if quant_nf4 and device.startswith("cuda") and nf4_cache_dir:
        # 1. Fast direct load of slim cache (ZERO peak VRAM spike, ZERO recalibration!).
        if is_slim:
            slim_cached = load_nf4_cache(
                model_ref,
                device=device,
                dtype=dtype,
                cache_dir=nf4_cache_dir,
                trust_remote_code=trust_remote_code,
                tied_embed_nf4=tied_embed_nf4,
                ffn_keep_ratio=ffn_keep_ratio,
                shared_weights=shared_weights,
            )
            if slim_cached is not None:
                return slim_cached
        # 2. Load regular NF4 cache, apply slim opts, and persist slim cache for all future runs.
        cached = load_nf4_cache(
            model_ref,
            device=device,
            dtype=dtype,
            cache_dir=nf4_cache_dir,
            trust_remote_code=trust_remote_code,
        )
        if cached is not None:
            c_mod, c_tok, c_cfg = cached
            if is_slim:
                _apply_slim_opts(c_mod, c_tok)
                save_nf4_cache(
                    c_mod,
                    model_ref,
                    dtype=dtype,
                    cache_dir=nf4_cache_dir,
                    config=c_cfg,
                    tied_embed_nf4=tied_embed_nf4,
                    ffn_keep_ratio=ffn_keep_ratio,
                )
            return c_mod, c_tok, c_cfg

    from core.jet_nemotron_compat import install_jet_nemotron_compat, is_jet_nemotron_dir

    if is_jet_nemotron_dir(model_ref):
        install_jet_nemotron_compat()
    torch_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
    config = AutoConfig.from_pretrained(model_ref, trust_remote_code=trust_remote_code)
    _mtypes_load = (
        str(getattr(config, "model_type", "") or "").lower(),
        str(getattr(getattr(config, "text_config", None), "model_type", "") or "").lower(),
    )
    if any("jet_nemotron" in mt or "jet-nemotron" in mt for mt in _mtypes_load):
        install_jet_nemotron_compat(config)
    tok_kwargs = {"trust_remote_code": trust_remote_code}
    _mtypes = (
        str(getattr(config, "model_type", "") or "").lower(),
        str(getattr(getattr(config, "text_config", None), "model_type", "") or "").lower(),
    )
    if any("mistral" in mt or "ministral" in mt for mt in _mtypes):
        tok_kwargs["fix_mistral_regex"] = True
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_ref, **tok_kwargs)
    except TypeError:
        tok_kwargs.pop("fix_mistral_regex", None)
        tokenizer = AutoTokenizer.from_pretrained(model_ref, **tok_kwargs)

    text_cfg = getattr(config, "text_config", None)
    if text_cfg is not None and getattr(text_cfg, "model_type", None) in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES:
        model, tokenizer, out_cfg = _load_multimodal_text_only(
            model_ref,
            config,
            tokenizer,
            device=device,
            torch_dtype=torch_dtype,
            quant_nf4=quant_nf4,
            trust_remote_code=trust_remote_code,
        )
        if quant_nf4 and auto_cache_nf4 and nf4_cache_dir:
            try:
                save_nf4_cache(model, model_ref, dtype=dtype, cache_dir=nf4_cache_dir, config=out_cfg)
            except Exception:
                pass
        return model, tokenizer, out_cfg

    kwargs = {
        "config": config,
        "trust_remote_code": trust_remote_code,
        "low_cpu_mem_usage": True,
        "dtype": torch_dtype,
    }
    if quant_nf4 and device.startswith("cuda"):
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_dtype,
        )
        kwargs["device_map"] = {"": device}

    model = AutoModelForCausalLM.from_pretrained(model_ref, **kwargs)
    if not quant_nf4:
        model = model.to(device)
    model.eval()
    try:
        from core.jet_nemotron_compat import patch_jet_nemotron_model

        patch_jet_nemotron_model(model)
        if "jet" in type(model).__name__.lower():
            tokenizer._khemkapital_agent_base_qa_mode = True
    except Exception:
        pass
    if quant_nf4:
        try:
            precompute_nested_absmax(model)
        except Exception:
            pass
        if auto_cache_nf4 and nf4_cache_dir:
            try:
                save_nf4_cache(model, model_ref, dtype=dtype, cache_dir=nf4_cache_dir, config=config)
            except Exception:
                pass
        _apply_slim_opts(model, tokenizer)
    return model, tokenizer, config


def _resolve_eos_ids(model, tokenizer) -> set[int]:
    ids: set[int] = set()
    for src in (getattr(model, "generation_config", None), getattr(model, "config", None), tokenizer):
        val = getattr(src, "eos_token_id", None)
        if isinstance(val, int):
            ids.add(val)
        elif isinstance(val, (list, tuple, set)):
            ids.update(int(x) for x in val if x is not None)
    return ids


def _apply_chat_template(tokenizer, user_text: str, *, enable_thinking: bool | None = None, system_prompt: str | None = None) -> str:
    """Format a user prompt with the model's native chat template (or clean Q/A completion for base models)."""
    if tokenizer is None:
        return user_text
    if getattr(tokenizer, "_khemkapital_agent_base_qa_mode", False):
        prefix = f"{system_prompt.strip()}\n\n" if system_prompt and system_prompt.strip() else ""
        return f"{prefix}Question: {user_text.strip()}\nAnswer:"
    if not callable(getattr(tokenizer, "apply_chat_template", None)):
        return user_text
    if not getattr(tokenizer, "chat_template", None):
        return user_text
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_text})
    candidates = ([{"enable_thinking": enable_thinking}, {}] if enable_thinking is not None else [{}])
    for extra in candidates:
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                **extra,
            )
        except TypeError:
            continue
        except Exception:
            break
    return user_text


def _apply_logits_and_stop(logits, seq, logits_processor, stopping_criteria) -> tuple[object, bool]:
    """Run optional logits processors and stopping criteria identically across unbounded decode loops."""
    if logits_processor:
        for proc in logits_processor:
            logits = proc(seq, logits)
    should_stop = False
    if stopping_criteria:
        for crit in stopping_criteria:
            if crit(seq, logits):
                should_stop = True
                break
    return logits, should_stop


def _generate_unbounded_graph(
    model,
    input_ids,
    decoder: ResidentDecode,
    segment,
    eos_ids: set[int],
    cancel_event=None,
    *,
    do_sample: bool = False,
    temperature: float = 1.0,
    on_token: Callable[[int], None] | None = None,
    graph_stats: dict | None = None,
    logits_processor=None,
    stopping_criteria=None,
    max_total_tokens: int | None = None,
    kv_bytes_per_token: int = 0,
    margin_bytes: int = 0,
):
    """Decode token-by-token on Khemkapital Agent CUDA Graph with NO artificial token cap; stops cleanly at live VRAM/context ceiling."""
    import torch

    device = input_ids.device
    seq = input_ids.clone()
    prompt_len = int(seq.shape[1])
    position = decoder.length()
    replayed_before_grow = 0
    kv_growths = 0
    stop_reason = "eos"
    step_g = max(64, int(getattr(decoder, "granule", decoder.GRANULE)))

    # Keep segmented prefill and decode inside `with decoder:` so `decoder.original` is initialized.
    with decoder:
        if segment:
            decoder.prefill(seq, segment, cancel_event=cancel_event)
            position = decoder.length()

        tail = seq[:, position:]
        if tail.shape[1] == 0:
            tail = seq[:, -1:]
            position = prompt_len - 1
        cache_pos = torch.arange(position, position + tail.shape[1], device=device)
        out = model(
            input_ids=tail,
            attention_mask=torch.ones((1, position + tail.shape[1]), device=device, dtype=torch.long),
            past_key_values=decoder.cache,
            cache_position=cache_pos,
            position_ids=cache_pos.view(1, -1),
            use_cache=True,
            logits_to_keep=1,
        )
        logits = out.logits[:, -1, :]
        position += int(tail.shape[1])

        while True:
            if cancel_event is not None and cancel_event.is_set():
                stop_reason = "cancelled"
                break
            logits, stopped = _apply_logits_and_stop(logits, seq, logits_processor, stopping_criteria)
            if stopped and seq.shape[1] > prompt_len:
                stop_reason = "stopping_criteria"
                break
            if do_sample and temperature > 0:
                probs = torch.softmax(logits / float(temperature), dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            else:
                next_tok = torch.argmax(logits, dim=-1, keepdim=True)
            tok_id = int(next_tok.item())
            seq = torch.cat([seq, next_tok], dim=1)
            if on_token is not None:
                on_token(tok_id)
            if tok_id in eos_ids:
                stop_reason = "eos"
                break
            # Stop cleanly BEFORE growing KV cache over real physical VRAM (never kill decode while StaticCache is already allocated).
            if max_total_tokens is not None and position >= int(max_total_tokens):
                stop_reason = "physical_context_limit"
                break
            if position >= decoder.capacity:
                if device.type == "cuda" and kv_bytes_per_token > 0:
                    try:
                        free_v, _tot_v = torch.cuda.mem_get_info(device)
                        need_b = int(step_g) * int(kv_bytes_per_token)
                        if free_v < need_b + margin_bytes:
                            gc.collect()
                            torch.cuda.empty_cache()
                            free_v, _tot_v = torch.cuda.mem_get_info(device)
                        if free_v < need_b:
                            if graph_stats is not None:
                                graph_stats["vram_detail"] = {
                                    "free_mb": round(free_v / 1e6, 1),
                                    "need_mb": round(need_b / 1e6, 1),
                                    "step_g": int(step_g),
                                    "alloc_mb": round(torch.cuda.memory_allocated(device) / 1e6, 1),
                                    "res_mb": round(torch.cuda.memory_reserved(device) / 1e6, 1),
                                }
                            stop_reason = "physical_vram_limit"
                            break
                    except Exception:
                        pass
                replayed_before_grow += int(getattr(decoder, "_request_replays", 0))
                kv_growths += 1
                decoder.finish(seq[0, :-1].tolist())
                if hasattr(decoder, "grow"):
                    decoder.grow(position + step_g)
                else:
                    decoder.prepare(decoder.key, seq[0].tolist(), needed=position + step_g)
                if decoder.length() < position:
                    cache_pos = torch.arange(decoder.length(), position, device=device)
                    model(
                        input_ids=seq[:, decoder.length() : position],
                        attention_mask=torch.ones((1, position), device=device, dtype=torch.long),
                        past_key_values=decoder.cache,
                        cache_position=cache_pos,
                        position_ids=cache_pos.view(1, -1),
                        use_cache=True,
                        logits_to_keep=1,
                    )
            cache_pos = torch.tensor([position], device=device)
            out = model(
                input_ids=next_tok,
                attention_mask=torch.ones((1, position + 1), device=device, dtype=torch.long),
                past_key_values=decoder.cache,
                cache_position=cache_pos,
                position_ids=cache_pos.view(1, 1),
                use_cache=True,
                logits_to_keep=1,
            )
            logits = out.logits[:, -1, :]
            position += 1
    if graph_stats is not None:
        graph_stats["replayed_before_grow"] = replayed_before_grow
        graph_stats["kv_growths"] = kv_growths
        graph_stats["stop_reason"] = stop_reason
    return seq


def _generate_unbounded_eager(
    model,
    input_ids,
    eos_ids: set[int],
    cancel_event=None,
    *,
    do_sample: bool = False,
    temperature: float = 1.0,
    on_token: Callable[[int], None] | None = None,
    logits_processor=None,
    stopping_criteria=None,
    prefill_chunk: int | None = None,
):
    """Decode token-by-token eagerly with NO token cap until natural EOS or cancel_event."""
    import torch

    seq = input_ids.clone()
    prompt_len = int(seq.shape[1])
    past = None
    if prefill_chunk and prompt_len > int(prefill_chunk) + 1:
        pos = 0
        while pos < prompt_len - 1:
            end = min(prompt_len - 1, pos + int(prefill_chunk))
            out_c = model(
                input_ids=seq[:, pos:end],
                attention_mask=torch.ones((1, end), device=seq.device, dtype=torch.long),
                past_key_values=past,
                use_cache=True,
                logits_to_keep=1,
            )
            past = out_c.past_key_values
            pos = end
        out = model(
            input_ids=seq[:, -1:],
            attention_mask=torch.ones((1, prompt_len), device=seq.device, dtype=torch.long),
            past_key_values=past,
            use_cache=True,
            logits_to_keep=1,
        )
    else:
        out = model(
            input_ids=seq,
            attention_mask=torch.ones_like(seq),
            use_cache=True,
            logits_to_keep=1,
        )
    past = out.past_key_values
    logits = out.logits[:, -1, :]
    while True:
        if cancel_event is not None and cancel_event.is_set():
            break
        logits, stopped = _apply_logits_and_stop(logits, seq, logits_processor, stopping_criteria)
        if stopped and seq.shape[1] > prompt_len:
            break
        if do_sample and temperature > 0:
            probs = torch.softmax(logits / float(temperature), dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
        else:
            next_tok = torch.argmax(logits, dim=-1, keepdim=True)
        tok_id = int(next_tok.item())
        seq = torch.cat([seq, next_tok], dim=1)
        if on_token is not None:
            on_token(tok_id)
        if tok_id in eos_ids:
            break
        out = model(
            input_ids=next_tok,
            attention_mask=torch.ones((1, seq.shape[1]), device=seq.device, dtype=torch.long),
            past_key_values=past,
            use_cache=True,
            logits_to_keep=1,
        )
        past = out.past_key_values
        logits = out.logits[:, -1, :]
    return seq


class _OnTokenStreamer:
    """Minimal HF ``streamer`` forwarding generated token IDs (skipping the prompt batch) to ``on_token``."""

    def __init__(self, cb: Callable[[int], None]) -> None:
        self._cb = cb
        self._skip_prompt = True

    def put(self, value) -> None:
        if self._skip_prompt:
            self._skip_prompt = False
            return
        for tid in value.view(-1).tolist():
            self._cb(int(tid))

    def end(self) -> None:
        pass


def _is_token_loop(gen_ids: list[int]) -> bool:
    """Fast O(1) in-flight token-ID degenerate repetition detector (stops 00000/phrase/line loops)."""
    n = len(gen_ids)
    if n < 14:
        return False
    tail14 = gen_ids[-14:]
    if max(tail14.count(t) for t in set(tail14)) >= 10:
        return True
    if n >= 18:
        for p in range(2, min(51, n // 3 + 1)):
            repeats = max(3, (48 + p - 1) // p)
            if n >= repeats*p and gen_ids[-repeats*p:] == gen_ids[-p:] * repeats:
                return True
    if n >= 96 and len(set(gen_ids[-96:])) <= 7:
        return True
    return False


class _DegenerateLoopStopper:
    """Transformers ``StoppingCriteria`` aborting runaway repetition loops in flight."""

    def __init__(self, prompt_len: int) -> None:
        self.prompt_len = int(prompt_len)
        self.triggered = False

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        try:
            gen_len = int(input_ids.shape[1]) - self.prompt_len
            if gen_len < 14:
                return False
            take = min(150, gen_len)
            recent = input_ids[0, -take:].tolist()
            if _is_token_loop(recent):
                self.triggered = True
                return True
            if gen_len >= 150 and len(set(recent)) < 12 and lz_compression_ratio(",".join(map(str, recent))) < 0.22:
                self.triggered = True
                return True
        except Exception:
            return False
        return False


from core.feedback import observe_generation


def _validate_role_vocab(key, model, tokenizer):
    if tokenizer is None:
        return
    limits = []
    for accessor, attr in (("get_input_embeddings", "num_embeddings"), ("get_output_embeddings", "out_features")):
        getter = getattr(model, accessor, None)
        if callable(getter):
            size = getattr(getter(), attr, None)
            if isinstance(size, int) and size > 0:
                limits.append(size)
    if not limits:
        return
    limit = min(limits)
    specials = list(getattr(tokenizer, "all_special_ids", ()) or ())
    vocab = getattr(tokenizer, "get_vocab", None)
    if callable(vocab):
        specials.extend(vocab().values())
    if any(i < 0 or i >= limit for i in specials):
        raise ValueError(f"{key} tokenizer IDs exceed embedding or output width {limit}")


class RoleEngine:
    """Generic multi-role inference engine above ``ResidencyManager`` and ``graph_decode.py``."""

    def __init__(
        self,
        residency: ResidencyManager | None = None,
        budget: MemoryBudget | None = None,
        *,
        slice_applier: Callable[[object, NeuronAttributionMap | None], dict] | None = None,
        membrane=None,
        neuron_attention=None,
    ):
        self.residency = residency or ResidencyManager(budget=budget)
        self._slice_applier = slice_applier
        self.membrane = membrane
        self.residency.membrane = membrane
        self._neuron_attention_cfg = neuron_attention
        self._handles: dict[str, _RoleHandle] = {}
        self._loaders: dict[str, Callable[[RoleSpec], tuple[object, object]]] = {}
        self._tokenizers: dict[str, object] = {}
        self.density_tracker = TokenizerDensityTracker()
        self._lock = threading.RLock()

    def _create_decoder(self, model, attn: AttentionKind, role_key: str | None = None) -> ResidentDecode | None:
        if attn not in (AttentionKind.FULL, AttentionKind.SLIDING_WINDOW, AttentionKind.HYBRID_LINEAR):
            return None
        jet = getattr(model.config, "model_type", "") == "jet_nemotron"
        if not jet and getattr(model, "_supports_static_cache", True) is False:
            return None
        granule = None
        if role_key is not None and role_key in self.residency.role_table:
            try:
                rb = self.residency.role_context_budget(role_key)
                granule = int(rb.get("optimal_granule") or 0) or None
            except Exception:
                granule = None
        if jet:
            from core.jet_decode import JetDecode
            return JetDecode(model, granule=granule)
        return SafeResidentDecode(model, attention_kind=attn, granule=granule)

    def _build_neuron_attn_ctrl(self, model, role_key: str | None = None):
        if self._neuron_attention_cfg is None:
            return None
        from dataclasses import replace as _dc_replace
        from core.neuron_attention import NeuronAttentionController, NeuronAttentionRouter

        cfg = self._neuron_attention_cfg
        spec = self.residency.role_table.get(role_key) if role_key is not None else None
        router = NeuronAttentionRouter(model, cfg)
        if spec is not None and spec.active_fraction is not None:
            eff_frac = max(0.0, min(1.0, float(spec.active_fraction)))
            keep_r = getattr(spec, "ffn_keep_ratio", None)
            if keep_r is not None and 0.0 < float(keep_r) < 0.999:
                # NF4 pruning rounds widths to a multiple of 64. Budget against
                # actual FFN widths so the configured fraction refers to the original model.
                original = getattr(model.config, "text_config", None) or model.config
                width = getattr(original, "intermediate_size", 0)
                total = width * len(router.handles)
                retained = sum(h.intermediate_size for h in router.handles)
                if total and retained:
                    keep_r = retained / total
                eff_frac = min(1.0, eff_frac / float(keep_r))
            router.config = _dc_replace(cfg, base_active_fraction=eff_frac)
        if spec is not None and getattr(spec, "patch_path", None):
            router.load_protected_from_patch(spec.patch_path)
        return NeuronAttentionController(router, membrane=self.membrane)

    def _role_applier(self, key, handle):
        if handle.applier is None and self._slice_applier is not None:
            factory = getattr(self._slice_applier, "for_role", None)
            handle.applier = factory(key, handle.attribution_ctrl.handles) if factory else self._slice_applier
        return handle.applier

    def _apply_layout(self, key, handle, attribution):
        from core.neuron_attention import NeuronAttentionController, NeuronAttentionRouter
        if handle.decoder is not None:
            handle.decoder.forget()
        applier = self._role_applier(key, handle)
        original = handle.attribution_ctrl.handles
        selections = {}
        if attribution is not None:
            known = {h.layer_idx for h in original}
            if any(s.kind == "ffn" and s.layer_idx not in known for s in attribution.slices):
                raise ValueError("Attribution refers to an unknown layer")
            for h in original:
                ids = _active_neuron_indices(attribution, h.layer_idx, h.intermediate_size)
                if ids is not None:
                    selections[h.layer_idx] = ids
        if handle.neuron_attn_ctrl:
            handle.neuron_attn_ctrl.detach()
        handle.attribution_ctrl.restore()
        use_store = applier is not None
        if use_store and attribution and hasattr(applier, "store"):
            use_store = all(ids and all((layer, s.offset, s.count) in applier.store.entries
                            for s in attribution.active_slices_for(layer)) for layer, ids in selections.items())
            if not use_store:
                applier.restore(handle.model)
        result = applier(handle.model, attribution) if use_store else handle.attribution_ctrl.apply(attribution)
        handle.neuron_attn_ctrl = handle.full_ctrl
        if selections and handle.full_ctrl:
            base = handle.full_ctrl.router
            router = NeuronAttentionRouter(handle.model, base.config)
            for h in router.handles:
                layer = h.layer_idx
                protected = set(base._protected_zero.get(layer, ()))
                if layer in selections:
                    ids = selections[layer]
                    if len(ids) == h.intermediate_size:
                        protected = {pos for pos, idx in enumerate(ids) if idx in protected}
                    elif h.intermediate_size == original[layer].intermediate_size:
                        protected.update(set(range(h.intermediate_size)).difference(ids))
                    else:
                        raise ValueError(f"Loaded neuron width does not match attribution in layer {layer}")
                if protected:
                    router.set_protected_zero_neurons(layer, list(protected))
            handle.neuron_attn_ctrl = NeuronAttentionController(router, membrane=self.membrane)
        handle.weight_bytes = measure_model_bytes(handle.model)
        return result

    def _estimate_prompt_tokens(
        self,
        key: str,
        prompt_text: str,
        *,
        use_chat_template: bool,
        enable_thinking: bool | None,
        system_prompt: str | None,
    ) -> int:
        tok = self.get_tokenizer(key)
        if tok is None:
            tok = self._tokenizers.get(key)
        if tok is None and key in self.residency.role_table:
            spec = self.residency.role_table[key]
            ref = spec.model_path or spec.model_id
            if ref:
                try:
                    from transformers import AutoTokenizer

                    kw = {}
                    if "mistral" in ref.lower() or "ministral" in ref.lower():
                        kw["fix_mistral_regex"] = True
                    tok = AutoTokenizer.from_pretrained(ref, **kw)
                    self._tokenizers[key] = tok
                except Exception:
                    tok = None
        if tok is None:
            return self.density_tracker.estimate_tokens(key, prompt_text)
        formatted = (
            _apply_chat_template(tok, prompt_text, enable_thinking=enable_thinking, system_prompt=system_prompt)
            if use_chat_template
            else prompt_text
        )
        encoded = tok(formatted, return_tensors="pt")
        n_tok = int(encoded["input_ids"].shape[1])
        self.density_tracker.observe(key, formatted, n_tok)
        return n_tok

    def register_model(
        self,
        spec: RoleSpec,
        model,
        tokenizer,
    ) -> None:
        """Attach an already-loaded model & tokenizer to a role slot."""
        key = _role_key(spec.role)
        model.eval()
        _validate_role_vocab(key, model, tokenizer)
        attn = (
            infer_attention_kind(model.config)
            if spec.attention == AttentionKind.AUTO
            else spec.attention
        )
        kv_bpt = spec.kv_bytes_per_token_est or infer_kv_bytes_per_token(model.config)
        native_ctx = spec.native_context or infer_native_context(model.config)
        weight_bytes = measure_model_bytes(model)

        self.residency.add_role(
            spec,
            on_load=self._on_load,
            on_evict=self._on_evict,
        )
        self.residency.update_role_metrics(
            key,
            weight_bytes_est=weight_bytes,
            kv_bytes_per_token_est=kv_bpt,
            attention=attn,
            native_context=native_ctx,
        )
        cfg = getattr(model, "config", None)
        if cfg is not None:
            tcfg = getattr(cfg, "text_config", None) or cfg
            if key not in self.residency.activation_models:
                self.residency.activation_models[key] = ActivationModel.from_geometry(
                    hidden_size=int(getattr(tcfg, "hidden_size", 2048) or 2048),
                    intermediate_size=int(getattr(tcfg, "intermediate_size", 8192) or 8192),
                    num_heads=int(getattr(tcfg, "num_attention_heads", 32) or 32),
                    dtype_bytes=2,
                )
        decoder = self._create_decoder(model, attn, key)
        dev = getattr(model, "device", None)
        if dev is not None and getattr(dev, "type", None) == "cuda":
            self.residency.mark_resident(key, weight_bytes=weight_bytes)
        with self._lock:
            self._handles[key] = _RoleHandle(
                model=model,
                tokenizer=tokenizer,
                attention_kind=attn,
                decoder=decoder,
                attribution_ctrl=AttributionController(model),
                weight_bytes=weight_bytes,
                neuron_attn_ctrl=self._build_neuron_attn_ctrl(model, key),
            )
            self._tokenizers[key] = tokenizer

    def register_lazy(
        self,
        spec: RoleSpec,
        loader: Callable[[RoleSpec], tuple[object, object]],
    ) -> None:
        """Register a role whose model is loaded from disk/mmap only when requested."""
        key = _role_key(spec.role)
        with self._lock:
            self._loaders[key] = loader
        self.residency.add_role(spec, on_load=self._on_load, on_evict=self._on_evict)

    def _on_load(
        self,
        key: str,
        plan,
        attribution: NeuronAttributionMap | None,
    ) -> tuple[int, int]:
        handle = self._handles.get(key)
        if handle is None:
            loader = self._loaders.get(key)
            if loader is None:
                raise RuntimeError(f"No model or lazy loader registered for role {key}")
            spec = self.residency.role_table[key]
            model, tokenizer = loader(spec)
            _validate_role_vocab(key, model, tokenizer)
            model.eval()
            attn = (
                infer_attention_kind(model.config)
                if spec.attention == AttentionKind.AUTO
                else spec.attention
            )
            kv_bpt = spec.kv_bytes_per_token_est or infer_kv_bytes_per_token(model.config)
            native_ctx = spec.native_context or infer_native_context(model.config)
            weight_bytes = measure_model_bytes(model)
            self.residency.update_role_metrics(
                key,
                weight_bytes_est=weight_bytes,
                kv_bytes_per_token_est=kv_bpt,
                attention=attn,
                native_context=native_ctx,
            )
            tcfg = getattr(getattr(model, "config", None), "text_config", None) or getattr(model, "config", None)
            if tcfg is not None and key not in self.residency.activation_models:
                self.residency.activation_models[key] = ActivationModel.from_geometry(
                    hidden_size=int(getattr(tcfg, "hidden_size", 2048) or 2048),
                    intermediate_size=int(getattr(tcfg, "intermediate_size", 8192) or 8192),
                    num_heads=int(getattr(tcfg, "num_attention_heads", 32) or 32),
                    dtype_bytes=2,
                )
            decoder = self._create_decoder(model, attn, key)
            handle = _RoleHandle(
                model=model,
                tokenizer=tokenizer,
                attention_kind=attn,
                decoder=decoder,
                attribution_ctrl=AttributionController(model),
                weight_bytes=weight_bytes,
                neuron_attn_ctrl=self._build_neuron_attn_ctrl(model, key),
            )
            self._tokenizers[key] = tokenizer
            self._handles[key] = handle

        # When swapping neuron signature, drop any captured CUDA graph before modifying modules.
        self._apply_layout(key, handle, attribution)
        kv_bytes = handle.decoder.nbytes() if handle.decoder is not None else 0
        return handle.weight_bytes, kv_bytes

    def _on_evict(self, key: str) -> None:
        handle = self._handles.pop(key, None)
        if handle is None:
            return
        if self.residency.shared_weights is not None:
            self.residency.shared_weights.release(key)
        if self.membrane is not None:
            self.membrane.release_role(key)
        if handle.decoder is not None:
            handle.decoder.forget()
        if handle.neuron_attn_ctrl is not None:
            handle.neuron_attn_ctrl.detach()
        handle.attribution_ctrl.restore()
        if hasattr(handle.applier, "release"):
            handle.applier.release()
        del handle
        gc.collect()

    def get_tokenizer(self, role: Role | str):
        """Return the loaded tokenizer for ``role`` (or ``None`` if not currently resident)."""
        handle = self._handles.get(_role_key(role))
        return getattr(handle, "tokenizer", None) if handle is not None else None

    def get_harness(self, role: Role | str):
        """Return a single-sequence ``TextHarness`` bound to a loaded role inside ``RoleEngine``."""
        from core.khemkapital_agent import TextHarness

        key = _role_key(role)
        if key not in self._handles:
            with self.residency.hold(key, needed_tokens=64, kv_align=False):
                return TextHarness.from_role_engine(self, key)
        return TextHarness.from_role_engine(self, key)

    def calibrate_neuron_attention(
        self,
        role: Role | str,
        prompts: list[str],
        *,
        ema: float = 0.0,
    ) -> int:
        """Refine ``NeuronAttentionRouter`` cluster keys for ``role`` from representative text prompts."""
        import torch

        key = _role_key(role)
        with self.residency.hold(key, needed_tokens=256, kv_align=False):
            handle = self._handles[key]
            ctrl = handle.neuron_attn_ctrl
            if ctrl is None:
                return 0
            dev = getattr(handle.model, "device", torch.device("cpu"))
            batches = []
            for p in prompts:
                enc = handle.tokenizer(p, return_tensors="pt", truncation=True, max_length=256)
                batches.append({k: v.to(dev) for k, v in enc.items() if k in ("input_ids", "attention_mask")})
            for h in ctrl.router.handles:
                ctrl.router._ensure_layer_keys(h.layer_idx)
            updated = ctrl.router.calibrate_from_activations(batches, ema=ema)
            if handle.decoder is not None:
                handle.decoder.forget()
            return updated

    def route_store_slices(
        self,
        role: Role | str,
        task_signature: str,
        query_text: str,
    ) -> dict:
        """Dynamically select & mount ``.nstore`` FFN slices via ``NeuronAttentionRouter.apply_to_store``."""
        import torch
        from core.runtime import PrecisionTier

        key = _role_key(role)
        if self._slice_applier is None:
            return {"signature": "full", "layers_loaded": 0}
        with self.residency.hold(key, needed_tokens=64, kv_align=False):
            handle = self._handles[key]
            ctrl = handle.full_ctrl
            if ctrl is None or self._role_applier(key, handle) is None:
                return {"signature": "full", "layers_loaded": 0}
            dev = getattr(handle.model, "device", torch.device("cpu"))
            ids = handle.tokenizer(query_text, return_tensors="pt", truncation=True, max_length=128)["input_ids"].to(dev)
            with torch.inference_mode():
                emb = handle.model.get_input_embeddings()(ids).mean(dim=1).squeeze(0).detach()
            queries = {h.layer_idx: emb for h in ctrl.router.handles}
            unc = self.membrane.role_uncertainty(key) if self.membrane is not None else 0.0
            def apply(model, layout):
                return self._apply_layout(key, handle, layout)
            res = ctrl.router.apply_to_store(handle.model, apply, key, task_signature, queries,
                                             uncertainty=unc, precision=PrecisionTier.NF4)
            return res

    @observe_generation
    def generate(
        self,
        role: Role | str,
        prompt_or_ids,
        *,
        max_new_tokens: int | None = None,
        scope: str | None = None,
        attribution: NeuronAttributionMap | None = None,
        segment: int | None = 512,
        cancel_event=None,
        use_chat_template: bool = False,
        enable_thinking: bool | None = None,
        system_prompt: str | None = None,
        on_token: Callable[[int], None] | None = None,
        json_mode: bool = False,
        tool_schemas: dict[str, dict] | None = None,
        exact_choices: list[str] | tuple[str, ...] | None = None,
        choice_prefix: str | None = None,
        choice_options: list[str] | tuple[str, ...] | None = None,
        capture_latent_slot: str | None = None,
        read_latent_slot: str | None = None,
        latent_alpha: float = 0.05,
        **generation_kwargs,
    ) -> GenerationResult:
        """Run one text generation turn under the residency manager and Khemkapital Agent decoder.

        ``max_new_tokens=None`` generates without any artificial token limit until EOS (or cancel),
        growing Khemkapital Agent's KV cache on demand by ``GRANULE`` steps.
        """
        import torch

        key = _role_key(role)
        if max_new_tokens is not None and int(max_new_tokens) <= 0:
            raise ValueError("max_new_tokens must be positive or None")

        handle = self._handles.get(key)
        spec_cur = self.residency.role_table.get(key)
        if enable_thinking is None and spec_cur is not None and getattr(spec_cur, "enable_thinking", None) is not None:
            enable_thinking = bool(spec_cur.enable_thinking)
        if system_prompt is None and use_chat_template and spec_cur is not None and getattr(spec_cur, "compact_system_prompt", None):
            system_prompt = spec_cur.compact_system_prompt
        if isinstance(prompt_or_ids, str):
            estimated_prompt = self._estimate_prompt_tokens(
                key,
                prompt_or_ids,
                use_chat_template=use_chat_template,
                enable_thinking=enable_thinking,
                system_prompt=system_prompt,
            )
        else:
            estimated_prompt = int(prompt_or_ids.shape[1])

        # Do not inflate KV reservation with an arbitrary future ceiling; Khemkapital Agent grows on demand by GRANULE.
        reserve_tokens = estimated_prompt + (int(max_new_tokens) if max_new_tokens is not None else 0)
        needs_kv_align = (handle is None or handle.decoder is not None) and not exact_choices and not read_latent_slot
        kv_granule = None
        if needs_kv_align:
            kv_granule = (handle.decoder.granule if handle is not None else
                          self.residency.role_context_budget(key)["optimal_granule"])
            reserve_tokens = estimated_prompt + (int(max_new_tokens) if max_new_tokens is not None else 1)
        force_eager = bool(exact_choices or read_latent_slot)
        fallback_reason: str | None = (
            "exact_choice" if exact_choices else ("latent_bridge_inputs_embeds" if read_latent_slot else None)
        )
        def admit(granule):
            hold_cm = self.residency.hold(
                key,
                needed_tokens=reserve_tokens,
                attribution=attribution,
                cancel_event=cancel_event,
                kv_align=needs_kv_align,
                kv_granule=granule,
            )
            return hold_cm, hold_cm.__enter__()
        try:
            try:
                hold_cm, plan = admit(kv_granule)
            except MemoryBudgetError:
                if handle is not None or not kv_granule:
                    raise
                base = self.residency.role_context_budget(key).get("base_granule")
                if not base or base >= kv_granule:
                    raise
                kv_granule = base
                hold_cm, plan = admit(base)
        except MemoryBudgetError:
            # Tight-VRAM safety fallback: defragment, evict non-target resident roles, drop padded StaticCache, retry eager.
            if handle is not None and handle.decoder is not None:
                handle.decoder.forget()
                self.residency.update_slot_kv(key, kv_capacity_tokens=0, kv_bytes=0)
            for other in list(self._handles.keys()):
                if other != key:
                    try:
                        self.residency.evict(other)
                    except Exception:
                        pass
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            force_eager = True
            fallback_reason = fallback_reason or "tight_vram_kv_align"
            hold_cm = self.residency.hold(
                key,
                needed_tokens=reserve_tokens,
                attribution=attribution,
                cancel_event=cancel_event,
                kv_align=False,
            )
            plan = hold_cm.__enter__()
        try:
            handle = self._handles[key]
            if plan.requires_load and handle.decoder is not None and kv_granule:
                handle.decoder.granule = kv_granule
            model = handle.model
            tokenizer = handle.tokenizer
            device = getattr(model, "device", torch.device("cpu"))

            if isinstance(prompt_or_ids, str):
                prompt_text = (
                    _apply_chat_template(
                        tokenizer,
                        prompt_or_ids,
                        enable_thinking=enable_thinking,
                        system_prompt=system_prompt,
                    )
                    if use_chat_template
                    else prompt_or_ids
                )
                input_ids = tokenizer(prompt_text, return_tensors="pt")["input_ids"].to(device)
            else:
                input_ids = prompt_or_ids.to(device)

            prompt_len = int(input_ids.shape[1])
            scope_hash = sha256(scope.encode("utf-8")).hexdigest() if scope is not None else None
            decoder = None if force_eager else handle.decoder
            eos_ids = _resolve_eos_ids(model, tokenizer)
            do_sample = bool(generation_kwargs.get("do_sample", False))
            temperature = float(generation_kwargs.get("temperature", 1.0))

            use_neuron_attn = handle.neuron_attn_ctrl is not None
            if (
                use_neuron_attn
                and self._slice_applier is not None
                and attribution is None
                and isinstance(prompt_or_ids, str)
                and handle.neuron_attn_ctrl.router.config.mode == "cluster"
            ):
                self.route_store_slices(key, scope or "dynamic", prompt_or_ids)
            na_changed = False
            if use_neuron_attn and not exact_choices:
                unc = self.membrane.role_uncertainty(key) if self.membrane is not None else 0.0
                na_changed = handle.neuron_attn_ctrl.prepare_budget(unc)

            with torch.inference_mode():
                # Optional exact constrained-choice fast path (guarantees valid enum/ranking JSON, 0 <think> waste).
                if exact_choices:
                    from core.constrained_json import generate_exact_choice

                    chosen, sequences = generate_exact_choice(
                        model,
                        tokenizer,
                        input_ids,
                        exact_choices,
                        eos_ids=eos_ids,
                        attention_mask=torch.ones_like(input_ids),
                    )
                    new_ids = sequences[:, prompt_len:]
                    if on_token is not None:
                        for tid in new_ids[0].tolist():
                            on_token(int(tid))
                    return GenerationResult(
                        role=key,
                        task_signature=attribution.task_signature if attribution is not None else "full",
                        text=chosen,
                        output_ids=new_ids,
                        prompt_tokens=prompt_len,
                        new_tokens=int(new_ids.shape[1]),
                        cached_tokens=0,
                        receipt={
                            "mode": "constrained_exact_choice",
                            "fallback_reason": fallback_reason,
                            "captured": False,
                            "replayed_tokens": 0,
                        },
                        allocation_plan=plan,
                    )

                # Optional cross-LLM latent membrane conditioning prefix (norm-matched, safely gated).
                latent_in_meta: dict = {}
                inputs_embeds_override = None
                if read_latent_slot and self.membrane is not None:
                    try:
                        lat_vec = self.membrane.read_latent_for_role(key, read_latent_slot)
                        emb_layer = model.get_input_embeddings()
                        if lat_vec is not None and emb_layer is not None:
                            tok_emb = emb_layer(input_ids)
                            rms = float(tok_emb.float().norm(dim=-1).mean().item())
                            lv = lat_vec.to(device=tok_emb.device, dtype=tok_emb.dtype).view(1, 1, -1)
                            l_norm = float(lv.float().norm().item())
                            if lv.shape[-1] == tok_emb.shape[-1] and l_norm > 1e-6:
                                scaled = lv * (float(latent_alpha) * rms / l_norm)
                                inputs_embeds_override = torch.cat([scaled, tok_emb], dim=1)
                                latent_in_meta = {
                                    "latent_bridge_in": str(read_latent_slot),
                                    "latent_bridge_alpha": float(latent_alpha),
                                    "latent_bridge_norm": round(float(scaled.float().norm().item()), 4),
                                }
                    except Exception as _lat_exc:
                        latent_in_meta = {"latent_bridge_error": f"{type(_lat_exc).__name__}: {_lat_exc}"}

        # Optional constrained JSON / tool-call / enum-prefix logits processor (works for bounded AND unbounded).
                if choice_options and choice_prefix is not None and "logits_processor" not in generation_kwargs:
                    from core.constrained_json import constrained_json_choice_logits_fn

                    generation_kwargs["logits_processor"] = [
                        constrained_json_choice_logits_fn(
                            tokenizer,
                            prompt_len,
                            str(choice_prefix),
                            list(choice_options),
                        )
                    ]
                elif (json_mode or tool_schemas) and "logits_processor" not in generation_kwargs:
                    if tool_schemas:
                        from core.constrained_json import make_tool_call_logits_processor

                        generation_kwargs["logits_processor"] = [
                            make_tool_call_logits_processor(
                                tokenizer,
                                prompt_len,
                                tool_schemas,
                                eos_token_ids=eos_ids,
                                greedy_early_exit=(not do_sample),
                            )
                        ]
                    else:
                        from core.constrained_json import make_json_object_logits_processor

                        generation_kwargs["logits_processor"] = [
                            make_json_object_logits_processor(
                                tokenizer,
                                prompt_len,
                                eos_token_ids=eos_ids,
                                greedy_early_exit=(not do_sample),
                            )
                        ]

                # In-flight degenerate repetition stopper (kills 00000/phrase loops at ~24 tokens instead of 640!).
                _loop_stopper = _DegenerateLoopStopper(prompt_len)
                if "stopping_criteria" not in generation_kwargs:
                    try:
                        from transformers import StoppingCriteriaList

                        generation_kwargs["stopping_criteria"] = StoppingCriteriaList([_loop_stopper])
                    except Exception:
                        pass

                if decoder is not None and input_ids.is_cuda and inputs_embeds_override is None:
                    try:
                        # Recapture CUDA Graph cleanly only when membrane uncertainty altered k.
                        if na_changed:
                            decoder.forget()
                        needed = prompt_len + (int(max_new_tokens) if max_new_tokens is not None else 1)
                        decoder.prepare(scope_hash, input_ids[0].tolist(), needed=needed)
                        self.residency.update_slot_kv(
                            key,
                            kv_capacity_tokens=decoder.capacity,
                            kv_bytes=decoder.nbytes(),
                        )
                        if use_neuron_attn:
                            handle.neuron_attn_ctrl.attach()
                        try:
                            gstats: dict = {"replayed_before_grow": 0, "kv_growths": 0}
                            if max_new_tokens is None:
                                _g_rb = None
                                try:
                                    _g_rb = self.residency.role_context_budget(key)
                                except Exception:
                                    _g_rb = None
                                _g_spec = self.residency.role_table.get(key)
                                _g_kv_bpt = int(getattr(_g_spec, "kv_bytes_per_token_est", 0) or 0)
                                # Compaction estimates are advisory. Check free memory at each growth.
                                _g_max_tok = getattr(_g_spec, "native_context", None)
                                _g_margin = int(_g_rb.get("margin_bytes", 0)) if _g_rb else 0
                                sequences = _generate_unbounded_graph(
                                    model,
                                    input_ids,
                                    decoder,
                                    segment,
                                    eos_ids,
                                    cancel_event=cancel_event,
                                    do_sample=do_sample,
                                    temperature=temperature,
                                    on_token=on_token,
                                    graph_stats=gstats,
                                    logits_processor=generation_kwargs.get("logits_processor"),
                                    stopping_criteria=generation_kwargs.get("stopping_criteria"),
                                    max_total_tokens=_g_max_tok,
                                    kv_bytes_per_token=_g_kv_bpt,
                                    margin_bytes=_g_margin,
                                )
                            else:
                                _gen_extra = {"streamer": _OnTokenStreamer(on_token)} if on_token is not None else {}
                                with decoder:
                                    decoder.prefill(input_ids, segment, cancel_event=cancel_event)
                                    output = model.generate(
                                        input_ids=input_ids,
                                        attention_mask=torch.ones_like(input_ids),
                                        past_key_values=decoder.cache,
                                        max_new_tokens=int(max_new_tokens),
                                        use_cache=True,
                                        cache_implementation=None,
                                        prefill_chunk_size=None,
                                        disable_compile=True,
                                        **_gen_extra,
                                        **generation_kwargs,
                                    )
                                    sequences = getattr(output, "sequences", output)
                        finally:
                            if use_neuron_attn:
                                handle.neuron_attn_ctrl.detach()
                        cached = decoder.finish(sequences[0].tolist())
                        self.residency.update_slot_kv(
                            key,
                            kv_capacity_tokens=decoder.capacity,
                            kv_bytes=decoder.nbytes(),
                        )
                        receipt = dict(
                            decoder.receipt,
                            replayed_tokens=int(gstats["replayed_before_grow"]) + int(decoder.receipt.get("replayed_tokens", 0)),
                            kv_growths=int(gstats["kv_growths"]),
                            resident_bytes=decoder.nbytes(),
                            mode=("khemkapital_agent_graph_neuron_attention" if use_neuron_attn else "khemkapital_agent_graph"),
                        )
                        if "stop_reason" in gstats:
                            receipt["stop_reason"] = str(gstats["stop_reason"])
                        if "vram_detail" in gstats:
                            receipt["vram_detail"] = gstats["vram_detail"]
                        if use_neuron_attn:
                            handle.neuron_attn_ctrl.record_turn(int(sequences.shape[1] - prompt_len))
                            receipt["neuron_attention"] = handle.neuron_attn_ctrl.router.stats()
                            receipt["neuron_attention_flops"] = handle.neuron_attn_ctrl.measure_flops_ratio()
                            receipt["neuron_attention_recaptured"] = bool(na_changed)
                    except BaseException:
                        decoder.forget()
                        self.residency.update_slot_kv(key, kv_capacity_tokens=0, kv_bytes=0)
                        raise
                else:
                    # Free any resident StaticCache + CUDA Graph BEFORE running eager SDPA on tight VRAM (prevents OOM).
                    if handle.decoder is not None and input_ids.is_cuda:
                        try:
                            handle.decoder.forget()
                            self.residency.update_slot_kv(key, kv_capacity_tokens=0, kv_bytes=0)
                        except Exception:
                            pass
                        gc.collect()
                        torch.cuda.empty_cache()
                    if use_neuron_attn:
                        handle.neuron_attn_ctrl.attach()
                    try:
                        _dyn_chunk = None
                        if input_ids.is_cuda:
                            try:
                                _rb = self.residency.role_context_budget(key)
                                _dyn_chunk = max(64, int(_rb.get("safe_prefill_chunk", 512)))
                            except Exception:
                                _dyn_chunk = None
                        if max_new_tokens is None:
                            sequences = _generate_unbounded_eager(
                                model,
                                input_ids,
                                eos_ids,
                                cancel_event=cancel_event,
                                do_sample=do_sample,
                                temperature=temperature,
                                on_token=on_token,
                                logits_processor=generation_kwargs.get("logits_processor"),
                                stopping_criteria=generation_kwargs.get("stopping_criteria"),
                                prefill_chunk=_dyn_chunk,
                            )
                        else:
                            _gen_extra = {"streamer": _OnTokenStreamer(on_token)} if on_token is not None else {}
                            if inputs_embeds_override is not None:
                                _attn_e = torch.ones((1, int(inputs_embeds_override.shape[1])), dtype=torch.long, device=device)
                                output = model.generate(
                                    inputs_embeds=inputs_embeds_override,
                                    attention_mask=_attn_e,
                                    max_new_tokens=int(max_new_tokens),
                                    use_cache=True,
                                    **_gen_extra,
                                    **generation_kwargs,
                                )
                                gen_only = getattr(output, "sequences", output)
                                # HF returns only newly generated tokens when called with inputs_embeds.
                                if int(gen_only.shape[1]) < int(input_ids.shape[1]):
                                    sequences = torch.cat([input_ids, gen_only.to(input_ids.device)], dim=1)
                                else:
                                    sequences = gen_only
                            else:
                                # Dynamic chunked prefill driven by live L1 quadratic activation model.
                                # Feed ONLY the final token to model.generate() after prefilling [0..prompt_len-1]
                                # to avoid double prefill!
                                _prefill_past = None
                                _gen_ids = input_ids
                                if input_ids.is_cuda and _dyn_chunk is not None and prompt_len - 1 > _dyn_chunk:
                                    _pos = 0
                                    while _pos < prompt_len - 1:
                                        _end = min(prompt_len - 1, _pos + _dyn_chunk)
                                        _out_c = model(
                                            input_ids=input_ids[:, _pos:_end],
                                            attention_mask=torch.ones((1, _end), dtype=torch.long, device=device),
                                            past_key_values=_prefill_past,
                                            use_cache=True,
                                            logits_to_keep=1,
                                        )
                                        _prefill_past = _out_c.past_key_values
                                        del _out_c
                                        _pos = _end
                                    _gen_ids = input_ids[:, -1:]
                                    _gen_mask = torch.ones((1, prompt_len), dtype=torch.long, device=device)
                                    _past_kw = {
                                        "past_key_values": _prefill_past,
                                        "attention_mask": _gen_mask,
                                        "cache_position": torch.tensor([prompt_len - 1], dtype=torch.long, device=device),
                                    }
                                else:
                                    _past_kw = {"attention_mask": torch.ones_like(input_ids)}
                                _base_rp = {}
                                if getattr(tokenizer, "_khemkapital_agent_base_qa_mode", False) and "repetition_penalty" not in generation_kwargs:
                                    _rp = adaptive_repetition_penalty(prompt_or_ids if isinstance(prompt_or_ids, str) else "")
                                    if _rp > 1.0:
                                        _base_rp["repetition_penalty"] = _rp
                                output = model.generate(
                                    input_ids=_gen_ids,
                                    max_new_tokens=int(max_new_tokens),
                                    use_cache=True,
                                    **_past_kw,
                                    **_base_rp,
                                    **_gen_extra,
                                    **generation_kwargs,
                                )
                                gen_out = getattr(output, "sequences", output)
                                if _prefill_past is not None and int(gen_out.shape[1]) < prompt_len:
                                    sequences = torch.cat([input_ids[:, :-1], gen_out.to(input_ids.device)], dim=1)
                                else:
                                    sequences = gen_out
                    finally:
                        if use_neuron_attn:
                            handle.neuron_attn_ctrl.detach()
                    cached = 0
                    receipt = {
                        "mode": (
                            "eager_neuron_attention"
                            if use_neuron_attn
                            else ("eager_hybrid" if handle.attention_kind == AttentionKind.HYBRID_LINEAR else "eager_cpu")
                        ),
                        "attention_kind": handle.attention_kind.value,
                        "captured": False,
                        "replayed_tokens": 0,
                        **({"fallback_reason": fallback_reason} if fallback_reason else {}),
                        **latent_in_meta,
                    }
                    if use_neuron_attn:
                        handle.neuron_attn_ctrl.record_turn(int(sequences.shape[1] - prompt_len))
                        receipt["neuron_attention"] = handle.neuron_attn_ctrl.router.stats()
                        receipt["neuron_attention_flops"] = handle.neuron_attn_ctrl.measure_flops_ratio()
                if _loop_stopper.triggered:
                    receipt["loop_stopped"] = True

            # Optional capture of last hidden state into the shared latent Gaussian membrane
            # using exact full-vocabulary Shannon entropy (logsumexp) and full-sequence chunked mean-pooling.
            if capture_latent_slot and self.membrane is not None:
                try:
                    adapters = getattr(self.membrane, "_adapters", {})
                    if key in adapters:
                        with torch.inference_mode():
                            total_seq = int(sequences.shape[1])
                            try:
                                _rb_lat = self.residency.role_context_budget(key)
                                _lat_chunk = max(64, int(_rb_lat.get("safe_prefill_chunk", 512)))
                            except Exception:
                                _lat_chunk = 512
                            h_sum = None
                            h_cnt = 0
                            last_h_tok = None
                            last_logits = None
                            base = getattr(model, "model", None)
                            for _st in range(0, total_seq, _lat_chunk):
                                _en = min(total_seq, _st + _lat_chunk)
                                _c_ids = sequences[:, _st:_en]
                                _c_mask = torch.ones_like(_c_ids)
                                if base is not None and callable(base):
                                    h_out = base(input_ids=_c_ids, attention_mask=_c_mask, use_cache=False)
                                    h_cur = getattr(h_out, "last_hidden_state", h_out[0])[0].detach().float()
                                else:
                                    h_out = model(input_ids=_c_ids, attention_mask=_c_mask, use_cache=False, output_hidden_states=True)
                                    h_cur = h_out.hidden_states[-1][0].detach().float()
                                    if _en == total_seq and hasattr(h_out, "logits") and h_out.logits is not None:
                                        last_logits = h_out.logits[0, -1].float()
                                h_sum = h_cur.sum(dim=0) if h_sum is None else (h_sum + h_cur.sum(dim=0))
                                h_cnt += int(h_cur.shape[0])
                                if _en == total_seq:
                                    last_h_tok = h_cur[-1:]
                            if last_logits is None and last_h_tok is not None and base is not None:
                                head = model.get_output_embeddings()
                                if head is not None and callable(head):
                                    last_logits = head(last_h_tok.to(dtype=next(head.parameters()).dtype if list(head.parameters()) else h_sum.dtype).unsqueeze(0))[0, 0].float()
                            if last_logits is not None and last_logits.numel() > 1:
                                from core.membrane import logit_entropy_variance
                                entropy, variance = logit_entropy_variance(torch.softmax(last_logits, dim=-1))
                                receipt["logit_entropy"] = round(entropy, 4)
                                receipt["logit_variance"] = round(variance, 4)
                            pooled = (h_sum / max(1, h_cnt)).cpu()
                        gen_txt_lat = tokenizer.decode(sequences[0, prompt_len:], skip_special_tokens=True) if tokenizer is not None else ""
                        self.membrane.propose_from_hidden(
                            role=key,
                            slot_id=str(capture_latent_slot),
                            kind="fact",
                            content=gen_txt_lat,
                            hidden_state=pooled,
                            logit_variance=receipt.get("logit_variance"),
                            verified=False,
                        )
                        receipt["latent_bridge_out"] = str(capture_latent_slot)
                except Exception as _cap_exc:
                    receipt["latent_bridge_out_error"] = f"{type(_cap_exc).__name__}: {_cap_exc}"

            if torch.cuda.is_available() and input_ids.is_cuda:
                try:
                    self.residency.frag_tracker.observe(
                        max(0, int(torch.cuda.memory_reserved()) - int(torch.cuda.memory_allocated()))
                    )
                except Exception:
                    pass

            if self.membrane is not None:
                self.membrane.record_role_cache(
                    key,
                    kv_tokens=(cached if decoder is not None else int(sequences.shape[1])),
                    capacity=(decoder.capacity if decoder is not None else int(sequences.shape[1])),
                    prefix_digest=(scope_hash or ""),
                )
                if "neuron_attention_flops" in receipt:
                    self.membrane.record_neuron_budget(
                        key, unc, receipt["neuron_attention_flops"], bool(receipt.get("captured"))
                    )
                if use_neuron_attn:
                    receipt["role_uncertainty"] = unc
                receipt["membrane_stagnating"] = bool(self.membrane.is_stagnating())

            new_ids = sequences[:, prompt_len:]
            text = tokenizer.decode(new_ids[0], skip_special_tokens=True) if tokenizer is not None else ""
            if getattr(tokenizer, "_khemkapital_agent_base_qa_mode", False) and text:
                for stop_sep in ("\n\nQuestion:", "\nQuestion:", "\n\nUser:", "\nUser:", "\n<|im_end|>", "\n<|endoftext|>"):
                    idx_sep = text.find(stop_sep)
                    if idx_sep != -1:
                        text = text[:idx_sep]
                text = text.strip()
            return GenerationResult(
                role=key,
                task_signature=attribution.task_signature if attribution is not None else "full",
                text=text,
                output_ids=new_ids,
                prompt_tokens=prompt_len,
                new_tokens=int(new_ids.shape[1]),
                cached_tokens=cached,
                receipt=receipt,
                allocation_plan=plan,
            )
        finally:
            if fallback_reason == "tight_vram_kv_align" and torch.cuda.is_available():
                gc.collect()
                torch.cuda.empty_cache()
            hold_cm.__exit__(*sys.exc_info())

    def unload(self, role: Role | str) -> None:
        self.residency.evict(role)

    def unload_all(self) -> None:
        for key in list(self.residency.role_table.keys()):
            self.residency.evict(key)
