"""Noyau d'ordonnancement et de budget mémoire agnostique au modèle (VRAM / RAM / résidence).

Chemin:
    probe_memory() -> MemoryBudget -> ResidencyManager.role_context_budget() / plan() / hold()
        <- SharedWeights.credit() (poids NF4 partagés sur petite carte)
        <- ZurekPointerMembrane.allocation_hint() (``growth_p90`` issu de Feedback)
        -> RoleEngine / TextHarness / FractalAgent / API / UI

Contrats:
    - Aucune famille de modèle codée en dur: attention, contexte natif et KV octets/token sont inférés de la config.
    - ``plan()`` calcule l'admission/éviction sans muter l'état matériel; ``hold()`` garantit ``in_use`` cohérent.
    - ``growth_p90 > 0`` ne double ``optimal_granule`` au rechargement que si ``headroom >= 2 * granule * kv_bpt``.
    - Expose ``predicted_chunk_activation_bytes = ActivationModel.predict(safe_prefill_chunk)``.

Math:
    - headroom = usable_free + already_kv - (0 si résident sinon weight) - margin_bytes.
    - max_tokens = min(native_context, max(0, headroom - granule * kv_bpt) // kv_bpt).
    - safe_prefill_chunk = solve_max_chunk(headroom // 4) (CUDA) ou headroom // 2 (CPU) selon A(c).
"""

from __future__ import annotations

import ctypes
import json
import sys
import threading
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Callable

from core.alloc import (
    ActivationModel,
    FragmentationTracker,
    compute_compact_ratio,
    compute_optimal_granule,
)
from core.graph_decode import ResidentDecode

MIB = 1024 * 1024
GIB = 1024 * MIB


class Role(str, Enum):
    """Canonical agent roles. Custom string roles are also supported in ``ResidencyManager``."""

    CTRL = "CTRL"
    FORMAL = "FORMAL"
    CODE = "CODE"
    CONTEXT = "CONTEXT"


class ResidencyPolicy(str, Enum):
    ALWAYS_RESIDENT = "always_resident"
    HOT_SWAP = "hot_swap"
    HOT_SWAP_OFFLOAD = "hot_swap_offload"


class AttentionKind(str, Enum):
    AUTO = "auto"
    FULL = "full"
    SLIDING_WINDOW = "sliding_window"
    HYBRID_LINEAR = "hybrid_linear"


class PrecisionTier(str, Enum):
    UNLOADED = "unloaded"
    NF4 = "nf4"
    INT8 = "int8"
    FP16 = "fp16"
    BF16 = "bf16"


class NeuronTier(str, Enum):
    CORE = "core"          # Tier 0: always resident in VRAM for this role
    TASK = "task"          # Tier 1: hot-loaded for a given (role, task_signature)
    DORMANT = "dormant"    # Tier 2: kept off-VRAM (RAM/mmap/disk) or skipped


class MemoryBudgetError(RuntimeError):
    """Raised when a role + KV cache cannot fit within usable VRAM even after evictions."""


def _role_key(role: Role | str) -> str:
    return role.value if isinstance(role, Role) else str(role)


@dataclass(frozen=True)
class RoleSpec:
    """Declarative slot describing one role in the scheduler. Works with any local causal LM."""

    role: str
    model_id: str
    policy: ResidencyPolicy = ResidencyPolicy.HOT_SWAP_OFFLOAD
    priority: int = 50
    attention: AttentionKind = AttentionKind.AUTO
    weight_bytes_est: int = 0
    kv_bytes_per_token_est: int = 0
    native_context: int | None = None
    default_min_kv_tokens: int = ResidentDecode.GRANULE
    model_path: str | None = None
    description: str = ""
    active_fraction: float | None = None
    enable_thinking: bool | None = None
    compact_system_prompt: str | None = None
    patch_path: str | None = None
    tied_embed_nf4: bool = False
    ffn_keep_ratio: float | None = None

    def to_dict(self) -> dict:
        out = {
            "role": self.role,
            "model_id": self.model_id,
            "policy": self.policy.value,
            "priority": self.priority,
            "attention": self.attention.value,
            "weight_bytes_est": self.weight_bytes_est,
            "kv_bytes_per_token_est": self.kv_bytes_per_token_est,
            "native_context": self.native_context,
            "default_min_kv_tokens": self.default_min_kv_tokens,
            "model_path": self.model_path,
        }
        if self.description:
            out["description"] = self.description
        if self.active_fraction is not None:
            out["active_fraction"] = float(self.active_fraction)
        if self.enable_thinking is not None:
            out["enable_thinking"] = bool(self.enable_thinking)
        if self.compact_system_prompt:
            out["compact_system_prompt"] = self.compact_system_prompt
        if self.patch_path:
            out["patch_path"] = self.patch_path
        if self.tied_embed_nf4:
            out["tied_embed_nf4"] = True
        if self.ffn_keep_ratio is not None:
            out["ffn_keep_ratio"] = float(self.ffn_keep_ratio)
        return out

    @classmethod
    def from_dict(cls, data: dict) -> RoleSpec:
        return cls(
            role=_role_key(data["role"]),
            model_id=str(data["model_id"]),
            policy=ResidencyPolicy(data.get("policy", ResidencyPolicy.HOT_SWAP_OFFLOAD.value)),
            priority=int(data.get("priority", 50)),
            attention=AttentionKind(data.get("attention", AttentionKind.AUTO.value)),
            weight_bytes_est=int(data.get("weight_bytes_est", 0)),
            kv_bytes_per_token_est=int(data.get("kv_bytes_per_token_est", 0)),
            native_context=(
                None if data.get("native_context") is None else int(data["native_context"])
            ),
            default_min_kv_tokens=int(data.get("default_min_kv_tokens", ResidentDecode.GRANULE)),
            model_path=data.get("model_path"),
            description=str(data.get("description", "") or ""),
            active_fraction=(float(data["active_fraction"]) if data.get("active_fraction") is not None else None),
            enable_thinking=(bool(data["enable_thinking"]) if data.get("enable_thinking") is not None else None),
            compact_system_prompt=(str(data["compact_system_prompt"]) if data.get("compact_system_prompt") else None),
            patch_path=(str(data["patch_path"]) if data.get("patch_path") else None),
            tied_embed_nf4=bool(data.get("tied_embed_nf4", False)),
            ffn_keep_ratio=(float(data["ffn_keep_ratio"]) if data.get("ffn_keep_ratio") is not None else None),
        )


def load_role_table(path: str | Path) -> dict[str, RoleSpec]:
    """Load a user-defined role table from JSON."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw.get("roles", raw) if isinstance(raw, dict) else raw
    if isinstance(items, dict):
        return {
            _role_key(k): RoleSpec.from_dict({**v, "role": k})
            for k, v in items.items()
        }
    return {spec.role: spec for spec in (RoleSpec.from_dict(item) for item in items)}


def save_role_table(table: dict[str, RoleSpec], path: str | Path) -> Path:
    target = Path(path)
    payload = {
        "schema": "role_table_v1",
        "roles": {key: spec.to_dict() for key, spec in table.items()},
    }
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return target


def infer_attention_kind(config) -> AttentionKind:
    """Detect attention cache class generically from any Hugging Face model config."""
    text_cfg = getattr(config, "text_config", None) or config
    layer_types = getattr(text_cfg, "layer_types", None) or ()
    if any(
        tok in str(t).lower() or str(t).lower() == "jet"
        for t in layer_types
        for tok in ("linear", "mamba", "delta")
    ):
        return AttentionKind.HYBRID_LINEAR
    if any("sliding" in str(t).lower() for t in layer_types):
        return AttentionKind.SLIDING_WINDOW
    sliding = getattr(text_cfg, "sliding_window", None)
    use_sliding = getattr(text_cfg, "use_sliding_window", None)
    if sliding and use_sliding is not False:
        return AttentionKind.SLIDING_WINDOW
    return AttentionKind.FULL


def infer_kv_bytes_per_token(config, dtype_bytes: int = 2) -> int:
    """Estimate KV cache bytes per token directly from any model config (no hardcoded model table)."""
    text_cfg = getattr(config, "text_config", None) or config
    num_layers = int(getattr(text_cfg, "num_hidden_layers", 0) or 0)
    num_heads = int(getattr(text_cfg, "num_attention_heads", 0) or 0)
    num_kv_heads = int(getattr(text_cfg, "num_key_value_heads", num_heads) or 0)
    hidden = int(getattr(text_cfg, "hidden_size", 0) or 0)
    head_dim = int(getattr(text_cfg, "head_dim", 0) or (hidden // num_heads if num_heads else 0))
    if not (num_layers and num_kv_heads and head_dim):
        return 0

    layer_types = getattr(text_cfg, "layer_types", None)
    if layer_types:
        attn_layers = sum(
            1 for t in layer_types
            if any(k in str(t).lower() for k in ("full", "swa", "attn", "sliding"))
        )
        if attn_layers > 0:
            num_layers = attn_layers
    # 2 tensors (K and V) * num_layers * num_kv_heads * head_dim * element size
    return 2 * num_layers * num_kv_heads * head_dim * int(dtype_bytes)


def infer_native_context(config) -> int | None:
    text_cfg = getattr(config, "text_config", None) or config
    value = getattr(text_cfg, "max_position_embeddings", None)
    return int(value) if value else None


@dataclass(frozen=True)
class LayerNeuronSlice:
    """Contiguous slice of permuted neurons/heads/embedding rows inside a single layer."""

    layer_idx: int
    kind: str                    # "ffn" | "attn_head" | "ple"
    tier: NeuronTier
    offset: int
    count: int
    precision: PrecisionTier
    byte_size: int

    def to_dict(self) -> dict:
        return {
            "layer_idx": self.layer_idx,
            "kind": self.kind,
            "tier": self.tier.value,
            "offset": self.offset,
            "count": self.count,
            "precision": self.precision.value,
            "byte_size": self.byte_size,
        }

    @classmethod
    def from_dict(cls, data: dict) -> LayerNeuronSlice:
        return cls(
            layer_idx=int(data["layer_idx"]),
            kind=str(data["kind"]),
            tier=NeuronTier(data["tier"]),
            offset=int(data["offset"]),
            count=int(data["count"]),
            precision=PrecisionTier(data["precision"]),
            byte_size=int(data["byte_size"]),
        )


@dataclass(frozen=True)
class NeuronAttributionMap:
    """Exact neuron activation plan for a (role, task_signature) pair.

    Each distinct ``key`` maps to one fixed tensor layout and therefore one reusable CUDA graph.
    """

    role: str
    task_signature: str
    slices: tuple[LayerNeuronSlice, ...]
    base_weight_bytes: int = 0   # embeddings, norms, lm_head, un-sliced weights

    @property
    def key(self) -> tuple[str, str]:
        return (_role_key(self.role), self.task_signature)

    @property
    def active_slice_bytes(self) -> int:
        return sum(
            s.byte_size
            for s in self.slices
            if s.tier != NeuronTier.DORMANT and s.precision != PrecisionTier.UNLOADED
        )

    @property
    def total_vram_bytes(self) -> int:
        return self.base_weight_bytes + self.active_slice_bytes

    @property
    def total_offload_bytes(self) -> int:
        return sum(
            s.byte_size
            for s in self.slices
            if s.tier == NeuronTier.DORMANT and s.precision != PrecisionTier.UNLOADED
        )

    def active_slices_for(self, layer_idx: int, kind: str = "ffn") -> tuple[LayerNeuronSlice, ...]:
        return tuple(
            s
            for s in self.slices
            if s.layer_idx == layer_idx
            and s.kind == kind
            and s.tier != NeuronTier.DORMANT
            and s.precision != PrecisionTier.UNLOADED
        )

    def save_json(self, path: str | Path) -> Path:
        target = Path(path)
        payload = {
            "schema": "neuron_attribution_v1",
            "role": _role_key(self.role),
            "task_signature": self.task_signature,
            "base_weight_bytes": self.base_weight_bytes,
            "slices": [s.to_dict() for s in self.slices],
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load_json(cls, path: str | Path) -> NeuronAttributionMap:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("schema") != "neuron_attribution_v1":
            raise ValueError(f"Unsupported attribution schema: {data.get('schema')}")
        return cls(
            role=_role_key(data["role"]),
            task_signature=str(data["task_signature"]),
            base_weight_bytes=int(data.get("base_weight_bytes", 0)),
            slices=tuple(LayerNeuronSlice.from_dict(item) for item in data["slices"]),
        )


@dataclass(frozen=True)
class MemorySnapshot:
    vram_total: int
    vram_free: int
    ram_total: int
    ram_free: int
    cuda_available: bool


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _probe_ram() -> tuple[int, int]:
    """Read physical RAM total/free on Windows or Linux without external dependencies."""
    if sys.platform == "win32":
        try:
            status = _MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys), int(status.ullAvailPhys)
        except Exception:
            return 0, 0
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        total = avail = 0
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) * 1024
                elif line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
            return total, avail
        except Exception:
            return 0, 0
    return 0, 0


def probe_ram() -> tuple[int, int]:
    """Public lock-free host physical RAM probe (total, free bytes) with zero CUDA calls."""
    return _probe_ram()


def probe_memory() -> MemorySnapshot:
    """Read live CUDA VRAM and host physical RAM without external dependencies."""
    vram_total = vram_free = 0
    cuda_available = False
    try:
        import torch

        if torch.cuda.is_available():
            cuda_available = True
            vram_free, vram_total = torch.cuda.mem_get_info()
    except Exception:
        pass
    ram_total, ram_free = _probe_ram()
    return MemorySnapshot(
        vram_total=int(vram_total),
        vram_free=int(vram_free),
        ram_total=ram_total,
        ram_free=ram_free,
        cuda_available=cuda_available,
    )


def align_kv_capacity(needed_tokens: int, granule: int = ResidentDecode.GRANULE) -> int:
    """Round required tokens up to Khemkapital Agent's KV allocation granule."""
    needed = max(1, int(needed_tokens))
    return -(-needed // granule) * granule


def compute_role_context_budget(
    spec: RoleSpec,
    snap: MemorySnapshot,
    *,
    budget: MemoryBudget | None = None,
    compact_ratio: float | None = None,
    activation_margin_bytes: int | None = None,
    is_resident: bool = False,
    already_kv_bytes: int = 0,
    activation_model: ActivationModel | None = None,
    frag_tracker: FragmentationTracker | None = None,
    gen_reserve_tokens: int = 0,
    tok_per_sec: float = 20.0,
    capture_sec: float = 0.35,
) -> dict:
    """Compute hardware-adaptive max context, EOQ granule, chunk size, and compaction trigger (Laws L1 & L3).

    Uses zero hardcoded machine sizes: reads live free VRAM (or RAM when CUDA is unavailable),
    subtracts model weights (if not already resident) and adaptive fragmentation margin, divides by
    the role's exact KV bytes/token, clamps to ``native_context``, and derives ``optimal_granule``,
    ``safe_prefill_chunk``, and ``compact_ratio`` mathematically.
    """
    b = budget or MemoryBudget()
    weight = max(0, int(spec.weight_bytes_est))
    kv_bpt = max(0, int(spec.kv_bytes_per_token_est))
    native_ctx = int(spec.native_context) if spec.native_context is not None else None

    if snap.cuda_available and snap.vram_total > 0:
        backend = "cuda"
        total_bytes = max(1, int(b.usable_vram_total(snap)))
        free_bytes = b.usable_vram_free(snap)
        prop_floor = int(max(64 * MIB, min(768 * MIB, total_bytes * 0.14)))
        if activation_margin_bytes is not None:
            margin = max(0, int(activation_margin_bytes))
        elif frag_tracker is not None:
            margin = frag_tracker.adaptive_margin(base_floor_bytes=prop_floor)
        else:
            # Hardware-proportional default margin (scales down smoothly on 4 GB, up on 80 GB).
            margin = prop_floor
        headroom = free_bytes + max(0, int(already_kv_bytes)) - (0 if is_resident else weight) - margin
    else:
        backend = "cpu"
        total_bytes = max(1, int(b.usable_ram_free(snap) + max(0, snap.ram_total - snap.ram_free)))
        free_bytes = b.usable_ram_free(snap)
        prop_floor = int(max(64 * MIB, min(1024 * MIB, total_bytes * 0.05)))
        if activation_margin_bytes is not None:
            margin = max(0, int(activation_margin_bytes))
        elif frag_tracker is not None:
            margin = frag_tracker.adaptive_margin(base_floor_bytes=prop_floor)
        else:
            margin = prop_floor
        headroom = free_bytes + max(0, int(already_kv_bytes)) - (0 if is_resident else weight) - margin

    headroom = max(0, int(headroom))
    if backend == "cuda" and kv_bpt > 0:
        opt_granule = compute_optimal_granule(
            kv_bytes_per_token=kv_bpt,
            free_bytes=headroom,
            total_bytes=total_bytes,
            tok_per_sec=tok_per_sec,
            capture_sec=capture_sec,
        )
    else:
        opt_granule = int(ResidentDecode.GRANULE)
    granule_pad = (opt_granule * kv_bpt) if (backend == "cuda" and kv_bpt > 0) else 0
    if kv_bpt > 0:
        eff_headroom = max(0, headroom - granule_pad)
        kv_max = eff_headroom // kv_bpt
        max_tokens = min(native_ctx, kv_max) if native_ctx is not None else kv_max
    else:
        max_tokens = native_ctx if native_ctx is not None else 0

    # Dynamic eager prefill chunk from quadratic activation model A(c) = alpha + beta*c + gamma*c^2 (Law L1).
    scratch_budget = max(8 * MIB, headroom // 4) if backend == "cuda" else max(64 * MIB, headroom // 2)
    act_mod = activation_model or ActivationModel()
    safe_chunk = act_mod.solve_max_chunk(scratch_budget, align=64, min_chunk=64)
    if max_tokens > 0:
        safe_chunk = min(safe_chunk, max(64, max_tokens))

    if compact_ratio is None:
        # Reserve space for the upcoming output burst + compaction summary (Law L3),
        # never letting compact_trigger sit only 128 tokens below the physical VRAM ceiling.
        eff_gen_res = int(gen_reserve_tokens) if int(gen_reserve_tokens) > 0 else max(512, int(max_tokens * 0.22))
        ratio = compute_compact_ratio(
            max_tokens=max_tokens,
            granule=opt_granule,
            gen_reserve_tokens=eff_gen_res,
        )
    else:
        ratio = max(0.05, min(0.98, float(compact_ratio)))

    trigger_tokens = max(0, int(max_tokens * ratio))
    return {
        "role": spec.role,
        "backend": backend,
        "headroom_bytes": headroom,
        "margin_bytes": margin,
        "kv_bytes_per_token": kv_bpt,
        "native_context": native_ctx,
        "max_tokens": int(max_tokens),
        "optimal_granule": int(opt_granule),
        "safe_prefill_chunk": int(safe_chunk),
        "predicted_chunk_activation_bytes": int(act_mod.predict(safe_chunk)),
        "compact_ratio": ratio,
        "compact_trigger_tokens": int(trigger_tokens),
    }


@dataclass
class MemoryBudget:
    """Enforces usable VRAM/RAM ceilings so the OS does not spill into shared/swap memory."""

    vram_reserve_bytes: int = 0
    ram_reserve_bytes: int = 0
    vram_ceiling_bytes: int | None = None
    ram_ceiling_bytes: int | None = None
    snapshot_fn: Callable[[], MemorySnapshot] = probe_memory

    def snapshot(self) -> MemorySnapshot:
        return self.snapshot_fn()

    def usable_vram_total(self, snap: MemorySnapshot | None = None) -> int:
        snap = snap or self.snapshot()
        total = snap.vram_total if self.vram_ceiling_bytes is None else min(snap.vram_total, self.vram_ceiling_bytes)
        return max(0, total - self.vram_reserve_bytes)

    def usable_vram_free(self, snap: MemorySnapshot | None = None) -> int:
        snap = snap or self.snapshot()
        free = snap.vram_free
        if self.vram_ceiling_bytes is not None:
            used = max(0, snap.vram_total - snap.vram_free)
            free = min(free, max(0, self.vram_ceiling_bytes - used))
        return max(0, free - self.vram_reserve_bytes)

    def usable_ram_free(self, snap: MemorySnapshot | None = None) -> int:
        snap = snap or self.snapshot()
        free = snap.ram_free
        if self.ram_ceiling_bytes is not None:
            used = max(0, snap.ram_total - snap.ram_free)
            free = min(free, max(0, self.ram_ceiling_bytes - used))
        return max(0, free - self.ram_reserve_bytes)


@dataclass(frozen=True)
class AllocationPlan:
    role: str
    task_signature: str
    kv_capacity_tokens: int
    weight_bytes: int
    kv_bytes: int
    delta_vram_bytes: int
    evict_roles: tuple[str, ...]
    vram_free_before: int
    vram_free_after: int
    requires_load: bool
    requires_swap: bool


@dataclass
class _RoleSlot:
    spec: RoleSpec
    resident: bool = False
    weight_bytes: int = 0
    kv_bytes: int = 0
    kv_capacity_tokens: int = 0
    attribution: NeuronAttributionMap | None = None
    in_use: int = 0
    decode_lock: object = field(default_factory=threading.RLock, repr=False, compare=False)
    last_used: float = field(default_factory=time.monotonic)
    on_load: Callable[[str, AllocationPlan, NeuronAttributionMap | None], tuple[int, int]] | None = None
    on_evict: Callable[[str], None] | None = None

    @property
    def signature(self) -> str:
        return self.attribution.task_signature if self.attribution is not None else "full"

    @property
    def total_vram(self) -> int:
        return self.weight_bytes + self.kv_bytes if self.resident else 0


class ResidencyManager:
    """Generic role- and neuron-slice-aware VRAM/RAM residency manager.

    Active weights/slices stay at fixed CUDA addresses inside ``with manager.hold(...)`` and CUDA graphs are
    dropped strictly on eviction or signature swap. When swapping task slices, the loader must release old
    task slices before allocating new ones so peak VRAM stays within ``delta_vram_bytes``.
    """

    def __init__(
        self,
        role_table: dict[str, RoleSpec] | None = None,
        budget: MemoryBudget | None = None,
        release_cache_fn: Callable[[], None] | None = None,
    ):
        self.role_table: dict[str, RoleSpec] = {}
        self.budget = budget or MemoryBudget()
        self._release_cache = release_cache_fn or _default_release_cache
        self._lock = threading.RLock()
        self._slots: dict[str, _RoleSlot] = {}
        self.shared_weights = None
        self.membrane = None
        self.activation_models: dict[str, ActivationModel] = {}
        self.frag_tracker = FragmentationTracker()
        if role_table:
            for spec in role_table.values():
                self.add_role(spec)

    def add_role(
        self,
        spec: RoleSpec,
        *,
        on_load: Callable[[str, AllocationPlan, NeuronAttributionMap | None], tuple[int, int]] | None = None,
        on_evict: Callable[[str], None] | None = None,
    ) -> None:
        key = _role_key(spec.role)
        with self._lock:
            self.role_table[key] = spec
            self._slots[key] = _RoleSlot(spec=spec, on_load=on_load, on_evict=on_evict)

    def mark_resident(
        self,
        role: Role | str,
        *,
        weight_bytes: int,
        kv_bytes: int = 0,
        kv_capacity_tokens: int = 0,
        attribution: NeuronAttributionMap | None = None,
    ) -> None:
        """Record a model that is already resident on CUDA so ``plan()`` does not double-count its weights."""
        key = _role_key(role)
        with self._lock:
            slot = self._slots[key]
            slot.resident = True
            slot.weight_bytes = int(weight_bytes)
            slot.kv_bytes = int(kv_bytes)
            slot.kv_capacity_tokens = int(kv_capacity_tokens)
            slot.attribution = attribution
            slot.last_used = time.monotonic()

    def update_slot_kv(
        self,
        role: Role | str,
        *,
        kv_capacity_tokens: int,
        kv_bytes: int,
    ) -> None:
        """Sync actual allocated KV cache size back into the slot so multi-step calls see delta=0."""
        key = _role_key(role)
        with self._lock:
            slot = self._slots[key]
            if slot.resident:
                slot.kv_capacity_tokens = int(kv_capacity_tokens)
                slot.kv_bytes = int(kv_bytes)

    def register(
        self,
        role: Role | str,
        *,
        on_load: Callable[[str, AllocationPlan, NeuronAttributionMap | None], tuple[int, int]],
        on_evict: Callable[[str], None],
    ) -> None:
        key = _role_key(role)
        with self._lock:
            slot = self._slots[key]
            slot.on_load = on_load
            slot.on_evict = on_evict

    def update_role_metrics(
        self,
        role: Role | str,
        *,
        weight_bytes_est: int | None = None,
        kv_bytes_per_token_est: int | None = None,
        attention: AttentionKind | None = None,
        native_context: int | None = None,
        model_path: str | None = None,
    ) -> None:
        """Replace estimates with real measurements read from a loaded model config or surgery manifest."""
        key = _role_key(role)
        with self._lock:
            spec = self.role_table[key]
            from dataclasses import replace as _dc_replace

            updated = _dc_replace(
                spec,
                attention=(spec.attention if attention is None else attention),
                weight_bytes_est=(spec.weight_bytes_est if weight_bytes_est is None else int(weight_bytes_est)),
                kv_bytes_per_token_est=(
                    spec.kv_bytes_per_token_est
                    if kv_bytes_per_token_est is None
                    else int(kv_bytes_per_token_est)
                ),
                native_context=(spec.native_context if native_context is None else int(native_context)),
                model_path=(spec.model_path if model_path is None else model_path),
            )
            self.role_table[key] = updated
            self._slots[key].spec = updated

    def role_context_budget(
        self,
        role: Role | str,
        *,
        compact_ratio: float | None = None,
        activation_margin_bytes: int | None = None,
        gen_reserve_tokens: int = 0,
    ) -> dict:
        """Compute live auto-compaction budget for ``role`` on the current machine (Laws L1 & L3)."""
        key = _role_key(role)
        with self._lock:
            spec = self.role_table[key]
            slot = self._slots[key]
            is_res = bool(slot.resident)
            cur_kv_b = int(slot.kv_bytes) if is_res else 0
            act_mod = self.activation_models.get(key)
            snap = self.budget.snapshot()
        result = compute_role_context_budget(
            spec,
            snap,
            budget=self.budget,
            compact_ratio=compact_ratio,
            activation_margin_bytes=activation_margin_bytes,
            is_resident=is_res,
            already_kv_bytes=cur_kv_b,
            activation_model=act_mod,
            frag_tracker=self.frag_tracker,
            gen_reserve_tokens=gen_reserve_tokens,
        )

        if self.membrane is not None and hasattr(self.membrane, "allocation_hint"):
            hint = self.membrane.allocation_hint(key)
            previous = hint.get("growth_p90", 0)
            result["previous_growth_p90"] = previous if isinstance(previous, (int, float)) else 0
            granule = result["optimal_granule"]
            result["base_granule"] = granule
            # Only enlarge the initial allocation when repeated growth was observed
            # and the live request has enough space for the extra page.
            if (not is_res and result["previous_growth_p90"] > 0
                    and result["headroom_bytes"] >= 2 * granule * result["kv_bytes_per_token"]):
                result["optimal_granule"] = 2 * granule
        return result

    def plan(
        self,
        role: Role | str,
        needed_tokens: int | None = None,
        attribution: NeuronAttributionMap | None = None,
        *,
        kv_align: bool = True,
        kv_granule: int | None = None,
    ) -> AllocationPlan:
        """Compute exact VRAM admission and eviction plan without mutating device state."""
        key = _role_key(role)
        with self._lock:
            if attribution is not None and _role_key(attribution.role) != key:
                raise ValueError(f"Attribution map role {attribution.role} does not match {key}")
            slot = self._slots[key]
            spec = slot.spec
            min_tokens = spec.default_min_kv_tokens if needed_tokens is None else max(1, int(needed_tokens))
            target_kv_tokens = min_tokens
            if kv_align:
                if kv_granule:
                    target_kv_tokens = align_kv_capacity(min_tokens, kv_granule)
                else:
                    target_kv_tokens = align_kv_capacity(max(min_tokens, spec.default_min_kv_tokens))

            target_sig = attribution.task_signature if attribution is not None else "full"
            target_weight = attribution.total_vram_bytes if attribution is not None else spec.weight_bytes_est
            if self.shared_weights is not None and not slot.resident and attribution is None:
                target_weight = max(0, target_weight - self.shared_weights.credit(key))
            target_kv = target_kv_tokens * spec.kv_bytes_per_token_est

            same_layout = slot.signature == target_sig and slot.attribution == attribution
            if slot.resident and same_layout:
                effective_kv_tokens = max(slot.kv_capacity_tokens, target_kv_tokens)
                effective_kv = max(slot.kv_bytes, effective_kv_tokens * spec.kv_bytes_per_token_est)
                requires_load = False
                requires_swap = False
                delta = max(0, effective_kv - slot.kv_bytes)
            else:
                effective_kv_tokens = target_kv_tokens
                effective_kv = target_kv
                requires_load = not slot.resident
                requires_swap = slot.resident and not same_layout
                delta = max(0, (target_weight + effective_kv) - slot.total_vram)

            snap = self.budget.snapshot()
            free_vram = self.budget.usable_vram_free(snap)
            evict_roles: list[str] = []
            reclaimed = 0

            if free_vram < delta:
                candidates = [
                    other
                    for other_key, other in self._slots.items()
                    if other_key != key and other.resident and other.in_use == 0
                ]
                candidates.sort(
                    key=lambda s: (
                        s.spec.policy == ResidencyPolicy.ALWAYS_RESIDENT,
                        s.spec.priority,
                        s.last_used,
                    )
                )
                for victim in candidates:
                    evict_roles.append(victim.spec.role)
                    reclaimed += victim.total_vram
                    if self.shared_weights is not None:
                        reclaimed -= self.shared_weights.credit(victim.spec.role)
                    if free_vram + reclaimed >= delta:
                        break

            free_after = free_vram + reclaimed - delta
            if free_after < 0:
                raise MemoryBudgetError(
                    f"Cannot fit {key} (sig={target_sig}, kv={effective_kv_tokens}): "
                    f"need delta {delta // MIB} MiB, usable free {free_vram // MIB} MiB, "
                    f"reclaimable {reclaimed // MIB} MiB"
                )

            return AllocationPlan(
                role=key,
                task_signature=target_sig,
                kv_capacity_tokens=effective_kv_tokens,
                weight_bytes=target_weight,
                kv_bytes=effective_kv,
                delta_vram_bytes=delta,
                evict_roles=tuple(evict_roles),
                vram_free_before=free_vram,
                vram_free_after=free_after,
                requires_load=requires_load,
                requires_swap=requires_swap,
            )

    def _evict_locked(self, key: str) -> None:
        slot = self._slots[key]
        if not slot.resident:
            return
        if slot.in_use > 0:
            raise RuntimeError(f"Refusing to evict active role {key}")
        if slot.on_evict is not None:
            slot.on_evict(key)
        slot.resident = False
        slot.weight_bytes = 0
        slot.kv_bytes = 0
        slot.kv_capacity_tokens = 0
        slot.attribution = None

    def evict(self, role: Role | str) -> None:
        key = _role_key(role)
        with self._lock:
            self._evict_locked(key)
            self._release_cache()

    @contextmanager
    def hold(
        self,
        role: Role | str,
        needed_tokens: int | None = None,
        attribution: NeuronAttributionMap | None = None,
        cancel_event=None,
        *,
        kv_align: bool = True,
        kv_granule: int | None = None,
    ):
        """Pin a role and its active neuron map on CUDA for the duration of a request."""
        key = _role_key(role)
        bank = self.shared_weights
        with (bank.lock if bank is not None else nullcontext()), self._slots[key].decode_lock:
            # A callback can temporarily run another peer inside the outer request.
            previous = bank.current if bank is not None else None
            restore = previous and previous != key and self._slots[previous].in_use
            try:
                with self._hold_slot(key, needed_tokens, attribution, cancel_event, kv_align, kv_granule) as alloc:
                    if bank is not None:
                        bank.activate(key)
                    yield alloc
            finally:
                if restore:
                    bank.activate(previous)

    @contextmanager
    def _hold_slot(self, key, needed_tokens, attribution, cancel_event, kv_align, kv_granule):
        with self._lock:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Request cancelled before residency hold")
            def plan_request():
                return self.plan(key, needed_tokens=needed_tokens, attribution=attribution,
                                 kv_align=kv_align, kv_granule=kv_granule)

            try:
                alloc = plan_request()
            except MemoryBudgetError:
                alloc = None
            if alloc is None or alloc.evict_roles:
                # Release unused allocator blocks before sacrificing a peer's live graph.
                self._release_cache()
                alloc = plan_request()
            if alloc.evict_roles:
                for victim in alloc.evict_roles:
                    self._evict_locked(victim)
                self._release_cache()

            slot = self._slots[key]
            if alloc.requires_load or alloc.requires_swap:
                if slot.on_load is None:
                    raise RuntimeError(f"No loader registered for role {key}")
                try:
                    actual_weights, actual_kv = slot.on_load(key, alloc, attribution)
                except BaseException:
                    if alloc.requires_load and self.shared_weights is not None:
                        self.shared_weights.release(key)
                    raise
                slot.resident = True
                slot.weight_bytes = int(actual_weights)
                slot.kv_bytes = int(actual_kv)
                slot.kv_capacity_tokens = alloc.kv_capacity_tokens
                slot.attribution = attribution
            else:
                slot.kv_capacity_tokens = max(slot.kv_capacity_tokens, alloc.kv_capacity_tokens)
                slot.kv_bytes = max(slot.kv_bytes, alloc.kv_bytes)

            slot.in_use += 1
            slot.last_used = time.monotonic()

        try:
            yield alloc
        finally:
            with self._lock:
                slot.in_use = max(0, slot.in_use - 1)
                slot.last_used = time.monotonic()

    def _build_state_dict(self, snap: MemorySnapshot) -> dict:
        return {
            "memory": {
                "cuda_available": snap.cuda_available,
                "vram_total_mib": round(snap.vram_total / MIB, 1),
                "vram_usable_total_mib": round(self.budget.usable_vram_total(snap) / MIB, 1),
                "vram_free_mib": round(snap.vram_free / MIB, 1),
                "vram_usable_free_mib": round(self.budget.usable_vram_free(snap) / MIB, 1),
                "ram_total_mib": round(snap.ram_total / MIB, 1),
                "ram_free_mib": round(snap.ram_free / MIB, 1),
                "ram_usable_free_mib": round(self.budget.usable_ram_free(snap) / MIB, 1),
            },
            "shared_nf4_mib": round(self.shared_weights.size / MIB, 1) if self.shared_weights and self.shared_weights.storage is not None else 0,
            "active_weight_role": self.shared_weights.current if self.shared_weights else None,
            "roles": {
                key: {
                    "model_id": slot.spec.model_id,
                    "policy": slot.spec.policy.value,
                    "attention": slot.spec.attention.value,
                    "priority": slot.spec.priority,
                    "resident": slot.resident,
                    "signature": slot.signature,
                    "weight_mib": round(slot.weight_bytes / MIB, 1),
                    "kv_mib": round(slot.kv_bytes / MIB, 1),
                    "kv_capacity_tokens": slot.kv_capacity_tokens,
                    "in_use": slot.in_use,
                }
                for key, slot in self._slots.items()
            },
        }

    def snapshot_state(self) -> dict:
        """Compact JSON-serializable view of current role residency and memory budget."""
        snap = self.budget.snapshot()
        with self._lock:
            return self._build_state_dict(snap)

    def try_snapshot_state(self) -> dict | None:
        """Non-blocking snapshot for UI threads; returns ``None`` if a model load/swap holds the lock."""
        if not self._lock.acquire(blocking=False):
            return None
        try:
            snap = self.budget.snapshot()
            return self._build_state_dict(snap)
        finally:
            self._lock.release()


def _default_release_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass
