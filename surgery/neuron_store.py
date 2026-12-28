"""Magasin binaire ``mmap`` de tranches neuronales FFN (``neuron_store_v1``).

Chemin:
    cli.py surgery --export-store -> export_neuron_store() -> weights.nstore + store_index.json
    RoleEngine(slice_applier=NeuronStoreApplier(store)) -> for_role(role, handles) -> apply() / restore()

Contrats:
    - Vérifie le schéma ``neuron_store_v1`` et la taille exacte de ``weights.nstore`` à l'ouverture.
    - ``for_role(role, handles)`` retourne ``None`` si le rôle ou la géométrie des couches ne correspond pas (isolation stricte).
    - ``restore()`` rétablit exactement les poids complets d'origine et la référence ``full_ctrl``.
    - Alignement mémoire des blocs sur 64 octets; supports ``fp16`` / ``bf16`` / ``fp32`` et ``int8`` symétrique avec échelles float32.
"""

from __future__ import annotations

import json
import mmap
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from core.engine import MlpHandle, find_mlp_modules
from core.runtime import LayerNeuronSlice, NeuronAttributionMap, NeuronTier, PrecisionTier

STORE_SCHEMA = "neuron_store_v1"
_ALIGN = 64


def _align_offset(value: int, align: int = _ALIGN) -> int:
    return -(-value // align) * align


def _pad_to(fh: BinaryIO, offset: int) -> None:
    pos = fh.tell()
    if offset > pos:
        fh.write(b"\x00" * (offset - pos))


def _prec_to_torch_dtype(precision: PrecisionTier):
    import torch

    return {
        PrecisionTier.FP16: torch.float16,
        PrecisionTier.BF16: torch.bfloat16,
    }.get(precision, torch.float32)


def _quantize_int8_axis(tensor, axis: int):
    """Symmetric per-slice-axis int8 quantization. Returns ``(q_int8, scales_fp32)``."""
    import torch

    t = tensor.detach().float()
    max_val = t.abs().amax(dim=axis, keepdim=True).clamp(min=1e-8)
    scale = (max_val / 127.0).squeeze(axis).contiguous().to(torch.float32)
    q = torch.round(t / (max_val / 127.0)).clamp(-127, 127).to(torch.int8).contiguous()
    return q, scale


def _write_nf4_tensor(fh: BinaryIO, tensor, *, compute_dtype=None) -> dict:
    """Quantize a 2D weight tensor to packed bitsandbytes NF4 and write all state tensors into the shard."""
    import torch
    import bitsandbytes.functional as bnb_f

    orig_shape = list(tensor.shape)
    dt = compute_dtype if compute_dtype is not None else (tensor.dtype if tensor.dtype in (torch.float16, torch.bfloat16) else torch.float16)
    src = tensor.detach().contiguous().to(dt)
    if src.device.type != "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("NF4 export requires CUDA bitsandbytes quantize_4bit")
        src = src.cuda()
    q_data, q_state = bnb_f.quantize_4bit(src, quant_type="nf4", compress_statistics=True)
    d_off, d_nb, d_sh, d_dt = _write_raw_tensor(fh, q_data)
    a_off, a_nb, a_sh, a_dt = _write_raw_tensor(fh, q_state.absmax)
    c_off, c_nb, c_sh, c_dt = _write_raw_tensor(fh, q_state.code)
    meta: dict = {
        "data": TensorBlobRef(d_off, d_nb, tuple(d_sh), d_dt).to_dict(),
        "scale": None,
        "absmax": TensorBlobRef(a_off, a_nb, tuple(a_sh), a_dt).to_dict(),
        "code": TensorBlobRef(c_off, c_nb, tuple(c_sh), c_dt).to_dict(),
        "nf4_meta": {
            "shape": orig_shape,
            "dtype": str(dt).replace("torch.", ""),
            "blocksize": int(q_state.blocksize),
            "quant_type": str(q_state.quant_type),
            "nested": bool(getattr(q_state, "nested", False)),
            "nested_blocksize": 0,
            "nested_offset": 0.0,
        },
    }
    if meta["nf4_meta"]["nested"] and q_state.state2 is not None:
        na_off, na_nb, na_sh, na_dt = _write_raw_tensor(fh, q_state.state2.absmax)
        nc_off, nc_nb, nc_sh, nc_dt = _write_raw_tensor(fh, q_state.state2.code)
        meta["nested_absmax"] = TensorBlobRef(na_off, na_nb, tuple(na_sh), na_dt).to_dict()
        meta["nested_code"] = TensorBlobRef(nc_off, nc_nb, tuple(nc_sh), nc_dt).to_dict()
        meta["nf4_meta"]["nested_blocksize"] = int(q_state.state2.blocksize)
        meta["nf4_meta"]["nested_offset"] = float(q_state.offset)
    del src, q_data, q_state
    return meta


def _write_raw_tensor(fh: BinaryIO, tensor) -> tuple[int, int, list[int], str]:
    """Write any contiguous PyTorch CPU tensor bytes cleanly (including bfloat16)."""
    import torch

    offset = _align_offset(fh.tell())
    _pad_to(fh, offset)
    cpu = tensor.detach().cpu().contiguous()
    dtype_str = str(cpu.dtype).replace("torch.", "")
    raw = cpu.view(torch.uint8).reshape(-1).numpy().tobytes()
    fh.write(raw)
    return offset, len(raw), list(cpu.shape), dtype_str


@dataclass(frozen=True)
class TensorBlobRef:
    offset: int
    nbytes: int
    shape: tuple[int, ...]
    dtype: str

    def to_dict(self) -> dict:
        return {
            "offset": self.offset,
            "nbytes": self.nbytes,
            "shape": list(self.shape),
            "dtype": self.dtype,
        }

    @classmethod
    def from_dict(cls, data: dict) -> TensorBlobRef:
        return cls(
            offset=int(data["offset"]),
            nbytes=int(data["nbytes"]),
            shape=tuple(int(d) for d in data["shape"]),
            dtype=str(data["dtype"]),
        )


@dataclass(frozen=True)
class StoredSliceEntry:
    layer_idx: int
    kind: str
    offset: int
    count: int
    precision: str
    # projection name -> {"data": TensorBlobRef, "scale": TensorBlobRef | None}
    blobs: dict[str, dict]

    @property
    def key(self) -> tuple[int, int, int]:
        return (self.layer_idx, self.offset, self.count)

    def to_dict(self) -> dict:
        return {
            "layer_idx": self.layer_idx,
            "kind": self.kind,
            "offset": self.offset,
            "count": self.count,
            "precision": self.precision,
            "blobs": self.blobs,
        }

    @classmethod
    def from_dict(cls, data: dict) -> StoredSliceEntry:
        return cls(
            layer_idx=int(data["layer_idx"]),
            kind=str(data["kind"]),
            offset=int(data["offset"]),
            count=int(data["count"]),
            precision=str(data["precision"]),
            blobs=dict(data["blobs"]),
        )


def export_neuron_store(
    out_dir: str | Path,
    model,
    maps: dict[str, NeuronAttributionMap],
    *,
    store_name: str = "weights.nstore",
    index_name: str = "store_index.json",
) -> Path:
    """Export all unique FFN neuron slices referenced by ``maps`` from a permuted model into an mmap binary store."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    store_path = root / store_name
    index_path = root / index_name

    handles = {h.layer_idx: h for h in find_mlp_modules(model)}
    unique_ranges: dict[tuple[int, int, int], LayerNeuronSlice] = {}
    for attr in maps.values():
        for s in attr.slices:
            if s.kind != "ffn" or s.precision == PrecisionTier.UNLOADED or s.count <= 0:
                continue
            rkey = (s.layer_idx, s.offset, s.count)
            # Keep the highest precision if two maps disagree on the same neuron range.
            prev = unique_ranges.get(rkey)
            if prev is None or (prev.tier == NeuronTier.DORMANT and s.tier != NeuronTier.DORMANT):
                unique_ranges[rkey] = s

    entries: list[StoredSliceEntry] = []
    with store_path.open("wb") as fh:
        for rkey in sorted(unique_ranges.keys()):
            s = unique_ranges[rkey]
            h = handles.get(s.layer_idx)
            if h is None:
                continue
            blobs: dict[str, dict] = {}
            start, end = s.offset, s.offset + s.count

            def _dump_proj(name: str, weight, slice_dim: int, quant_axis: int) -> None:
                sub = weight.narrow(slice_dim, start, end - start)
                if s.precision == PrecisionTier.NF4:
                    blobs[name] = _write_nf4_tensor(fh, sub)
                elif s.precision == PrecisionTier.INT8:
                    q, scale = _quantize_int8_axis(sub, axis=quant_axis)
                    d_off, d_nb, d_sh, d_dt = _write_raw_tensor(fh, q)
                    sc_off, sc_nb, sc_sh, sc_dt = _write_raw_tensor(fh, scale)
                    blobs[name] = {
                        "data": TensorBlobRef(d_off, d_nb, tuple(d_sh), d_dt).to_dict(),
                        "scale": TensorBlobRef(sc_off, sc_nb, tuple(sc_sh), sc_dt).to_dict(),
                    }
                else:
                    target_dtype = _prec_to_torch_dtype(s.precision)
                    if sub.dtype != target_dtype:
                        sub = sub.to(target_dtype)
                    d_off, d_nb, d_sh, d_dt = _write_raw_tensor(fh, sub)
                    blobs[name] = {
                        "data": TensorBlobRef(d_off, d_nb, tuple(d_sh), d_dt).to_dict(),
                        "scale": None,
                    }

            if h.kind == "gated_split":
                gate = getattr(h.module, h.gate_attr)
                up = getattr(h.module, h.up_attr)
                down = getattr(h.module, h.down_attr)
                _dump_proj("gate", gate.weight, slice_dim=0, quant_axis=1)
                _dump_proj("up", up.weight, slice_dim=0, quant_axis=1)
                _dump_proj("down", down.weight, slice_dim=1, quant_axis=0)
            elif h.kind == "mlp_2layer":
                fc1 = getattr(h.module, h.up_attr)
                fc2 = getattr(h.module, h.down_attr)
                _dump_proj("up", fc1.weight, slice_dim=0, quant_axis=1)
                _dump_proj("down", fc2.weight, slice_dim=1, quant_axis=0)
            else:
                continue

            entries.append(
                StoredSliceEntry(
                    layer_idx=s.layer_idx,
                    kind=h.kind,
                    offset=s.offset,
                    count=s.count,
                    precision=s.precision.value,
                    blobs=blobs,
                )
            )

    payload = {
        "schema": STORE_SCHEMA,
        "roles": sorted({m.role for m in maps.values()}),
        "store_file": store_name,
        "total_bytes": store_path.stat().st_size,
        "layers": {
            str(idx): {"kind": h.kind, "intermediate_size": h.intermediate_size}
            for idx, h in handles.items()
        },
        "entries": [e.to_dict() for e in entries],
    }
    index_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return index_path


class NeuronStore:
    """Read-only mmap accessor over a ``neuron_store_v1`` binary shard."""

    def __init__(self, index_path: str | Path):
        self.index_path = Path(index_path)
        meta = json.loads(self.index_path.read_text(encoding="utf-8"))
        if meta.get("schema") != STORE_SCHEMA:
            raise ValueError(f"Unsupported neuron store schema: {meta.get('schema')}")
        self.roles = frozenset(meta.get("roles", ()))
        self.layers = meta.get("layers", {})
        self.store_path = self.index_path.parent / meta["store_file"]
        self.total_bytes = int(meta.get("total_bytes", 0))
        if self.total_bytes != self.store_path.stat().st_size:
            raise ValueError("Neuron store length differs from index")
        self.entries: dict[tuple[int, int, int], StoredSliceEntry] = {}
        for item in meta.get("entries", []):
            entry = StoredSliceEntry.from_dict(item)
            self.entries[entry.key] = entry
        self._fh = self.store_path.open("rb")
        self._mmap = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)

    def close(self) -> None:
        if getattr(self, "_mmap", None) is not None:
            self._mmap.close()
            self._mmap = None
        if getattr(self, "_fh", None) is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> NeuronStore:
        return self

    def __exit__(self, *_) -> bool:
        self.close()
        return False

    def _read_tensor(self, ref_dict: dict, *, device: str | object, compute_dtype):
        import torch

        ref = TensorBlobRef.from_dict(ref_dict)
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
            "int8": torch.int8,
            "uint8": torch.uint8,
        }
        dt = dtype_map[ref.dtype]
        import warnings
        mv = memoryview(self._mmap)[ref.offset : ref.offset + ref.nbytes]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            t = torch.frombuffer(mv, dtype=dt).reshape(ref.shape)
        if str(device) == "cpu":
            t = t.clone()
        else:
            t = t.to(device=device)
        if compute_dtype is not None and dt != compute_dtype and dt != torch.int8:
            t = t.to(compute_dtype)
        return t

    def load_projection_nf4(
        self,
        entry: StoredSliceEntry,
        proj: str,
        *,
        device,
        compute_dtype,
    ):
        """Load a packed NF4 slice straight into a ``bitsandbytes.nn.Params4bit`` (zero FP16 weight)."""
        import torch
        import bitsandbytes as bnb
        import bitsandbytes.functional as bnb_f

        blob = entry.blobs[proj]
        meta = blob.get("nf4_meta")
        if meta is None:
            raise ValueError(f"Slice {entry.key}/{proj} is not stored in NF4 format")
        dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
        orig_dtype = dtype_map.get(meta["dtype"], compute_dtype)
        q_data = self._read_tensor(blob["data"], device=device, compute_dtype=None).contiguous()
        absmax = self._read_tensor(blob["absmax"], device=device, compute_dtype=None).contiguous()
        code = self._read_tensor(blob["code"], device=device, compute_dtype=None).contiguous()
        state2 = None
        offset = None
        nested = bool(meta.get("nested", False))
        if nested and "nested_absmax" in blob:
            n_abs = self._read_tensor(blob["nested_absmax"], device=device, compute_dtype=None).contiguous()
            n_code = self._read_tensor(blob["nested_code"], device=device, compute_dtype=None).contiguous()
            state2 = bnb_f.QuantState(
                absmax=n_abs,
                code=n_code,
                blocksize=int(meta["nested_blocksize"]),
                dtype=torch.float32,
            )
            offset = torch.tensor(float(meta["nested_offset"]), device=device, dtype=torch.float32)
            # Pre-flatten nested absmax once so CUDA Graph replay skips double-quant kernel.
            absmax = bnb_f.dequantize_blockwise(absmax, state2)
            absmax += offset
            absmax = absmax.float()
            nested = False
            state2 = None
            offset = None

        qs = bnb_f.QuantState(
            absmax=absmax,
            shape=torch.Size(meta["shape"]),
            code=code,
            blocksize=int(meta["blocksize"]),
            quant_type=str(meta["quant_type"]),
            dtype=orig_dtype,
            offset=offset,
            state2=state2,
        )
        qs.nested = nested
        return bnb.nn.Params4bit(
            data=q_data,
            requires_grad=False,
            quant_state=qs,
            blocksize=int(meta["blocksize"]),
            compress_statistics=False,
            quant_type=str(meta["quant_type"]),
            bnb_quantized=True,
        ), tuple(int(d) for d in meta["shape"])

    def load_projection(
        self,
        entry: StoredSliceEntry,
        proj: str,
        *,
        device,
        compute_dtype,
        quant_axis: int,
    ):
        """Read and (if int8 or nf4) dequantize one slice tensor onto ``device``."""
        import torch

        blob = entry.blobs[proj]
        if blob.get("nf4_meta") is not None:
            import bitsandbytes.functional as bnb_f

            p4, _shape = self.load_projection_nf4(entry, proj, device=device, compute_dtype=compute_dtype)
            return bnb_f.dequantize_4bit(p4.data, p4.quant_state).to(compute_dtype)
        data = self._read_tensor(blob["data"], device=device, compute_dtype=None)
        scale_ref = blob.get("scale")
        if scale_ref is not None:
            scale = self._read_tensor(scale_ref, device=device, compute_dtype=torch.float32)
            shape = [1] * data.ndim
            shape[0 if quant_axis == 1 else 1] = scale.numel()
            return (data.float() * scale.view(*shape)).to(compute_dtype)
        if data.dtype != compute_dtype:
            return data.to(compute_dtype)
        return data


class NeuronStoreApplier:
    """Plugs directly into ``RoleEngine(slice_applier=...)`` to mount only active neuron slices from disk.

    ``keep_old_on`` controls what happens to replaced FFN modules:
    - ``"cpu"``  (default): offloads original modules to CPU RAM so VRAM is actually freed and restore() works.
    - ``"drop"`` : drops old slice references entirely (zero RAM/VRAM retention; for mmap-only models).
    - ``"keep"`` : keeps previous modules untouched in memory (legacy behavior).
    """

    def __init__(self, store: NeuronStore, *, compute_dtype=None, keep_old_on: str = "cpu"):
        if keep_old_on not in ("cpu", "drop", "keep"):
            raise ValueError("keep_old_on must be 'cpu', 'drop' or 'keep'")
        self.store = store
        self._compute_dtype = compute_dtype
        self.keep_old_on = keep_old_on
        self._saved: list[tuple[object, dict[str, object]]] = []
        self._saved_devices: dict[int, object] = {}
        self._core_cache: dict[tuple[str, int, int, int], object] = {}

    def for_role(self, role, handles):
        if self.store.roles and role not in self.store.roles:
            return None
        layout = {str(h.layer_idx): {"kind": h.kind, "intermediate_size": h.intermediate_size} for h in handles}
        if self.store.layers and self.store.layers != layout:
            return None
        return type(self)(self.store, compute_dtype=self._compute_dtype, keep_old_on=self.keep_old_on)

    def restore(self, model=None) -> None:
        import gc
        import torch

        if self.keep_old_on == "drop":
            self._saved.clear()
            self._saved_devices.clear()
            return
        for module, attrs in reversed(self._saved):
            for name, value in attrs.items():
                orig_dev = self._saved_devices.pop(id(value), None)
                if orig_dev is not None and value is not None and hasattr(value, "to"):
                    value = value.to(orig_dev)
                setattr(module, name, value)
        self._saved.clear()
        self._saved_devices.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _stash_old(self, module, attrs: dict[str, object]) -> None:
        if self.keep_old_on == "drop":
            for name in attrs:
                setattr(module, name, None)
            return
        saved: dict[str, object] = {}
        for name, val in attrs.items():
            if self.keep_old_on == "cpu" and val is not None and hasattr(val, "to"):
                w = getattr(val, "weight", None)
                dev = getattr(w, "device", None) if w is not None else None
                if dev is not None and dev.type == "cuda":
                    self._saved_devices[id(val)] = dev
                    val = val.to("cpu")
            saved[name] = val
            setattr(module, name, None)
        self._saved.append((module, saved))

    def release(self) -> None:
        """Drop all cached CORE slice tensors (call on model eviction)."""
        self.restore()
        self._core_cache.clear()

    def _load_or_cache(self, entry: StoredSliceEntry, proj: str, *, cache: bool, device, dtype, quant_axis: int):
        ckey = (proj, entry.layer_idx, entry.offset, entry.count)
        if cache and ckey in self._core_cache:
            return self._core_cache[ckey]
        t = self.store.load_projection(entry, proj, device=device, compute_dtype=dtype, quant_axis=quant_axis)
        if cache:
            self._core_cache[ckey] = t
        return t

    def __call__(self, model, attribution: NeuronAttributionMap | None) -> dict:
        import gc
        import torch
        import torch.nn as nn

        self.restore(model)
        if attribution is None:
            return {"signature": "full", "layers_loaded": 0}

        handles = {h.layer_idx: h for h in find_mlp_modules(model)}
        device = getattr(model, "device", torch.device("cpu"))
        dtype = self._compute_dtype or getattr(model, "dtype", torch.float16)
        loaded_layers = 0

        # Pre-release replaced layers so old GPU tensors do not overlap with new active slices.
        planned: list[tuple[MlpHandle, list[tuple[LayerNeuronSlice, StoredSliceEntry]]]] = []
        for layer_idx, h in handles.items():
            active = attribution.active_slices_for(layer_idx, kind="ffn")
            if not active:
                continue
            entries: list[tuple[LayerNeuronSlice, StoredSliceEntry]] = []
            for s in active:
                e = self.store.entries.get((layer_idx, s.offset, s.count))
                if e is not None:
                    entries.append((s, e))
            if not entries:
                continue
            if h.kind == "gated_split":
                self._stash_old(
                    h.module,
                    {
                        h.gate_attr: getattr(h.module, h.gate_attr),
                        h.up_attr: getattr(h.module, h.up_attr),
                        h.down_attr: getattr(h.module, h.down_attr),
                    },
                )
            elif h.kind == "mlp_2layer":
                self._stash_old(
                    h.module,
                    {
                        h.up_attr: getattr(h.module, h.up_attr),
                        h.down_attr: getattr(h.module, h.down_attr),
                    },
                )
            planned.append((h, entries))

        if planned and device.type == "cuda":
            gc.collect()
            torch.cuda.empty_cache()

        def _build_nf4_linear(entries_list, proj_name: str, cat_dim: int, quant_axis: int):
            import bitsandbytes as bnb
            from core.graph_decode import precompute_nested_absmax as _pre_abs

            if len(entries_list) == 1:
                _s, e = entries_list[0]
                p4, shape = self.store.load_projection_nf4(e, proj_name, device=device, compute_dtype=dtype)
                lin = bnb.nn.Linear4bit(
                    shape[1], shape[0], bias=False, compute_dtype=dtype, compress_statistics=False, quant_type="nf4"
                )
                lin.weight = p4
                return lin
            # Merge multiple NF4 slices cleanly into one Linear4bit (no FP16 tensor left resident).
            parts = [
                self.store.load_projection(e, proj_name, device=device, compute_dtype=dtype, quant_axis=quant_axis)
                for _s, e in entries_list
            ]
            merged = torch.cat(parts, dim=cat_dim).contiguous()
            del parts
            lin = bnb.nn.Linear4bit(
                merged.shape[1], merged.shape[0], bias=False, compute_dtype=dtype, compress_statistics=True, quant_type="nf4"
            )
            lin.weight = bnb.nn.Params4bit(
                merged, requires_grad=False, quant_type="nf4", compress_statistics=True
            ).to(device)
            del merged
            _pre_abs(lin)
            return lin

        for h, entries in planned:
            all_nf4 = (
                device.type == "cuda"
                and all(e.precision == PrecisionTier.NF4.value for _s, e in entries)
            )
            if h.kind == "gated_split":
                if all_nf4:
                    lin_g = _build_nf4_linear(entries, "gate", cat_dim=0, quant_axis=1)
                    lin_u = _build_nf4_linear(entries, "up", cat_dim=0, quant_axis=1)
                    lin_d = _build_nf4_linear(entries, "down", cat_dim=1, quant_axis=0)
                else:
                    gates = [
                        self._load_or_cache(e, "gate", cache=(s.tier == NeuronTier.CORE), device=device, dtype=dtype, quant_axis=1)
                        for s, e in entries
                    ]
                    ups = [
                        self._load_or_cache(e, "up", cache=(s.tier == NeuronTier.CORE), device=device, dtype=dtype, quant_axis=1)
                        for s, e in entries
                    ]
                    downs = [
                        self._load_or_cache(e, "down", cache=(s.tier == NeuronTier.CORE), device=device, dtype=dtype, quant_axis=0)
                        for s, e in entries
                    ]
                    w_gate = torch.cat(gates, dim=0)
                    w_up = torch.cat(ups, dim=0)
                    w_down = torch.cat(downs, dim=1)
                    lin_g = nn.Linear(w_gate.shape[1], w_gate.shape[0], bias=False, device=device, dtype=dtype)
                    lin_u = nn.Linear(w_up.shape[1], w_up.shape[0], bias=False, device=device, dtype=dtype)
                    lin_d = nn.Linear(w_down.shape[1], w_down.shape[0], bias=False, device=device, dtype=dtype)
                    with torch.no_grad():
                        lin_g.weight.copy_(w_gate)
                        lin_u.weight.copy_(w_up)
                        lin_d.weight.copy_(w_down)
                    del gates, ups, downs, w_gate, w_up, w_down
                setattr(h.module, h.gate_attr, lin_g)
                setattr(h.module, h.up_attr, lin_u)
                setattr(h.module, h.down_attr, lin_d)
                loaded_layers += 1
            elif h.kind == "mlp_2layer":
                if all_nf4:
                    lin_u = _build_nf4_linear(entries, "up", cat_dim=0, quant_axis=1)
                    lin_d = _build_nf4_linear(entries, "down", cat_dim=1, quant_axis=0)
                else:
                    ups = [
                        self._load_or_cache(e, "up", cache=(s.tier == NeuronTier.CORE), device=device, dtype=dtype, quant_axis=1)
                        for s, e in entries
                    ]
                    downs = [
                        self._load_or_cache(e, "down", cache=(s.tier == NeuronTier.CORE), device=device, dtype=dtype, quant_axis=0)
                        for s, e in entries
                    ]
                    w_up = torch.cat(ups, dim=0)
                    w_down = torch.cat(downs, dim=1)
                    lin_u = nn.Linear(w_up.shape[1], w_up.shape[0], bias=False, device=device, dtype=dtype)
                    lin_d = nn.Linear(w_down.shape[1], w_down.shape[0], bias=False, device=device, dtype=dtype)
                    with torch.no_grad():
                        lin_u.weight.copy_(w_up)
                        lin_d.weight.copy_(w_down)
                    del ups, downs, w_up, w_down
                setattr(h.module, h.up_attr, lin_u)
                setattr(h.module, h.down_attr, lin_d)
                loaded_layers += 1

        return {"signature": attribution.task_signature, "layers_loaded": loaded_layers}


def quantize_backbone_nf4(model, *, device: str = "cuda", compute_dtype=None) -> dict[str, int]:
    """Quantize non-FFN dense ``nn.Linear`` backbone layers (e.g. attention projections) to packed NF4.

    Leaves ``embed_tokens``, ``lm_head``, and FFN slices untouched so an ``.nstore``-backed model
    keeps its backbone compact in VRAM (actually beating full-model NF4 when dormant FFN slices stay on disk).
    """
    import bitsandbytes as bnb
    import torch
    import torch.nn as nn
    from core.graph_decode import precompute_nested_absmax as _pre_abs

    dev = torch.device(device)
    dt = compute_dtype if compute_dtype is not None else torch.float16
    ffn_modules = {id(getattr(h.module, a)) for h in find_mlp_modules(model) for a in (h.gate_attr, h.up_attr, h.down_attr) if a and hasattr(h.module, a)}
    replaced = 0
    for mod_name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        if id(mod) in ffn_modules:
            continue
        if mod_name == "lm_head" or mod_name.endswith(".embed_tokens"):
            continue
        if getattr(mod.weight, "quant_state", None) is not None:
            continue
        parent_name, _, attr = mod_name.rpartition(".")
        parent = dict(model.named_modules())[parent_name] if parent_name else model
        has_bias = mod.bias is not None
        q_lin = bnb.nn.Linear4bit(
            mod.in_features,
            mod.out_features,
            bias=has_bias,
            compute_dtype=dt,
            compress_statistics=True,
            quant_type="nf4",
        )
        q_lin.weight = bnb.nn.Params4bit(
            mod.weight.detach().to(dt),
            requires_grad=False,
            quant_type="nf4",
            compress_statistics=True,
        ).to(dev)
        if has_bias:
            q_lin.bias = nn.Parameter(mod.bias.detach().to(device=dev, dtype=dt), requires_grad=False)
        setattr(parent, attr, q_lin)
        replaced += 1
    if replaced:
        _pre_abs(model)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    return {"layers_quantized": replaced}
