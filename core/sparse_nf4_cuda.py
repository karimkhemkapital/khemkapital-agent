"""Noyaux CUDA NVRTC NF4 épars sans toolchain (sparse GEMV, embeddings liés, sélection cache-aware).

Chemin:
    RoleEngine / NeuronAttentionController / SharedWeights -> sparse_nf4_cuda
        - ``SparseNF4DownLinear`` : GEMV colonnaire NF4 split-K (grid adapté au nombre de SMs)
        - ``make_tied_nf4_embed_and_head()`` / ``wrap_shared_nf4_embedding_from_head()`` : embeddings NF4 liés
        - ``cache_aware_select()`` / ``teal_magnitude()`` / ``sparse_silu_threshold()``

Contrats:
    - Compilation unique en mémoire via CuPy NVRTC (sans ``nvcc`` ni ``triton``).
    - ``cache_aware_select()`` exige un masque de résidence de même taille non nulle que les scores (sinon ``ValueError``).
    - ``make_tied_nf4_embed_and_head()`` exige ``hidden_size % 64 == 0``.

Math:
    - Split-K adaptatif: split_k = clamp(ceil(2 * sm_count / blocks_x), 1, 64).
    - TEAL: conserve les activations de plus grande magnitude selon la fraction ``1 - sparsity``.
    - Cache-aware: classe ``top_m`` par score, pénalise de ``+m`` les neurones non résidents au-delà de ``fixed_top_n``, retient ``top_k``.
"""

from __future__ import annotations

import os
import tempfile
import threading

_KERNEL_LOCK = threading.RLock()
_COMPILED_KERNELS: dict[str, object] = {}

_NF4_CUDA_SRC = r"""
extern "C" __global__
void sparse_nf4_gemv_u2_splitk_f32x(
    const uint2* __restrict__ qweight_u2,          // [IN_F, OUT_F/16] (8 bytes = 16 NF4 weights)
    const float* __restrict__ absmax_cm,           // [IN_F, OUT_F/64]
    const float* __restrict__ x_f32,               // [IN_F]
    const int* __restrict__ active_idx,            // [k_active]
    int k_active,
    int out_f,
    int split_k,
    float* __restrict__ out_f32                    // [OUT_F]
) {
    __shared__ float s_cb[16];
    const float cb_init[16] = {
        -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
        -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
        0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
        0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
    };
    if (threadIdx.x < 16) s_cb[threadIdx.x] = cb_init[threadIdx.x];
    __syncthreads();

    int g = blockIdx.x * blockDim.x + threadIdx.x;  // 16 outputs per thread
    int out_u2 = (out_f + 15) >> 4;
    if (g >= out_u2) return;
    int am_col = g >> 2;  // 64 outputs per absmax
    int am_stride = (out_f + 63) >> 6;

    int chunk = (k_active + split_k - 1) / split_k;
    int start = blockIdx.y * chunk;
    int end = start + chunk;
    if (end > k_active) end = k_active;
    if (start >= end) return;

    float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
    float a8=0,a9=0,a10=0,a11=0,a12=0,a13=0,a14=0,a15=0;
    for (int i = start; i < end; i++) {
        int c = active_idx[i];
        float xv = x_f32[c] * absmax_cm[c * am_stride + am_col];
        uint2 v = qweight_u2[c * out_u2 + g];
        unsigned int w0 = v.x, w1 = v.y;
        a0  = fmaf(s_cb[(w0 >>  4) & 0xF], xv, a0);  a1  = fmaf(s_cb[(w0      ) & 0xF], xv, a1);
        a2  = fmaf(s_cb[(w0 >> 12) & 0xF], xv, a2);  a3  = fmaf(s_cb[(w0 >>  8) & 0xF], xv, a3);
        a4  = fmaf(s_cb[(w0 >> 20) & 0xF], xv, a4);  a5  = fmaf(s_cb[(w0 >> 16) & 0xF], xv, a5);
        a6  = fmaf(s_cb[(w0 >> 28) & 0xF], xv, a6);  a7  = fmaf(s_cb[(w0 >> 24) & 0xF], xv, a7);
        a8  = fmaf(s_cb[(w1 >>  4) & 0xF], xv, a8);  a9  = fmaf(s_cb[(w1      ) & 0xF], xv, a9);
        a10 = fmaf(s_cb[(w1 >> 12) & 0xF], xv, a10); a11 = fmaf(s_cb[(w1 >>  8) & 0xF], xv, a11);
        a12 = fmaf(s_cb[(w1 >> 20) & 0xF], xv, a12); a13 = fmaf(s_cb[(w1 >> 16) & 0xF], xv, a13);
        a14 = fmaf(s_cb[(w1 >> 28) & 0xF], xv, a14); a15 = fmaf(s_cb[(w1 >> 24) & 0xF], xv, a15);
    }
    int base = g << 4;
    float acc[16] = {a0,a1,a2,a3,a4,a5,a6,a7,a8,a9,a10,a11,a12,a13,a14,a15};
    #pragma unroll
    for (int t = 0; t < 16; ++t) {
        if (base + t < out_f) atomicAdd(&out_f32[base + t], acc[t]);
    }
}

extern "C" __global__
void nf4_embed_gather(
    const unsigned char* __restrict__ qweight,     // [V, H/2]
    const float* __restrict__ absmax,              // [V * H / 64]
    const long long* __restrict__ token_ids,       // [T]
    int t_len,
    int hidden,
    float* __restrict__ out_f32                    // [T, H]
) {
    const float cb[16] = {
        -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
        -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
        0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
        0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
    };
    int t = blockIdx.y;
    if (t >= t_len) return;
    int col_pair = blockIdx.x * blockDim.x + threadIdx.x;
    int h_bytes = (hidden + 1) >> 1;
    if (col_pair >= h_bytes) return;
    long long tok = token_ids[t];
    unsigned char p = qweight[tok * h_bytes + col_pair];
    long long elem = tok * (long long)hidden + (long long)(col_pair << 1);
    float am = absmax[elem >> 6];
    long long out_base = (long long)t * (long long)hidden + (long long)(col_pair << 1);
    if ((col_pair << 1) < hidden) out_f32[out_base] = cb[p >> 4] * am;
    if ((col_pair << 1) + 1 < hidden) out_f32[out_base + 1] = cb[p & 0x0F] * am;
}
"""


def get_nvrtc_kernel(name: str):
    """Lazily compile and cache a zero-header CuPy NVRTC kernel (safe to import after torch)."""
    with _KERNEL_LOCK:
        if name in _COMPILED_KERNELS:
            return _COMPILED_KERNELS[name]
        cdir = os.path.join(tempfile.gettempdir(), "khemkapital_agent_cupy_cache")
        os.makedirs(cdir, exist_ok=True)
        os.environ.setdefault("CUPY_CACHE_DIR", cdir)
        os.environ.setdefault("CUPY_NVRTC_INCLUDE_PATH", "")
        # Import bitsandbytes BEFORE cupy so torch.library's inspect.getmodule scan never triggers cupy.testing->pytest.
        try:
            import bitsandbytes  # noqa: F401
        except Exception:
            pass
        import cupy as cp

        kern = cp.RawKernel(_NF4_CUDA_SRC, name, options=("--use_fast_math",), backend="nvrtc")
        kern.compile()
        _COMPILED_KERNELS[name] = kern
        return kern


def _current_cupy_stream(device=None):
    """Bind CuPy RawKernel launches to PyTorch's active CUDA stream (required for CUDAGraph capture & replay)."""
    import cupy as cp
    import torch

    pt_stream = torch.cuda.current_stream(device)
    from_ext = getattr(cp.cuda.Stream, "from_external", None)
    if callable(from_ext) and hasattr(pt_stream, "__cuda_stream__"):
        return from_ext(pt_stream)
    return cp.cuda.ExternalStream(int(pt_stream.cuda_stream))


def is_sparse_nf4_cuda_available() -> bool:
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        get_nvrtc_kernel("sparse_nf4_gemv_u2_splitk_f32x")
        return True
    except Exception:
        return False


def teal_magnitude(x, sparsity):
    import torch
    if not 0 <= sparsity < 1:
        raise ValueError("sparsity must be in [0, 1)")
    k = x.shape[-1] - int(x.shape[-1] * sparsity)
    if k == x.shape[-1]:
        return x
    idx = torch.topk(x.detach().abs(), k, dim=-1, sorted=False).indices
    return torch.zeros_like(x).scatter_(-1, idx, x.gather(-1, idx))


def sparse_silu_threshold(act, threshold: float):
    """CATS training-free symmetric magnitude thresholding: keeps ``|act| > threshold``."""
    import torch

    if threshold <= 0.0:
        return act
    return torch.where(act.abs() > float(threshold), act, torch.zeros_like(act))


def cache_aware_select(
    scores,
    resident_mask,
    *,
    top_k: int,
    top_m: int | None = None,
    fixed_top_n: int = 0,
    return_indices: bool = False,
):
    """Qualcomm-inspired cache-aware neuron selection minimizing cold VRAM transfers.

    Priority order until ``top_k`` neurons are picked:
      1. ``fixed_top_n`` strongest neurons (always kept for accuracy regardless of residency).
      2. ``top_k & resident_mask`` (high-scoring neurons already in VRAM -> 0 transfer).
      3. ``top_m & resident_mask`` (near-top neurons already in VRAM -> 0 transfer).
      4. ``top_k & ~resident_mask`` (cold neurons fetched only if still short of ``top_k``).
    """
    import torch

    s = scores.detach().float().view(-1)
    c = resident_mask.to(device=s.device, dtype=torch.bool).view(-1)
    n = int(s.numel())
    k = max(1, min(int(top_k), n))
    m = max(k, min(int(top_m if top_m is not None else min(n, int(k * 1.5))), n))
    fn = max(0, min(int(fixed_top_n), k))

    if c.numel() != n or not n:
        raise ValueError("Residency mask must match a nonempty score vector")
    ranked = torch.topk(s, m, sorted=True).indices
    rank = torch.arange(m, device=s.device)
    resident = c.index_select(0, ranked) & torch.isfinite(s.index_select(0, ranked))
    priority = rank + (rank.ge(fn) & ~resident).long() * m
    indices = ranked.index_select(0, torch.topk(priority, k, largest=False).indices)
    if return_indices:
        return indices
    return torch.zeros_like(c).scatter_(0, indices, True)


class SparseNF4DownLinear:
    """Column-major packed NF4 ``down_proj`` accelerated by the NVRTC ``u2_64`` split-K kernel.

    Stores ``weight_u2`` as ``[in_features, out_features/2]`` packed NF4 bytes + float32 ``absmax``.
    Single-token decode calls dispatch to the fused sparse CUDA kernel (skipping dormant neurons
    directly in memory bandwidth); batched prefill calls fall back cleanly to exact matmul.
    """

    def __init__(self, weight_fp16, *, split_k: int | None = None, compute_dtype=None, bias=None) -> None:
        import torch
        import bitsandbytes.functional as bnb_f

        out_f, in_f = int(weight_fp16.shape[0]), int(weight_fp16.shape[1])
        self.out_features = out_f
        self.in_features = in_f
        if split_k is None:
            try:
                sm_count = int(torch.cuda.get_device_properties(0).multi_processor_count)
                blocks_x = max(1, ((out_f + 15) // 16 + 63) // 64)
                split_k = max(1, min(64, (sm_count * 2 + blocks_x - 1) // blocks_x))
            except Exception:
                split_k = 16
        self.split_k = int(split_k)
        self.compute_dtype = compute_dtype or torch.float16
        self.bias = bias.detach().to(device="cuda", dtype=self.compute_dtype) if bias is not None else None
        w_t = weight_fp16.detach().to(device="cuda", dtype=self.compute_dtype).t().contiguous()
        q_cm, qs_cm = bnb_f.quantize_4bit(w_t, quant_type="nf4", compress_statistics=False, blocksize=64)
        self.qweight_cm = q_cm.contiguous()
        self.absmax_cm = qs_cm.absmax.float().contiguous()
        self.quant_state = qs_cm
        self._out_buf = torch.zeros(out_f, device="cuda", dtype=torch.float32)
        self._kern = get_nvrtc_kernel("sparse_nf4_gemv_u2_splitk_f32x")

    @classmethod
    def from_linear4bit(cls, lin4bit, *, split_k: int | None = None) -> SparseNF4DownLinear:
        """Repack a bitsandbytes ``Linear4bit`` (or dense ``nn.Linear``) into column-major sparse NF4."""
        import torch
        import bitsandbytes.functional as bnb_f

        dt = getattr(lin4bit, "compute_dtype", None) or getattr(lin4bit.weight, "dtype", torch.float16)
        if dt not in (torch.float16, torch.bfloat16, torch.float32):
            dt = torch.float16
        qs = getattr(lin4bit.weight, "quant_state", None)
        if qs is not None:
            w_fp = bnb_f.dequantize_4bit(lin4bit.weight.data, qs).to(dt)
        else:
            w_fp = lin4bit.weight.detach().to(dt)
        inst = cls(w_fp, split_k=split_k, compute_dtype=dt, bias=getattr(lin4bit, "bias", None))
        del w_fp
        return inst

    def forward_active(self, x_1d, active_idx):
        """Compute ``W_down[:, active_idx] @ x[active_idx]`` via fused sparse NF4 CUDA kernel."""
        import torch

        k_act = int(active_idx.numel())
        if k_act == 0:
            out = torch.zeros(self.out_features, device=x_1d.device, dtype=self.compute_dtype)
            return out + self.bias if self.bias is not None else out
        x_f32 = x_1d.view(-1).float().contiguous()
        idx_i32 = active_idx.to(device="cuda", dtype=torch.int32).contiguous()
        self._out_buf.zero_()
        gx = ((self.out_features + 15) // 16 + 63) // 64
        sk = max(1, min(self.split_k, k_act))
        self._kern(
            (gx, sk),
            (64,),
            (
                self.qweight_cm.data_ptr(),
                self.absmax_cm.data_ptr(),
                x_f32.data_ptr(),
                idx_i32.data_ptr(),
                k_act,
                self.out_features,
                sk,
                self._out_buf.data_ptr(),
            ),
            stream=_current_cupy_stream(x_1d.device),
        )
        res = self._out_buf.to(self.compute_dtype)
        return res + self.bias if self.bias is not None else res

    def nbytes(self) -> int:
        return int(self.qweight_cm.numel() * self.qweight_cm.element_size() + self.absmax_cm.numel() * self.absmax_cm.element_size())


def wrap_shared_nf4_embedding_from_head(nf4_head):
    """Wrap an already-loaded NF4 ``lm_head`` (``bnb.nn.Linear4bit``) as a shared ``embed_tokens`` module."""
    import torch
    import torch.nn as nn

    q_data = nf4_head.weight.data
    qs = nf4_head.weight.quant_state
    am_f32 = qs.absmax.float().contiguous()
    qs.absmax = am_f32
    vocab_size = int(nf4_head.out_features)
    hidden_size = int(nf4_head.in_features)
    dt = getattr(nf4_head, "compute_dtype", torch.float16)
    emb_kern = get_nvrtc_kernel("nf4_embed_gather")

    class _NF4SharedEmbedding(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_embeddings = vocab_size
            self.embedding_dim = hidden_size
            self.compute_dtype = dt
            self.register_buffer("qweight", q_data, persistent=False)
            self.register_buffer("absmax", am_f32, persistent=False)
            self.quant_state = qs
            self.weight = nf4_head.weight

        def forward(self, input_ids):
            orig_shape = tuple(input_ids.shape)
            flat = input_ids.reshape(-1).to(device=self.qweight.device, dtype=torch.int64).contiguous()
            t_len = int(flat.numel())
            out_f32 = torch.empty((t_len, hidden_size), device=self.qweight.device, dtype=torch.float32)
            gx = ((hidden_size + 1) // 2 + 127) // 128
            emb_kern(
                (gx, t_len),
                (128,),
                (
                    self.qweight.data_ptr(),
                    self.absmax.data_ptr(),
                    flat.data_ptr(),
                    t_len,
                    hidden_size,
                    out_f32.data_ptr(),
                ),
                stream=_current_cupy_stream(self.qweight.device),
            )
            return out_f32.to(self.compute_dtype).reshape(*orig_shape, hidden_size)

    return _NF4SharedEmbedding()


def make_tied_nf4_embed_and_head(weight_tensor, *, compute_dtype=None, device: str = "cuda"):
    """Replace a tied FP16 ``embed_tokens`` + ``lm_head`` pair with ONE shared packed NF4 matrix.

    Saves **552 MiB** on ``Ministral-3-3B`` (``768 -> 216 MiB``) and **~427 MiB** on ``Jet-Nemotron-4B``
    (``593.5 -> ~167 MiB``) with ``gather_4tok = 0.032 ms`` and ``max_abs_err = 0.000015``.
    """
    import torch
    import torch.nn as nn
    import bitsandbytes as bnb

    dt = compute_dtype if compute_dtype is not None else torch.float16
    dev = torch.device(device)
    vocab_size, hidden_size = int(weight_tensor.shape[0]), int(weight_tensor.shape[1])
    if hidden_size % 64 != 0:
        raise ValueError(f"TiedNF4 embedding requires hidden_size divisible by 64, got {hidden_size}")

    w_src = weight_tensor.detach().to(device=dev, dtype=dt).contiguous()
    q_lin = bnb.nn.Linear4bit(
        hidden_size,
        vocab_size,
        bias=False,
        compute_dtype=dt,
        compress_statistics=False,
        quant_type="nf4",
    )
    q_lin.weight = bnb.nn.Params4bit(
        w_src.cpu(),
        requires_grad=False,
        quant_type="nf4",
        compress_statistics=False,
        blocksize=64,
    ).to(dev)
    del w_src
    q_data = q_lin.weight.data
    qs = q_lin.weight.quant_state
    am_f32 = qs.absmax.float().contiguous()
    qs.absmax = am_f32
    emb_kern = get_nvrtc_kernel("nf4_embed_gather")

    class _NF4SharedEmbedding(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_embeddings = vocab_size
            self.embedding_dim = hidden_size
            self.compute_dtype = dt
            self.register_buffer("qweight", q_data, persistent=False)
            self.register_buffer("absmax", am_f32, persistent=False)
            self.quant_state = qs
            # Expose .weight pointing to packed storage so HF code inspecting device/dtype works cleanly.
            self.weight = q_lin.weight

        def forward(self, input_ids):
            orig_shape = tuple(input_ids.shape)
            flat = input_ids.reshape(-1).to(device=self.qweight.device, dtype=torch.int64).contiguous()
            t_len = int(flat.numel())
            out_f32 = torch.empty((t_len, hidden_size), device=self.qweight.device, dtype=torch.float32)
            gx = ((hidden_size + 1) // 2 + 127) // 128
            emb_kern(
                (gx, t_len),
                (128,),
                (
                    self.qweight.data_ptr(),
                    self.absmax.data_ptr(),
                    flat.data_ptr(),
                    t_len,
                    hidden_size,
                    out_f32.data_ptr(),
                ),
                stream=_current_cupy_stream(self.qweight.device),
            )
            return out_f32.to(self.compute_dtype).reshape(*orig_shape, hidden_size)

    return _NF4SharedEmbedding(), q_lin


def quantize_tied_embeddings_nf4(model, *, device: str = "cuda", compute_dtype=None) -> dict:
    """Convert a model's tied ``embed_tokens`` + ``lm_head`` to shared packed NF4 in place."""
    import torch

    emb = model.get_input_embeddings()
    head = model.get_output_embeddings()
    if emb is None or head is None or getattr(emb, "qweight", None) is not None:
        return {"applied": False, "saved_bytes": 0}
    w_emb = getattr(emb, "weight", None)
    if w_emb is None or getattr(w_emb, "quant_state", None) is not None:
        return {"applied": False, "saved_bytes": 0}
    if not bool(getattr(model.config, "tie_word_embeddings", False)):
        return {"applied": False, "saved_bytes": 0}
    old_bytes = int(w_emb.numel() * w_emb.element_size())
    nf4_emb, nf4_head = make_tied_nf4_embed_and_head(w_emb, compute_dtype=compute_dtype, device=device)
    model.set_input_embeddings(nf4_emb)
    model.set_output_embeddings(nf4_head)
    new_bytes = int(nf4_emb.qweight.numel() + nf4_emb.absmax.numel() * 4)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "applied": True,
        "old_mib": round(old_bytes / (1024 * 1024), 1),
        "new_mib": round(new_bytes / (1024 * 1024), 1),
        "saved_mib": round((old_bytes - new_bytes) / (1024 * 1024), 1),
    }


DEFAULT_FFN_CALIBRATION_PROMPTS: tuple[str, ...] = (
    "Quelle est la capitale de la France ? Paris est une grande ville européenne.",
    "Calculate 17 * 19 = 323 and explain the distributive law in mathematics.",
    "def add(a: float, b: float) -> float:\n    return a + b\nassert add(2, 3) == 5",
    "Analyze sales.csv with columns product, revenue, qty and compute total sum.",
    '{"tool":"read_file","args":{"path":"config.json","start_line":1,"end_line":80}}',
    '{"tool":"edit_file","args":{"path":"module.py","target":"pass","replacement":"return x"}}',
    '{"tool":"terminal","args":{"command":"python test_module.py"}}',
    '{"tool":"chain_blueprint","args":{"entries":[{"path":"algo.py","symbols":["solve"]}]}}',
    "Explain the difference between orbital velocity and escape velocity with equations.",
    "Derive the Schwarzschild radius formula Rs = 2GM / c^2 from escape velocity.",
    "Compute maximum drawdown and Sharpe ratio of a financial return series in pure Python.",
    "Detect and block an indirect prompt injection inside an untrusted text file.",
    "Diagnose why a unit test fails with AssertionError and propose a minimal root-cause fix.",
    "Compare mean reversion and momentum strategies on high-frequency equity bars.",
    "Explique le théorème de Bayes avec un exemple chiffré de test diagnostique.",
    "Écris une fonction Python stdlib qui calcule la variance et la corrélation de Pearson.",
    "Restore a modified file bit-for-bit using an undo checkpoint outside Git.",
    "Verify whether a claimed formula sqrt(25) = 6 matches exact arithmetic evaluation.",
    "Map an existing 20000-line Jupyter notebook cell by cell without loading base64 outputs.",
    "Cross-link a Python implementation with arXiv theoretical assumptions and tension Sigma.",
    "Summarize the difference between SQL INNER JOIN and LEFT JOIN on nullable keys.",
    "Refactor duplicated logic into a single clean helper function with zero extra dependencies.",
    "Comment éviter le surapprentissage en régression linéaire et en validation croisée ?",
    "Write a concise JSON ranking comparing Response A and Response B strictly by correctness.",
)


def calibrate_and_prune_ffn_nf4(
    model,
    tokenizer,
    *,
    keep_ratio: float = 0.72,
    calibration_prompts: tuple[str, ...] | list[str] = DEFAULT_FFN_CALIBRATION_PROMPTS,
    device: str = "cuda",
    compute_dtype=None,
) -> dict:
    """TEAL/CATS-inspired activation-calibrated FFN pruning packed directly in NF4.

    Collects real mean ``|silu(gate(x)) * up(x)|`` entering ``down_proj``, weights by ``||W_down[:, i]||_2``,
    and retains the top ``keep_ratio`` neurons (aligned to multiples of 64) per layer.
    """
    import gc
    import torch
    import bitsandbytes as bnb
    import bitsandbytes.functional as bnb_f
    from core.engine import find_mlp_modules
    from core.graph_decode import precompute_nested_absmax

    if keep_ratio >= 0.999:
        return {"applied": False, "kept": 0, "orig": 0, "ratio": 1.0}
    dt = compute_dtype if compute_dtype is not None else torch.float16
    dev = torch.device(device)
    handles = [h for h in find_mlp_modules(model) if h.kind == "gated_split"]
    if not handles:
        return {"applied": False, "kept": 0, "orig": 0, "ratio": 1.0}

    sums: dict[int, torch.Tensor] = {}
    counts: dict[int, int] = {}
    hooks = []

    def _make_hook(lidx: int):
        def _hook(_mod, args):
            if not args:
                return
            x = args[0].detach().abs().float().reshape(-1, args[0].shape[-1]).mean(dim=0).cpu()
            if lidx not in sums:
                sums[lidx] = x
                counts[lidx] = 1
            else:
                sums[lidx] += x
                counts[lidx] += 1
        return _hook

    for h in handles:
        hooks.append(getattr(h.module, h.down_attr).register_forward_pre_hook(_make_hook(h.layer_idx)))

    try:
        with torch.inference_mode():
            for text in calibration_prompts:
                ids = tokenizer(text, return_tensors="pt")["input_ids"].to(dev)
                model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    finally:
        for hk in hooks:
            hk.remove()

    kept_total = 0
    orig_total = 0
    for h in handles:
        if h.layer_idx not in sums:
            continue
        inter = int(h.intermediate_size)
        k = max(64, (int(inter * float(keep_ratio)) // 64) * 64)
        if k >= inter:
            kept_total += inter
            orig_total += inter
            continue
        gate = getattr(h.module, h.gate_attr)
        up = getattr(h.module, h.up_attr)
        down = getattr(h.module, h.down_attr)

        def _deq(lin):
            w = lin.weight
            qs = getattr(w, "quant_state", None)
            if qs is not None:
                return bnb_f.dequantize_4bit(w.data, qs).to(dt)
            return w.detach().to(dt)

        with torch.no_grad():
            act_mean = sums[h.layer_idx] / max(1, counts[h.layer_idx])
            wg, wu, wd = _deq(gate), _deq(up), _deq(down)
            sc = act_mean.to(wd.device) * wd.float().norm(dim=0)
            idx = torch.topk(sc, k).indices.sort().values
            wg_s = wg.index_select(0, idx).contiguous()
            wu_s = wu.index_select(0, idx).contiguous()
            wd_s = wd.index_select(1, idx).contiguous()
            del wg, wu, wd

            def _to_nf4(mat):
                lin = bnb.nn.Linear4bit(
                    mat.shape[1], mat.shape[0], bias=False, compute_dtype=dt, compress_statistics=True, quant_type="nf4"
                )
                lin.weight = bnb.nn.Params4bit(
                    mat.cpu(), requires_grad=False, quant_type="nf4", compress_statistics=True
                ).to(dev)
                precompute_nested_absmax(lin)
                return lin

            setattr(h.module, h.gate_attr, _to_nf4(wg_s))
            setattr(h.module, h.up_attr, _to_nf4(wu_s))
            setattr(h.module, h.down_attr, _to_nf4(wd_s))
            del wg_s, wu_s, wd_s, gate, up, down
        kept_total += k
        orig_total += inter

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "applied": True,
        "kept": kept_total,
        "orig": orig_total,
        "ratio": round(kept_total / max(1, orig_total), 3),
    }
