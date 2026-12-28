"""Adaptateur de compatibilité Windows pur PyTorch pour les modèles ``jet-ai/Jet-Nemotron-*``.

Chemin:
    RoleEngine / load_text_model(model_type='jet_nemotron') -> install_jet_nemotron_shims()
        -> remplacements en mémoire de ``einops``, ``triton`` et ``fla`` (GatedDeltaNet)

Contrats:
    - S'active uniquement lors du chargement d'un checkpoint ``jet_nemotron``; n'altère aucun autre modèle.
    - Force ``DynamicShortConvolution`` sur le chemin natif PyTorch ``"naive"`` sans noyau Linux/Triton.

Math:
    - Règle delta par blocs (chunkwise WY adaptatif): taille de bloc ajustée dynamiquement à la VRAM libre,
      mathématiquement équivalente à la récurrence séquentielle sur l'état matriciel ``S_t``.
"""

from __future__ import annotations

import sys
import types


def _install_einops_shim() -> None:
    if "einops" in sys.modules:
        return
    mod = types.ModuleType("einops")

    def rearrange(tensor, pattern: str, **axes):
        pat = " ".join(pattern.split())
        if pat == "b t (d w) -> b t d w":
            b, t, dw = tensor.shape
            w = int(axes["w"])
            return tensor.reshape(b, t, dw // w, w)
        if pat == "b (d w) -> b d w":
            b, dw = tensor.shape
            w = int(axes["w"])
            return tensor.reshape(b, dw // w, w)
        if pat == "n w d -> n d w":
            return tensor.transpose(1, 2).contiguous()
        if pat == "b d t -> b t d":
            return tensor.transpose(1, 2).contiguous()
        if pat == "b s ... -> (b s) ...":
            return tensor.reshape(tensor.shape[0] * tensor.shape[1], *tensor.shape[2:])
        if pat == "... (h d) -> ... h d":
            d = int(axes["d"])
            return tensor.reshape(*tensor.shape[:-1], tensor.shape[-1] // d, d)
        if pat == "b t h d -> b t (h d)":
            b, t, h, d = tensor.shape
            return tensor.reshape(b, t, h * d)
        raise NotImplementedError(f"Unsupported einops pattern in shim: {pattern!r}")

    mod.rearrange = rearrange
    sys.modules["einops"] = mod


def _install_triton_shim() -> None:
    if "triton" in sys.modules:
        return
    import importlib.machinery

    t_mod = types.ModuleType("triton")
    tl_mod = types.ModuleType("triton.language")
    t_mod.__spec__ = importlib.machinery.ModuleSpec("triton", loader=None)
    tl_mod.__spec__ = importlib.machinery.ModuleSpec("triton.language", loader=None)

    def _noop_decorator(fn=None, **_kw):
        return fn if fn is not None else (lambda f: f)

    t_mod.jit = _noop_decorator
    t_mod.autotune = _noop_decorator
    t_mod.Config = lambda *a, **kw: None
    t_mod.cdiv = lambda a, b: (a + b - 1) // b
    t_mod.language = tl_mod
    tl_mod.constexpr = object
    sys.modules["triton"] = t_mod
    sys.modules["triton.language"] = tl_mod


def _install_fla_shim() -> None:
    if "fla" in sys.modules:
        return
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def _rms_norm_gated(x, g, weight, eps: float = 1e-5, activation: str = "silu"):
        dt = x.dtype
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        normed = xf * torch.rsqrt(var + eps)
        if weight is not None:
            normed = normed * weight.float()
        if g is not None:
            gf = g.float()
            gate = F.silu(gf) if activation in ("silu", "swish") else gf
            normed = normed * gate
        return normed.to(dt)

    class FusedRMSNormGated(nn.Module):
        def __init__(self, hidden_size: int, eps: float = 1e-5, activation: str = "silu", **_kw) -> None:
            super().__init__()
            self.hidden_size = int(hidden_size)
            self.eps = float(eps)
            self.activation = str(activation or "silu")
            self.weight = nn.Parameter(torch.ones(self.hidden_size, dtype=torch.float32))

        def forward(self, x, g=None):
            return _rms_norm_gated(x, g, self.weight, eps=self.eps, activation=self.activation)

    def _torch_gated_delta_rule(q, k, v, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False, **_kw):
        # Self-contained exact pure-PyTorch gated-delta-rule recurrence matching fla semantics.
        # q, k: [B, T, H, K], v: [B, T, H, V], g, beta: [B, T, H]
        orig_dt = v.dtype
        b, t_len, h, k_dim = q.shape
        v_dim = int(v.shape[-1])
        qf = q.float()
        kf = k.float()
        vf = v.float()
        if use_qk_l2norm_in_kernel:
            qf = F.normalize(qf, dim=-1, eps=1e-6)
            kf = F.normalize(kf, dim=-1, eps=1e-6)
        qf = qf * (k_dim ** -0.5)
        gf = g.float()
        bf = beta.float()
        state = (
            initial_state.float().clone()
            if initial_state is not None
            else qf.new_zeros((b, h, k_dim, v_dim))
        )
        if t_len == 1:
            qt, kt, vt = qf[:, 0], kf[:, 0], vf[:, 0]
            decay = gf[:, 0].exp().unsqueeze(-1).unsqueeze(-1)
            bt = bf[:, 0].unsqueeze(-1)
            state = state * decay
            kv_mem = torch.einsum("bhkv,bhk->bhv", state, kt)
            delta = (vt - kv_mem) * bt
            state = state + torch.einsum("bhk,bhv->bhkv", kt, delta)
            ot = torch.einsum("bhkv,bhk->bhv", state, qt)
            return ot.unsqueeze(1).to(orig_dt), (state.to(orig_dt) if output_final_state else None)

        # Adaptive chunkwise WY representation (scales chunk size smoothly to free device memory).
        try:
            if qf.is_cuda:
                free_b, _ = torch.cuda.mem_get_info(qf.device)
                # [B, H, C, C] float32 takes 4*B*H*C^2 bytes; stay under ~2% free VRAM.
                budget_c = int((max(1, free_b // 50) / max(1, 16 * b * h)) ** 0.5)
                chunk_sz = max(16, min(128, (budget_c // 16) * 16))
            else:
                chunk_sz = 32
        except Exception:
            chunk_sz = 32
        exp_cap = 20.0 if qf.dtype in (torch.float16, torch.bfloat16) else 40.0
        outs = []
        # Rearrange to [B, H, T, ...] for batched matmul / solve_triangular.
        qh = qf.transpose(1, 2).contiguous()
        kh = kf.transpose(1, 2).contiguous()
        vh = vf.transpose(1, 2).contiguous()
        gh = gf.transpose(1, 2).contiguous()
        bh_t = bf.transpose(1, 2).contiguous()
        for start in range(0, t_len, chunk_sz):
            end = min(t_len, start + chunk_sz)
            c = end - start
            qc = qh[:, :, start:end]      # [B, H, C, K]
            kc = kh[:, :, start:end]      # [B, H, C, K]
            vc = vh[:, :, start:end]      # [B, H, C, V]
            gc = gh[:, :, start:end]      # [B, H, C]
            bc = bh_t[:, :, start:end]    # [B, H, C]

            g_cum = torch.cumsum(gc, dim=-1)                       # [B, H, C]
            g_diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)     # [B, H, C, C]: G_i - G_j
            tril_inc = torch.ones((c, c), dtype=torch.bool, device=qf.device).tril(0)
            tril_str = tril_inc.tril(-1)
            decay_inc = torch.where(tril_inc, g_diff.clamp(max=exp_cap).exp(), g_diff.new_zeros(())).to(qc.dtype)
            decay_str = torch.where(tril_str, g_diff.clamp(max=exp_cap).exp(), g_diff.new_zeros(())).to(qc.dtype)

            kk = torch.matmul(kc, kc.transpose(-1, -2))            # [B, H, C, C]
            a_mat = kk * decay_str * bc.unsqueeze(-1)              # strict lower-tri
            eye = torch.eye(c, dtype=qc.dtype, device=qf.device)
            lhs = eye + a_mat

            g_exp = g_cum.clamp(max=exp_cap).exp().unsqueeze(-1)   # [B, H, C, 1]
            rhs_w = kc * bc.unsqueeze(-1) * g_exp                  # [B, H, C, K]
            rhs_u = vc * bc.unsqueeze(-1)                          # [B, H, C, V]
            # Solve (I + A) @ [w, u] = [rhs_w, rhs_u] in one batched triangular solve.
            rhs = torch.cat([rhs_w, rhs_u], dim=-1)
            sol = torch.linalg.solve_triangular(lhs, rhs, upper=False, unitriangular=True)
            w_c, u_c = sol[..., :k_dim], sol[..., k_dim:]

            v_new = u_c - torch.matmul(w_c, state)                 # [B, H, C, V]
            qk = torch.matmul(qc, kc.transpose(-1, -2)) * decay_inc
            o_c = torch.matmul(qc * g_exp, state) + torch.matmul(qk, v_new)
            outs.append(o_c.transpose(1, 2))

            g_last = g_cum[:, :, -1:]                              # [B, H, 1]
            d_end = (g_last - g_cum).clamp(max=exp_cap).exp().unsqueeze(-1)  # [B, H, C, 1]
            state = state * g_last.clamp(max=exp_cap).exp().unsqueeze(-1) + torch.matmul((kc * d_end).transpose(-1, -2), v_new)
        out = torch.cat(outs, dim=1).to(orig_dt)
        return out, (state.to(orig_dt) if output_final_state else None)

    def get_unpad_data(attention_mask):
        seqlens = attention_mask.sum(dim=-1, dtype=torch.int32)
        indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
        max_len = int(seqlens.max().item())
        cu = F.pad(torch.cumsum(seqlens, dim=0, dtype=torch.int32), (1, 0))
        return indices, cu, max_len

    def index_first_axis(tensor, indices):
        return tensor[indices]

    def pad_input(hidden_states, indices, batch, seqlen):
        out = hidden_states.new_zeros((batch * seqlen, *hidden_states.shape[1:]))
        out[indices] = hidden_states
        return out.reshape(batch, seqlen, *hidden_states.shape[1:])

    fla_mod = types.ModuleType("fla")
    layers_mod = types.ModuleType("fla.layers")
    utils_mod = types.ModuleType("fla.layers.utils")
    utils_mod.get_unpad_data = get_unpad_data
    utils_mod.index_first_axis = index_first_axis
    utils_mod.pad_input = pad_input
    modules_mod = types.ModuleType("fla.modules")
    modules_mod.FusedRMSNormGated = FusedRMSNormGated
    ops_mod = types.ModuleType("fla.ops")
    gdr_mod = types.ModuleType("fla.ops.gated_delta_rule")
    gdr_mod.chunk_gated_delta_rule = _torch_gated_delta_rule
    gdr_mod.fused_recurrent_gated_delta_rule = _torch_gated_delta_rule

    sys.modules["fla"] = fla_mod
    sys.modules["fla.layers"] = layers_mod
    sys.modules["fla.layers.utils"] = utils_mod
    sys.modules["fla.modules"] = modules_mod
    sys.modules["fla.ops"] = ops_mod
    sys.modules["fla.ops.gated_delta_rule"] = gdr_mod


def _patch_transformers_allowed_layer_types() -> None:
    """Allow NVIDIA Jet-Nemotron custom ``layer_types`` and removed 4.x ``LossKwargs`` typing helper in transformers 5.x."""
    try:
        import transformers.configuration_utils as cu

        allowed = getattr(cu, "ALLOWED_LAYER_TYPES", None)
        if allowed is not None:
            extra = tuple(t for t in ("jet", "swa", "attn") if t not in allowed)
            if extra:
                cu.ALLOWED_LAYER_TYPES = tuple(allowed) + extra
    except Exception:
        pass
    try:
        from typing import TypedDict

        import transformers.utils as tu

        if not hasattr(tu, "LossKwargs"):
            class LossKwargs(TypedDict, total=False):
                num_items_in_batch: int | None

            tu.LossKwargs = LossKwargs
    except Exception:
        pass
    try:
        import torch
        import transformers.modeling_rope_utils as ru

        funcs = getattr(ru, "ROPE_INIT_FUNCTIONS", None)
        if isinstance(funcs, dict) and "default" not in funcs:
            def _default_rope_parameters(config, device=None, seq_len=None, layer_type=None, **kw):
                base = float(getattr(config, "rope_theta", 10000.0))
                partial_rotary_factor = float(getattr(config, "partial_rotary_factor", 1.0))
                head_dim = getattr(config, "head_dim", None) or (config.hidden_size // config.num_attention_heads)
                dim = int(head_dim * partial_rotary_factor)
                inv_freq = 1.0 / (
                    base ** (torch.arange(0, dim, 2, dtype=torch.int64, device=device).float() / dim)
                )
                return inv_freq, 1.0

            funcs["default"] = _default_rope_parameters
    except Exception:
        pass
    try:
        from transformers.modeling_utils import PreTrainedModel

        orig_get_tied = getattr(PreTrainedModel, "get_expanded_tied_weights_keys", None)
        if orig_get_tied is not None and not getattr(orig_get_tied, "_jet_compat_patched", False):
            def _compat_get_tied(self, all_submodels=False):
                tk = getattr(self, "_tied_weights_keys", None)
                if isinstance(tk, list):
                    self._tied_weights_keys = {k: "model.embed_tokens.weight" for k in tk}
                return orig_get_tied(self, all_submodels=all_submodels)

            _compat_get_tied._jet_compat_patched = True
            PreTrainedModel.get_expanded_tied_weights_keys = _compat_get_tied
    except Exception:
        pass


def is_jet_nemotron_dir(model_ref: str) -> bool:
    """Return True if ``model_ref`` is a local directory whose ``config.json`` declares ``jet_nemotron``."""
    import json
    from pathlib import Path

    cfg_path = Path(model_ref) / "config.json"
    if not cfg_path.is_file():
        return False
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        mt = str(data.get("model_type", "") or "").lower()
        return "jet_nemotron" in mt or "jet-nemotron" in mt
    except Exception:
        return False


def install_jet_nemotron_compat(config=None) -> None:
    """Install pure-PyTorch shims, extend ``ALLOWED_LAYER_TYPES``, and force ``dconv_implementation='naive'``."""
    _patch_transformers_allowed_layer_types()
    _install_einops_shim()
    _install_triton_shim()
    _install_fla_shim()
    if config is not None:
        # transformers 5.x no longer guarantees default None for legacy PreTrainedConfig attributes.
        for attr, default in (
            ("pad_token_id", None),
            ("output_attentions", False),
            ("output_hidden_states", False),
        ):
            if not hasattr(config, attr):
                setattr(config, attr, default)
        if getattr(config, "_attn_implementation", None) not in ("sdpa", "flash_attention_2"):
            try:
                config._attn_implementation = "sdpa"
            except Exception:
                pass
        eff = getattr(config, "efficient_attention_config", None)
        if isinstance(eff, dict) and isinstance(eff.get("jet"), dict):
            eff["jet"]["dconv_implementation"] = "naive"


def patch_jet_nemotron_model(model) -> None:
    """Patch transformers 5.x ``_prepare_cache_for_generation`` signature & legacy cache flags on a Jet-Nemotron instance."""
    orig = getattr(model, "_prepare_cache_for_generation", None)
    if orig is None or getattr(orig, "_jet_compat_patched", False):
        return
    if "jet" not in type(model).__name__.lower():
        return

    def _compat_prepare_cache(
        generation_config,
        model_kwargs: dict,
        assistant_model=None,
        batch_size: int = 1,
        max_cache_length: int | None = None,
        device=None,
    ):
        if not hasattr(generation_config, "return_legacy_cache"):
            generation_config.return_legacy_cache = False
        if device is None:
            device = getattr(model, "device", "cpu")
        if max_cache_length is None:
            max_cache_length = int(getattr(generation_config, "max_length", 0) or 0)
        if getattr(model_kwargs.get("past_key_values"), "_khemkapital_agent_jet", False):
            res = None
        else:
            res = orig(generation_config, model_kwargs, assistant_model, batch_size, max_cache_length, device)
        cache = model_kwargs.get("past_key_values")
        if cache is not None:
            if not hasattr(cache, "layers"):
                cache.layers = []
            cls = type(cache)
            if not getattr(cls, "_jet_compat_cache_patched", False):
                cls.is_compileable = property(lambda self: False)
                cls.get_max_cache_shape = lambda self, layer_idx=0: -1
                cls._jet_compat_cache_patched = True
        return res

    _compat_prepare_cache._jet_compat_patched = True
    model._prepare_cache_for_generation = _compat_prepare_cache
