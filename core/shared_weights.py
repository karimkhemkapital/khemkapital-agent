"""Partage d'un stockage NF4 compacté unique entre deux graphes CUDA alternés sur petit GPU.

Chemin:
    cli.py:_build_stack() -> SharedWeights.for_pair() -> residency.shared_weights
        -> RoleEngine (bind au chargement, activate à l'alternance LLM_1 <-> LLM_2, release au déchargement)

Contrats:
    - Inactif si ``deficit <= 0`` (les grandes cartes gardent les deux jeux complets sans swap).
    - ``activate(role)`` synchronise le GPU avant toute recopie asynchrone pour éviter les courses multi-flux.
    - Les vues NF4 pointent dans ``self.storage`` aligné sur 256 octets; les poids non partagés restent résidents.

Math:
    - deficit = sum(sizes_nf4) + sum(default_min_kv * kv_bpt) + max(margin_bytes) - usable_vram_free.
    - size = min(deficit, min(sizes_nf4)) si deficit > 0, sinon désactivé.
    - Alignement mémoire des tranches: offset' = (end + 255) & ~255.
"""
import threading


class SharedWeights:
    def __init__(self, size):
        self.size = size
        self.lock = threading.RLock()
        self.storage = None
        self.sources = {}
        self.current = None

    @classmethod
    def for_pair(cls, table, dtype, cache_dir, budget):
        from core.engine import _cached_nf4_files

        from core.runtime import compute_role_context_budget

        sizes = []
        for spec in table.values():
            if not spec.tied_embed_nf4:
                return None
            entry = _cached_nf4_files(spec.model_path or spec.model_id, dtype, cache_dir,
                                      spec.tied_embed_nf4, spec.ffn_keep_ratio)
            if entry is None:
                return None
            sizes.append(entry[0].stat().st_size)
        # Leave room for the two caches and temporary activations. Larger GPUs
        # keep both complete sets of weights and never enter the swap path.
        snap = budget.snapshot()
        free = budget.usable_vram_free(snap)
        kv = sum(s.default_min_kv_tokens * s.kv_bytes_per_token_est for s in table.values())
        margin = max(compute_role_context_budget(s, snap, budget=budget)["margin_bytes"]
                     for s in table.values())
        deficit = sum(sizes) + kv + margin - free
        if deficit <= 0:
            return None
        # Share the full smaller packed weight pool when coexisting on tight VRAM
        # so both alternating CUDA graphs retain maximum KV growth headroom.
        return cls(min(sizes))

    def credit(self, role):
        return self.size if self.storage is not None else 0

    def bind(self, role, tensors, device):
        import torch

        if self.storage is None:
            packed = sum(t.numel() for name, t in tensors.items()
                         if name.endswith(".__qweight__") and t.dtype == torch.uint8)
            self.size = min(self.size, packed)
            self.storage = torch.empty(self.size, dtype=torch.uint8, device=device)
        views, copies = {}, []
        offset = 0
        for name in sorted(tensors, key=lambda n: ".mlp." not in n):
            src = tensors[name]
            if not name.endswith(".__qweight__") or src.dtype != torch.uint8:
                continue
            end = offset + src.numel()
            if end > self.size:
                continue
            dst = self.storage[offset:end].view_as(src)
            views[name.removesuffix(".__qweight__")] = dst
            copies.append((dst, src))
            offset = (end + 255) & ~255
        self.sources[role] = copies
        self.current = None
        self.activate(role)
        return views

    def activate(self, role):
        if self.current == role or role not in self.sources:
            return
        import torch

        # A different worker may have queued the preceding role on another stream.
        torch.cuda.synchronize(self.storage.device)
        self.current = None
        for dst, src in self.sources[role]:
            dst.copy_(src, non_blocking=True)
        torch.cuda.current_stream(self.storage.device).synchronize()
        self.current = role

    def release(self, role):
        self.sources.pop(role, None)
        if self.current == role:
            self.current = None
        if not self.sources:
            self.storage = None
