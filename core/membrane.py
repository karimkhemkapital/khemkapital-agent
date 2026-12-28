"""Membrane probabiliste de Zurek (einselection, pointeurs partagés, pont latent et stockage Obsidian).

Chemin:
    RoleEngine / TextHarness / Agent / Council -> ZurekPointerMembrane
        <- Feedback.publish() -> apply_feedback() -> checks_r_plus/ | errors_r_minus/ | conflicts_sigma/ | runtime_feedback/
        -> role_uncertainty(role) -> NeuronAttentionController.prepare_budget(unc)
        -> allocation_hint(role) -> ResidencyManager.role_context_budget(role)
        -> render_for_role() / retrieve_janus() -> prompts Agent & Council

Contrats:
    - Les brouillons non vérifiés restent privés dans ``_drafts[role]``; seuls les pointeurs promus/vérifiés entrent dans ``_pointers``.
    - Chaque fiche ``feedback-*.md`` porte ``feedback_sha = SHA256(data)`` vérifié au rechargement sans SQLite.
    - La lecture des fiches de contrôle est séparée de la recherche sémantique Janus (F+ / Sigma / F-).
    - Cache d'embeddings ``ByteLRUCache`` borné par la RAM libre et réajusté tous les 64 défauts de cache.

Math:
    - Entropie normalisée des logits: H_norm = -sum(p_i * log(p_i)) / log(max(2, |V|)), var = max(1e-4, H_norm^2).
    - Fusion gaussienne scalaire (inverse de variance): w = 1/var, var' = 1/(w1+w2), mu' = (w1*mu1 + w2*mu2)/(w1+w2).
    - Divergence KL gaussienne 1D: KL(N1||N2) = log(s2/s1) + (s1^2 + (mu1-mu2)^2)/(2*s2^2) - 1/2.
    - Incertitude par rôle: u(r) = (base_var + sum(w_pol)) / (1 + n_sig), avec w(R-)=1.0, w(Sigma)=0.75, w(R+ vérifié)=0.05.
    - Tolérance numérique: rel_err = |exact - claimed| / max(1e-12, |exact|) <= rel_tol (ou ``ulp_tolerance`` si rel_tol=None).
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol


def _gaussian_kl_1d(mu_p: float, var_p: float, mu_q: float, var_q: float) -> float:
    """Closed-form KL(N(mu_p, var_p) || N(mu_q, var_q))."""
    vp = max(float(var_p), 1e-8)
    vq = max(float(var_q), 1e-8)
    return 0.5 * (math.log(vq / vp) + (vp + (mu_p - mu_q) ** 2) / vq - 1.0)


def gaussian_kl(
    mu_p: list[float] | tuple[float, ...],
    var_p: list[float] | tuple[float, ...] | float,
    mu_q: list[float] | tuple[float, ...],
    var_q: list[float] | tuple[float, ...] | float,
) -> float:
    """Exact diagonal-Gaussian KL divergence (works for scalars or latent vectors)."""
    if len(mu_p) != len(mu_q):
        raise ValueError(f"Latent dimension mismatch: {len(mu_p)} vs {len(mu_q)}")
    if not mu_p:
        return 0.0
    if isinstance(var_p, (int, float)):
        vp_seq = [float(var_p)] * len(mu_p)
    else:
        vp_seq = [float(v) for v in var_p]
    if isinstance(var_q, (int, float)):
        vq_seq = [float(var_q)] * len(mu_q)
    else:
        vq_seq = [float(v) for v in var_q]
    return sum(_gaussian_kl_1d(mp, vp, mq, vq) for mp, vp, mq, vq in zip(mu_p, vp_seq, mu_q, vq_seq)) / len(mu_p)


def fuse_gaussian_scalar(mu_a: float, var_a: float, mu_b: float, var_b: float) -> tuple[float, float]:
    """Inverse-variance (precision-weighted) Bayesian fusion of two scalar Gaussians."""
    prec_a = 1.0 / max(float(var_a), 1e-8)
    prec_b = 1.0 / max(float(var_b), 1e-8)
    var_new = 1.0 / (prec_a + prec_b)
    mu_new = var_new * (mu_a * prec_a + mu_b * prec_b)
    return mu_new, var_new


def fuse_gaussian_vectors(
    mu_a: list[float],
    var_a: list[float],
    mu_b: list[float],
    var_b: list[float],
) -> tuple[list[float], list[float]]:
    """Element-wise inverse-variance fusion for diagonal-Gaussian latent vectors."""
    if not (len(mu_a) == len(var_a) == len(mu_b) == len(var_b)):
        raise ValueError("Gaussian vector lengths must match for fusion")
    out_mu: list[float] = []
    out_var: list[float] = []
    for ma, va, mb, vb in zip(mu_a, var_a, mu_b, var_b):
        mn, vn = fuse_gaussian_scalar(ma, va, mb, vb)
        out_mu.append(mn)
        out_var.append(vn)
    return out_mu, out_var


def logit_entropy_variance(probs: list[float]) -> tuple[float, float]:
    """Compute normalized Shannon entropy ``[0, 1]`` and variance proxy ``sigma^2`` from a probability vector."""
    if hasattr(probs, "numel"):
        import torch
        probs = probs.detach().float().reshape(-1)
        if not probs.numel():
            return 1.0, 1.0
        h = -torch.special.xlogy(probs, probs).sum().item()
        norm = max(0., min(1., h / math.log(max(2, probs.numel()))))
        return norm, max(1e-4, norm ** 2)
    if not probs:
        return 1.0, 1.0
    eps = 1e-12
    h = -sum(p * math.log(max(p, eps)) for p in probs if p > 0.0)
    h_max = math.log(len(probs)) if len(probs) > 1 else 1.0
    norm_h = max(0.0, min(1.0, h / h_max)) if h_max > 0 else 0.0
    # Variance proxy smoothly maps entropy into positive uncertainty scale [1e-4, 1.0].
    var = max(1e-4, norm_h ** 2)
    return norm_h, var


class LatentMembraneAdapter(Protocol):
    """Optional learned cross-model interface mapping model hidden states <-> shared latent membrane."""

    def write(self, hidden_state) -> tuple[list[float], list[float]]:
        """Project a model-native hidden state into membrane ``(mean, variance)``."""
        ...

    def read(self, mean: list[float], variance: list[float]):
        """Project a membrane belief ``(mean, variance)`` back into model-native conditioning tensors."""
        ...


@dataclass(frozen=True)
class MembranePolicy:
    """Einselection criteria controlling which updates become shared pointer states."""

    max_variance_for_pointer: float = 0.35
    min_stability_for_pointer: float = 0.55
    stagnation_kl_threshold: float = 1e-3
    stagnation_min_variance: float = 0.25
    stagnation_streak: int = 2
    max_slots: int | None = None          # None = no artificial slot limit
    max_render_chars: int | None = None   # None = no artificial truncation
    # Janus bi-metric + throat corridor Sigma + Vlasov-Poisson retrieval parameters
    janus_chi: float = 1.0                # coupling chi between field source T^(+/-) and graph curvature G^(+/-)
    janus_throat_alpha: float = 0.5       # Schwarzschild minimal throat radius alpha = R_s (R = (r^3 + alpha^3)^(1/3) >= alpha)
    janus_critical_ratio: float = 8.0 / 9.0  # physical criticality Rs/R0 = 8/9 where central pressure diverges -> Souriau inversion via Sigma
    janus_throat_band: float = 0.20       # half-width around the critical boundary forming corridor Sigma
    janus_r0: float = 1.5                 # Vlasov-Poisson characteristic length r0 for transverse contraction
    janus_cross_weight: float = 0.5       # strength of cross-sheet coupling T_tilde^(+/-) across corridor Sigma

    def to_dict(self) -> dict:
        return {
            "max_variance_for_pointer": self.max_variance_for_pointer,
            "min_stability_for_pointer": self.min_stability_for_pointer,
            "stagnation_kl_threshold": self.stagnation_kl_threshold,
            "stagnation_min_variance": self.stagnation_min_variance,
            "stagnation_streak": self.stagnation_streak,
            "max_slots": self.max_slots,
            "max_render_chars": self.max_render_chars,
            "janus_chi": self.janus_chi,
            "janus_throat_alpha": self.janus_throat_alpha,
            "janus_critical_ratio": self.janus_critical_ratio,
            "janus_throat_band": self.janus_throat_band,
            "janus_r0": self.janus_r0,
            "janus_cross_weight": self.janus_cross_weight,
        }


@dataclass
class PointerState:
    """A single belief record in the shared membrane (either promoted pointer or private draft)."""

    slot_id: str
    kind: str                             # e.g. "goal" | "fact" | "equation" | "code" | "verification" | "error"
    content: str
    source_role: str
    variance: float = 0.5                 # scalar overall uncertainty (lower = more reliable)
    stability: float = 0.5                # [0, 1] einselection score
    verified: bool = False
    mean_vec: list[float] | None = None   # optional continuous latent mean vector mu
    var_vec: list[float] | None = None    # optional per-dim latent variance sigma^2
    kl_drift: float = 0.0                 # KL divergence vs previous belief in this slot
    stagnation_hits: int = 0
    update_count: int = 1
    epoch: int = 0
    promoted: bool = False
    updated_at: float = field(default_factory=time.time)
    # Janus two-sheet + corridor Sigma metadata
    sector: str = "+"                     # "+" (F+ attractive) | "sigma" (corridor Sigma) | "-" (F- repulsive)
    mass_sign: float = 1.0                # +1.0 on F+, 0.0 on Sigma, -1.0 on F- (Souriau T inversion)
    links: tuple[str, ...] = ()           # positive [[wiki-links]] on same sheet
    conflicts: tuple[str, ...] = ()       # cross-sheet links T_tilde across corridor Sigma
    inverted_from: str | None = None      # prior sector if note crossed corridor Sigma

    @property
    def confidence(self) -> float:
        """Inverse-uncertainty score in ``(0, 1]``."""
        return 1.0 / (1.0 + max(0.0, float(self.variance)))

    def to_dict(self) -> dict:
        return {
            "slot_id": self.slot_id,
            "kind": self.kind,
            "content": self.content,
            "source_role": self.source_role,
            "variance": round(self.variance, 6),
            "stability": round(self.stability, 6),
            "verified": self.verified,
            "mean_vec": self.mean_vec,
            "var_vec": self.var_vec,
            "kl_drift": round(self.kl_drift, 6),
            "stagnation_hits": self.stagnation_hits,
            "update_count": self.update_count,
            "epoch": self.epoch,
            "promoted": self.promoted,
            "updated_at": self.updated_at,
            "sector": self.sector,
            "mass_sign": self.mass_sign,
            "links": list(self.links),
            "conflicts": list(self.conflicts),
            "inverted_from": self.inverted_from,
        }

    @classmethod
    def from_dict(cls, data: dict) -> PointerState:
        return cls(
            slot_id=str(data["slot_id"]),
            kind=str(data["kind"]),
            content=str(data["content"]),
            source_role=str(data["source_role"]),
            variance=float(data.get("variance", 0.5)),
            stability=float(data.get("stability", 0.5)),
            verified=bool(data.get("verified", False)),
            mean_vec=data.get("mean_vec"),
            var_vec=data.get("var_vec"),
            kl_drift=float(data.get("kl_drift", 0.0)),
            stagnation_hits=int(data.get("stagnation_hits", 0)),
            update_count=int(data.get("update_count", 1)),
            epoch=int(data.get("epoch", 0)),
            promoted=bool(data.get("promoted", False)),
            updated_at=float(data.get("updated_at", time.time())),
            sector=str(data.get("sector", "+")),
            mass_sign=float(data.get("mass_sign", 1.0)),
            links=tuple(str(x) for x in data.get("links", ())),
            conflicts=tuple(str(x) for x in data.get("conflicts", ())),
            inverted_from=(str(data["inverted_from"]) if data.get("inverted_from") else None),
        )


@dataclass(frozen=True)
class ProposalOutcome:
    slot_id: str
    promoted: bool
    stagnating: bool
    kl_drift: float
    variance: float
    stability: float
    epoch: int
    verified: bool = False
    detail: str = ""


@dataclass
class RoleCacheMeta:
    """Metadata describing one role's private native KV cache (distinct geometry per model)."""

    role: str
    kv_tokens: int = 0
    capacity: int = 0
    prefix_digest: str = ""
    last_epoch: int = 0

    def to_dict(self) -> dict:
        return {
            "role": self.role,
            "kv_tokens": self.kv_tokens,
            "capacity": self.capacity,
            "prefix_digest": self.prefix_digest,
            "last_epoch": self.last_epoch,
        }


def _slugify_note(text: str) -> str:
    import re

    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", (text or "").strip())
    cleaned = re.sub(r"\s+", "_", cleaned).strip("._")
    return cleaned or "note"


def _parse_frontmatter(raw: str) -> tuple[dict[str, object], str]:
    """Minimal zero-dependency YAML frontmatter parser for Obsidian ``.md`` notes."""
    if not raw.startswith("---"):
        return {}, raw
    parts = raw.split("---", 2)
    if len(parts) < 3:
        return {}, raw
    fm_block, body = parts[1], parts[2].lstrip("\r\n")
    meta: dict[str, object] = {}
    cur_list_key: str | None = None
    for line in fm_block.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("- ") and cur_list_key is not None:
            lst = meta.setdefault(cur_list_key, [])
            if isinstance(lst, list):
                lst.append(s[2:].strip().strip('"').strip("'"))
            continue
        cur_list_key = None
        if ":" not in s:
            continue
        k, v = s.split(":", 1)
        k = k.strip()
        v = v.strip()
        if not v:
            meta[k] = []
            cur_list_key = k
            continue
        lv = v.lower()
        if lv == "true":
            meta[k] = True
        elif lv == "false":
            meta[k] = False
        elif (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
            meta[k] = v[1:-1]
        else:
            try:
                meta[k] = int(v) if "." not in v and "e" not in v.lower() else float(v)
            except ValueError:
                meta[k] = v
    return meta, body


_KIND_FOLDERS = {
    "equation": "equations",
    "code": "code",
    "fact": "facts",
    "goal": "goals",
    "verification": "verifications",
    "error": "errors",
    "corridor": "corridor",
}


_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "are", "was", "were",
        "les", "des", "une", "pour", "dans", "par", "sur", "avec", "est", "sont", "pas", "plus",
        "qui", "que", "aux", "ces", "cette", "mon", "ton", "son", "not", "you", "your",
    }
)


def _tokenize_field(text: str) -> list[str]:
    import re
    import unicodedata

    folded = unicodedata.normalize("NFKD", text or "").encode("ascii", "ignore").decode("ascii").lower()
    toks = re.findall(r"[a-z0-9]+", folded)
    return [t for t in toks if t not in _STOPWORDS and (len(t) >= 2 or t.isalnum())]


def _extract_wiki_links(body: str) -> tuple[str, ...]:
    import re

    return tuple(dict.fromkeys(m.strip() for m in re.findall(r"\[\[([^\]|]+)(?:\|[^\]]*)?\]\]", body or "") if m.strip()))


# Compact zero-dependency bilingual FR/EN concept groups for semantic Janus retrieval.
# Users can additionally plug any dense local embedding backend via membrane.set_embedding_fn().
_CONCEPT_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"vitesse", "speed", "velocity", "rapide", "fast"}),
    frozenset({"liberation", "libération", "escape", "evasion", "évasion", "echappement", "échappement"}),
    frozenset({"orbite", "orbit", "orbital", "orbitale", "satellite", "apogee", "perigee", "hohmann", "trajectoire", "trajectory"}),
    frozenset({"gravite", "gravité", "gravity", "gravitation", "schwarzschild", "masse", "mass", "terre", "earth"}),
    frozenset({"code", "python", "script", "fonction", "function", "def", "programme", "program", "impl", "implement", "module", "classe", "class"}),
    frozenset({"fichier", "file", "dossier", "folder", "directory", "path", "chemin", "ecrire", "écrire", "write", "lire", "read"}),
    frozenset({"erreur", "error", "bug", "panne", "echec", "échec", "fail", "failure", "crash", "exception", "corriger", "fix"}),
    frozenset({"test", "tester", "verifier", "vérifier", "verify", "verification", "vérification", "preuve", "proof", "assert", "pytest"}),
    frozenset({"memoire", "mémoire", "memory", "note", "notes", "obsidian", "coffre", "vault", "souvenir", "recall", "janus"}),
    frozenset({"math", "maths", "mathematique", "mathématique", "equation", "équation", "formule", "formula", "calcul", "compute", "derive"}),
    frozenset({"finance", "trading", "quant", "quantitatif", "quantitative", "marche", "marché", "market", "prix", "price", "risque", "risk", "rendement", "return", "sharpe", "portefeuille", "portfolio", "volatilite", "volatilité", "volatility"}),
    frozenset({"recherche", "search", "web", "internet", "source", "sources", "article", "documentation", "doc", "resume", "résumé", "summary", "synthese", "synthèse"}),
    frozenset({"cuisine", "cook", "cooking", "recette", "recipe", "pates", "pâtes", "pasta", "sauce", "tomate", "tomato", "repas", "meal"}),
)
_TOKEN_TO_CONCEPT: dict[str, int] = {}
for _cg_idx, _cg in enumerate(_CONCEPT_GROUPS):
    for _tok in _cg:
        _TOKEN_TO_CONCEPT[_tok] = _cg_idx


def _char_ngrams(tokens: list[str], n: int = 3) -> dict[str, float]:
    counts: dict[str, float] = {}
    for t in tokens:
        if len(t) < n:
            continue
        for i in range(len(t) - n + 1):
            g = t[i : i + n]
            counts[g] = counts.get(g, 0.0) + 1.0
    return counts


def _dict_cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b[k] for k, v in a.items() if k in b)
    if dot <= 0.0:
        return 0.0
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / max(1e-12, na * nb)


def _vec_cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / max(1e-12, na * nb)


def _semantic_similarity(q_toks: list[str], n_toks: list[str]) -> float:
    """Zero-dependency hybrid lexical + bilingual concept + char-3gram cosine similarity."""
    q_set = set(q_toks)
    n_set = set(n_toks)
    if not q_set or not n_set:
        return 0.0
    # 1. Exact token cosine.
    tok_sim = len(q_set & n_set) / math.sqrt(len(q_set) * len(n_set))
    # 2. Bilingual FR/EN concept-group cosine.
    q_concepts = {_TOKEN_TO_CONCEPT[t] for t in q_set if t in _TOKEN_TO_CONCEPT}
    n_concepts = {_TOKEN_TO_CONCEPT[t] for t in n_set if t in _TOKEN_TO_CONCEPT}
    concept_sim = (
        len(q_concepts & n_concepts) / math.sqrt(len(q_concepts) * len(n_concepts))
        if (q_concepts and n_concepts)
        else 0.0
    )
    # 3. Morphological char-3gram cosine (handles inflections/prefixes; gated strictly at >= 0.22 to prevent noise leakage).
    ng_raw = _dict_cosine(_char_ngrams(q_toks, 3), _char_ngrams(n_toks, 3))
    ng_sim = ng_raw if ng_raw >= 0.22 else 0.0
    best = max(tok_sim, 0.85 * concept_sim, 0.70 * ng_sim)
    return min(1.0, best)


def local_dense_embedder(dim: int = 256) -> Callable[[str], list[float]]:
    """Zero-download, 100% local deterministic dense semantic embedder (word + FR/EN concept + char-ngram projection)."""
    from hashlib import blake2b

    d = max(32, int(dim))

    def _embed(text: str) -> list[float]:
        vec = [0.0] * d
        toks = _tokenize_field(text)
        if not toks:
            return vec
        feats: list[tuple[str, float]] = []
        seen_concepts: set[str] = set()
        for t in toks:
            feats.append((f"w:{t}", 1.5))
            if len(t) >= 4:
                for i in range(len(t) - 2):
                    feats.append((f"c3:{t[i:i+3]}", 0.35))
            for g_idx, grp in enumerate(_CONCEPT_GROUPS):
                if t in grp and f"g:{g_idx}" not in seen_concepts:
                    seen_concepts.add(f"g:{g_idx}")
                    feats.append((f"g:{g_idx}", 2.2))
        for feat, w in feats:
            digest = blake2b(feat.encode("utf-8"), digest_size=8).digest()
            slot = int.from_bytes(digest[:4], "little") % d
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[slot] += sign * w
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 1e-8:
            vec = [v / norm for v in vec]
        return vec

    return _embed


class ZurekPointerMembrane:
    """Thread-safe probabilistic membrane connecting heterogeneous LLM roles via pointer states.

    Optionally backed by a local Obsidian Markdown vault (``vault_dir``): promoted verified ``[V]``
    pointers are persisted as ``.md`` notes with YAML frontmatter and ``[[wiki-links]]`` while
    unverified drafts stay strictly in RAM.
    """

    def __init__(
        self,
        policy: MembranePolicy | None = None,
        *,
        vault_dir: str | Path | None = None,
        embedding_fn: Callable[[str], list[float]] | None = None,
        use_default_embedder: bool = True,
    ):
        self.policy = policy or MembranePolicy()
        self._lock = threading.RLock()
        self._epoch = 0
        self._pointers: dict[str, PointerState] = {}
        self._drafts: dict[str, dict[str, PointerState]] = {}   # role -> slot_id -> latest draft
        self._signals = {}
        self._runtime_feedback = {}
        self._runtime_created = {}
        self._neuron_budgets: dict[str, dict] = {}
        self._role_caches: dict[str, RoleCacheMeta] = {}
        self._adapters: dict[str, LatentMembraneAdapter] = {}
        self._embedding_fn: Callable[[str], list[float]] | None = None
        from core.alloc import ByteLRUCache
        try:
            from core.runtime import probe_ram
            _, _free_ram = probe_ram()
            _lru_bytes = max(8 * 1024 * 1024, min(128 * 1024 * 1024, int(_free_ram) // 128))
        except Exception:
            _lru_bytes = 16 * 1024 * 1024
        self._embed_cache = ByteLRUCache(max_bytes=_lru_bytes)
        self._embed_misses = 0
        self.set_embedding_fn(
            embedding_fn if embedding_fn is not None else (local_dense_embedder(256) if use_default_embedder else None)
        )
        self.vault_dir: Path | None = None
        if vault_dir is not None:
            self.attach_vault(vault_dir, load_existing=True)

    def set_embedding_fn(self, fn: Callable[[str], list[float]] | None) -> None:
        """Plug an optional dense local embedding function ``(text) -> list[float]`` into Janus retrieval."""
        with self._lock:
            self._embedding_fn = fn
            self._embed_cache.clear()

    def _embed_cached(self, text: str) -> list[float] | None:
        fn = self._embedding_fn
        if fn is None:
            return None
        key = hashlib.sha256((text or "").encode("utf-8", errors="replace")).hexdigest()
        cached = self._embed_cache.get(key)
        if cached is not None:
            return cached
        self._embed_misses += 1
        if (self._embed_misses & 63) == 0:
            try:
                from core.runtime import probe_ram
                _, free_ram = probe_ram()
                self._embed_cache.set_max_bytes(max(8 * 1024 * 1024, min(128 * 1024 * 1024, int(free_ram) // 128)))
            except Exception:
                pass
        try:
            vec = [float(x) for x in fn(text)]
        except Exception:
            return None
        self._embed_cache.put(key, vec, max(64, len(vec) * 8 + len(key)))
        return vec

    def attach_vault(self, vault_dir: str | Path, *, load_existing: bool = True) -> Path:
        """Bind a local Obsidian vault directory (creates minimal ``.obsidian/app.json`` if absent)."""
        root = Path(vault_dir)
        obs_cfg = root / ".obsidian"
        obs_cfg.mkdir(parents=True, exist_ok=True)
        app_json = obs_cfg / "app.json"
        if not app_json.exists():
            app_json.write_text("{}", encoding="utf-8")
        with self._lock:
            self.vault_dir = root
        if load_existing:
            self.load_from_vault()
        return root

    def _note_path_for(self, slot_id: str, kind: str, sector: str = "+") -> Path:
        assert self.vault_dir is not None
        if sector == "sigma":
            folder = "corridor"
        elif sector == "-":
            folder = "errors"
        else:
            folder = _KIND_FOLDERS.get(str(kind).lower(), "notes")
        target_dir = self.vault_dir / folder
        target_dir.mkdir(parents=True, exist_ok=True)
        return target_dir / f"{_slugify_note(slot_id)}.md"

    def _classify_sector(
        self,
        *,
        variance: float,
        verified: bool,
        stagnating: bool,
        kind: str,
        conflicts: tuple[str, ...],
        prev: PointerState | None,
    ) -> tuple[str, float, str | None]:
        """Classify a belief onto Janus sheet F+ ('+'), corridor Sigma ('sigma'), or sheet F- ('-').

        Models Schwarzschild physical criticality Rs/R0 = 8/9: when normalized variance pressure
        reaches 8/9 (or a claim is an error / stagnating), it does NOT vanish into a singularity —
        it undergoes Souriau inversion across the throat corridor Sigma onto F- (mass_sign = -1).
        """
        crit_max_var = max(1e-6, self.policy.max_variance_for_pointer / max(1e-6, self.policy.janus_critical_ratio))
        crit_ratio = float(variance) / crit_max_var
        if str(kind).lower() == "error" or stagnating:
            new_sector, new_mass = "-", -1.0
        elif verified and not conflicts:
            new_sector, new_mass = "+", 1.0
        elif crit_ratio >= self.policy.janus_critical_ratio:
            new_sector, new_mass = "-", -1.0
        elif conflicts or crit_ratio >= max(0.0, self.policy.janus_critical_ratio - self.policy.janus_throat_band):
            new_sector, new_mass = "sigma", 0.0
        elif variance <= self.policy.max_variance_for_pointer:
            new_sector, new_mass = "+", 1.0
        else:
            new_sector, new_mass = "sigma", 0.0

        inverted_from = None
        if prev is not None and prev.sector != new_sector:
            inverted_from = prev.sector
        return new_sector, new_mass, inverted_from

    def _write_pointer_note(self, state: PointerState, *, links: tuple[str, ...] = (), extra_tags: tuple[str, ...] = ()) -> Path:
        note_path = self._note_path_for(state.slot_id, state.kind, sector=state.sector)
        # Clean up previous location if the note crossed the corridor Sigma between folders.
        if self.vault_dir is not None:
            slug = f"{_slugify_note(state.slot_id)}.md"
            for old_folder in ("equations", "code", "facts", "goals", "verifications", "errors", "corridor", "notes"):
                old_p = self.vault_dir / old_folder / slug
                if old_p.exists() and old_p.resolve() != note_path.resolve():
                    try:
                        old_p.unlink()
                    except Exception:
                        pass
        merged_links = tuple(dict.fromkeys([*state.links, *links]))
        sector_tag = "sector/plus" if state.sector == "+" else ("sector/sigma" if state.sector == "sigma" else "sector/minus")
        tags = ["khemkapital_agent", f"role/{state.source_role.lower()}", f"kind/{state.kind.lower()}", sector_tag]
        if state.verified:
            tags.append("verified")
        for t in extra_tags:
            if t and t not in tags:
                tags.append(t)
        esc_slot = state.slot_id.replace('"', '\\"')
        lines = [
            "---",
            f'slot_id: "{esc_slot}"',
            f'kind: "{state.kind}"',
            f'source_role: "{state.source_role}"',
            f'sector: "{state.sector}"',
            f"mass_sign: {state.mass_sign:.1f}",
            f"variance: {state.variance:.6f}",
            f"stability: {state.stability:.6f}",
            f"verified: {'true' if state.verified else 'false'}",
            f"epoch: {state.epoch}",
        ]
        if state.inverted_from:
            lines.append(f'inverted_from: "{state.inverted_from}"')
        if state.conflicts:
            lines.append("conflicts:")
            for c in state.conflicts:
                lines.append(f'  - "{c}"')
        lines.append("tags:")
        lines.extend(f"  - {t}" for t in tags)
        lines.extend(["---", "", f"# {state.slot_id}", "", state.content.strip(), ""])
        if merged_links:
            lines.append("## Links")
            for lk in merged_links:
                lines.append(f"- [[{_slugify_note(lk)}]]")
            lines.append("")
        note_path.write_text("\n".join(lines), encoding="utf-8")
        return note_path

    def load_from_vault(self) -> int:
        """Load verified F+ pointers AND F-/Sigma notes from the attached Obsidian vault."""
        if self.vault_dir is None or not self.vault_dir.exists():
            return 0
        loaded = 0
        with self._lock:
            from core.feedback import digest
            for folder in ("checks_r_plus", "errors_r_minus", "conflicts_sigma", "runtime_feedback"):
                for note in (self.vault_dir / folder).glob("feedback-*.md"):
                    try:
                        text = note.read_text(encoding="utf8")
                        data = json.loads(text.splitlines()[-1])
                        if f"feedback_sha: {digest(data)}" not in text.splitlines()[:6]:
                            continue
                        if data["polarity"] not in ("R+", "R-", "Sigma"):
                            continue
                        if not all(isinstance(data.get(k), str) for k in ("role","source","target","scope","event")):
                            continue
                        if data["source"] == "runtime":
                            if not isinstance(data.get("facts"), dict):
                                continue
                        elif not all(isinstance(data.get(k), str) for k in ("id","symptom","avoid_rule")):
                            continue
                        if not isinstance(data.get("created"), int):
                            continue
                        self.apply_feedback(data, persist=False)
                        loaded += 1
                    except (OSError, UnicodeError, ValueError, TypeError, KeyError, IndexError):
                        continue
            for md in (self.vault_dir / "errors_r_minus").glob("*.md"):
                if md.name.startswith("feedback-"):
                    continue
                meta, body = _parse_frontmatter(md.read_text(encoding="utf8", errors="replace"))
                slot = str(meta.get("slot_id") or md.stem)
                msg = next((l[11:] for l in body.splitlines() if l.startswith("- Symptom: ")), "")
                rule = next((l[9:] for l in body.splitlines() if l.startswith("- Avoid: ")), "")
                self._drafts.setdefault("R_MINUS", {})[slot] = PointerState(
                    slot_id=slot, kind="error", content=msg + (" AVOID: " + rule if rule else ""),
                    source_role=str(meta.get("source", "legacy")), variance=0.95, sector="-",
                    epoch=int(meta.get("epoch", 0)), mass_sign=-1.0)
                loaded += 1
            for md in sorted(self.vault_dir.rglob("*.md")):
                if ".obsidian" in md.parts or "errors_r_minus" in md.parts or md.name.startswith("feedback-"):
                    continue
                raw = md.read_text(encoding="utf-8", errors="replace")
                meta, body = _parse_frontmatter(raw)
                slot_id = str(meta.get("slot_id") or "").strip()
                if not slot_id:
                    continue
                sector = str(meta.get("sector") or ("-" if "errors" in md.parts else ("sigma" if "corridor" in md.parts else "+")))
                verified = bool(meta.get("verified", False))
                if not verified and sector == "+":
                    continue
                text = body.strip()
                header = f"# {slot_id}"
                if text.startswith(header):
                    text = text[len(header):].strip()
                if "\n## Links\n" in text:
                    text = text.split("\n## Links\n", 1)[0].strip()
                links = _extract_wiki_links(body)
                conflicts_raw = meta.get("conflicts")
                conflicts = tuple(str(x) for x in conflicts_raw) if isinstance(conflicts_raw, list) else ()
                mass_sign = float(meta.get("mass_sign", 1.0 if sector == "+" else (0.0 if sector == "sigma" else -1.0)))
                ep = int(meta.get("epoch", 0) or 0)
                self._epoch = max(self._epoch, ep)
                st = PointerState(
                    slot_id=slot_id,
                    kind=str(meta.get("kind", "fact")),
                    content=text,
                    source_role=str(meta.get("source_role", "USER")),
                    variance=max(1e-6, float(meta.get("variance", 0.05) or 0.05)),
                    stability=float(meta.get("stability", 0.95) or 0.95),
                    verified=verified,
                    epoch=ep,
                    promoted=(sector == "+" and verified),
                    updated_at=md.stat().st_mtime,
                    sector=sector,
                    mass_sign=mass_sign,
                    links=links,
                    conflicts=conflicts,
                    inverted_from=(str(meta["inverted_from"]) if meta.get("inverted_from") else None),
                )
                if sector == "+":
                    self._pointers[slot_id] = st
                else:
                    self._drafts.setdefault(st.source_role, {})[slot_id] = st
                loaded += 1
        return loaded

    def retrieve_janus(
        self,
        query: str,
        *,
        role: str | None = None,
        limit: int | None = None,
        tags: tuple[str, ...] | None = None,
        chi: float | None = None,
    ) -> dict[str, list[dict]]:
        """Bi-metric Janus + corridor Sigma + Vlasov-Poisson retrieval across memory & Obsidian vault.

        Models:
        - Non-singular Schwarzschild auxiliary radius: R = (r^3 + alpha^3)^(1/3) >= alpha.
        - Two coupled sheets F+ (attractive, bound) and F- (repulsive, hyperbolic) linked through
          the throat corridor Sigma via cross-sheet conflict terms T_tilde^(+/-).
        - Vlasov-Poisson ellipsoid weighting: isotropic near query center, radial-only contraction
          (1 + r^2/r0^2)^(-1/2) on peripheral off-axis notes.
        """
        eff_chi = float(self.policy.janus_chi if chi is None else chi)
        alpha = max(1e-4, float(self.policy.janus_throat_alpha))
        r0 = max(1e-4, float(self.policy.janus_r0))
        cw = float(self.policy.janus_cross_weight)
        q_toks = _tokenize_field(query)
        q_set = set(q_toks)
        req_tags = {t.lower().lstrip("#") for t in (tags or ())}

        # Gather unified node catalog (Obsidian vault notes + in-memory pointers/drafts).
        nodes: dict[str, dict] = {}
        with self._lock:
            for p in self._pointers.values():
                slug = _slugify_note(p.slot_id).lower()
                nodes[slug] = {
                    "key": slug,
                    "path": "",
                    "title": p.slot_id,
                    "slot_id": p.slot_id,
                    "kind": p.kind,
                    "source_role": p.source_role,
                    "sector": p.sector,
                    "mass_sign": p.mass_sign,
                    "variance": p.variance,
                    "stability": p.stability,
                    "verified": p.verified,
                    "tags": {f"role/{p.source_role.lower()}", f"kind/{p.kind.lower()}"},
                    "links": set(_slugify_note(l).lower() for l in p.links),
                    "conflicts": set(_slugify_note(c).lower() for c in p.conflicts),
                    "content": p.content,
                    "inverted_from": p.inverted_from,
                }

        if self.vault_dir is not None and self.vault_dir.exists():
            for md in sorted(self.vault_dir.rglob("*.md")):
                if ".obsidian" in md.parts or "errors_r_minus" in md.parts or md.name.startswith("feedback-"):
                    continue
                raw = md.read_text(encoding="utf-8", errors="replace")
                meta, body = _parse_frontmatter(raw)
                slot_id = str(meta.get("slot_id") or md.stem)
                slug = _slugify_note(slot_id).lower()
                note_tags = {str(t).lower().lstrip("#") for t in (meta.get("tags") if isinstance(meta.get("tags"), list) else [])}
                sector = str(meta.get("sector") or ("-" if "errors" in md.parts else ("sigma" if "corridor" in md.parts else "+")))
                conflicts_raw = meta.get("conflicts")
                cset = {_slugify_note(str(x)).lower() for x in conflicts_raw} if isinstance(conflicts_raw, list) else set()
                lset = {_slugify_note(x).lower() for x in _extract_wiki_links(body)}
                nodes[slug] = {
                    "key": slug,
                    "path": str(md.relative_to(self.vault_dir)),
                    "title": md.stem,
                    "slot_id": slot_id,
                    "kind": str(meta.get("kind") or "note"),
                    "source_role": str(meta.get("source_role") or "USER"),
                    "sector": sector,
                    "mass_sign": float(meta.get("mass_sign", 1.0 if sector == "+" else (0.0 if sector == "sigma" else -1.0))),
                    "variance": max(1e-6, float(meta.get("variance", 0.25) or 0.25)),
                    "stability": float(meta.get("stability", 0.5) or 0.5),
                    "verified": bool(meta.get("verified", False)),
                    "tags": note_tags,
                    "links": lset,
                    "conflicts": cset,
                    "content": body.strip(),
                    "inverted_from": (str(meta["inverted_from"]) if meta.get("inverted_from") else None),
                }

        # Build symmetric conflict adjacency (cross-term T_tilde across corridor Sigma).
        conflict_adj: dict[str, set[str]] = {k: set(v["conflicts"]) for k, v in nodes.items()}
        for k, v in nodes.items():
            for c in v["conflicts"]:
                conflict_adj.setdefault(c, set()).add(k)

        # Pass 1: radial distance r, non-singular Schwarzschild R, Vlasov weight, and raw sources T^(+/-).
        q_vec = self._embed_cached(query) if q_set else None
        raw_t_plus: dict[str, float] = {}
        raw_t_minus: dict[str, float] = {}
        geom: dict[str, dict] = {}
        for k, n in nodes.items():
            import re as _re

            # Strip markdown headings, ## Links section and [[wiki-links]] before body semantic matching
            # so bridge notes stay cleanly in corridor Sigma instead of matching on slug prefixes/link names.
            raw_body = (n["content"] or "").split("\n## Links", 1)[0]
            body_lines = [ln for ln in raw_body.splitlines() if not ln.lstrip().startswith("#")]
            clean_body = _re.sub(r"\[\[[^\]]*\]\]", " ", "\n".join(body_lines))
            full_text = f"{n['title']} {n['slot_id']} {' '.join(n['tags'])} {clean_body}"
            full_toks = _tokenize_field(full_text)
            body_toks = _tokenize_field(clean_body)
            if q_set:
                f_set = set(full_toks)
                tok_sim = len(q_set & f_set) / math.sqrt(len(q_set) * max(1, len(f_set)))
                sem_sim = _semantic_similarity(q_toks, body_toks)
                sim = max(tok_sim, sem_sim)
                if q_vec is not None:
                    n_vec = self._embed_cached(full_text)
                    if n_vec is not None:
                        emb_sim = max(0.0, _vec_cosine(q_vec, n_vec))
                        sim = max(sim, emb_sim) if emb_sim >= 0.32 else sim
                r_dist = max(0.0, 1.0 - sim)
                radial_align = sim
            else:
                sim = 1.0 / (1.0 + n["variance"])
                r_dist = n["variance"]
                radial_align = 1.0

            # Schwarzschild auxiliary radius (strictly >= alpha, zero singularity as r -> 0).
            big_r = (r_dist ** 3 + alpha ** 3) ** (1.0 / 3.0)
            # Weyl isotropic coordinate proxy rho >= m/2 for F+, = m/2 on Sigma, < m/2 for F-.
            m_half = alpha / 2.0
            if n["sector"] == "+":
                rho = m_half + max(0.01, sim)
            elif n["sector"] == "sigma":
                rho = m_half
            else:
                rho = max(0.01, m_half / (1.0 + max(0.01, sim)))

            # Vlasov-Poisson velocity ellipsoid factor: isotropic at center, transverse contraction far out.
            transverse_factor = 1.0 / math.sqrt(1.0 + (r_dist / r0) ** 2)
            vlasov_w = radial_align + (1.0 - radial_align) * transverse_factor

            # Sector-signed source energy-momentum T^(+) and T^(-) scaled by 1/R and stability/variance.
            field_strength = (sim / big_r) * vlasov_w
            if role and n["source_role"].upper() == role.upper():
                field_strength *= 1.15
            if n["sector"] == "+":
                raw_t_plus[k] = field_strength * (1.2 if n["verified"] else 0.8) / (1.0 + n["variance"])
                raw_t_minus[k] = 0.0
            elif n["sector"] == "-":
                raw_t_plus[k] = 0.0
                raw_t_minus[k] = field_strength * (1.0 + n["variance"])
            else:
                # Corridor Sigma contributes partially to both until resolved.
                raw_t_plus[k] = 0.4 * field_strength
                raw_t_minus[k] = 0.4 * field_strength

            geom[k] = {"sim": sim, "r": r_dist, "R": big_r, "rho": rho, "vlasov_w": vlasov_w}

        # Pass 2: coupled Janus equations with graph curvature G^(+/-) and cross-sheet term T_tilde^(+/-) via Sigma.
        attracted: list[dict] = []
        corridor: list[dict] = []
        repelled: list[dict] = []
        matched_keys = {k for k, g in geom.items() if g["sim"] > 0.0}
        for k, n in nodes.items():
            if req_tags and not req_tags.issubset(n["tags"]):
                continue
            # Only verified notes live in Obsidian; Janus sorts them relative to the query:
            # - F+ (attracted): directly relevant to the query
            # - Sigma (corridor): bridge/boundary notes (linked to a matching note or in Sigma)
            # - F- (repelled): off-topic notes (kept out of the LLM prompt)
            linked_to_match = bool(n["links"] & matched_keys)
            is_off_topic = bool(q_set) and geom[k]["sim"] <= 0.0 and not linked_to_match
            if is_off_topic:
                repelled.append({
                    "path": n["path"],
                    "title": n["title"],
                    "slot_id": n["slot_id"],
                    "kind": n["kind"],
                    "source_role": n["source_role"],
                    "sector": "-",
                    "mass_sign": -1.0,
                    "verified": n["verified"],
                    "tags": sorted(n["tags"]),
                    "inverted_from": n["inverted_from"],
                    "R": round(geom[k]["R"], 4),
                    "rho": round(geom[k]["rho"], 4),
                    "vlasov_weight": round(geom[k]["vlasov_w"], 4),
                    "s_plus": 0.0,
                    "s_minus": round(eff_chi * (1.0 / geom[k]["R"]), 4),
                    "cross_term": 0.0,
                    "score": round(-eff_chi * (1.0 / geom[k]["R"]), 4),
                    "preview": n["content"][:240],
                    "content": n["content"],
                })
                continue
            # Same-sheet curvature G^(+/-) from [[wiki-links]]
            g_plus = sum(raw_t_plus.get(lk, 0.0) for lk in n["links"]) * 0.35
            g_minus = sum(raw_t_minus.get(lk, 0.0) for lk in n["links"]) * 0.35
            # Cross-sheet coupling T_tilde^(+/-) transmitted across corridor Sigma (conflicts)
            cross_minus = sum(raw_t_minus.get(ck, 0.0) for ck in conflict_adj.get(k, ())) * cw
            cross_plus = sum(raw_t_plus.get(ck, 0.0) for ck in conflict_adj.get(k, ())) * cw

            # Coupled field equations:
            #   G^(+) = chi * (T^(+) + T_tilde^(-)_repulsion)
            #   G^(-) = chi * (T^(-) + T_tilde^(+)_conflict)
            s_plus = g_plus + eff_chi * raw_t_plus[k]
            s_minus = g_minus + eff_chi * (raw_t_minus[k] + cross_minus)
            if n["sector"] == "-":
                s_minus += eff_chi * cross_plus * 0.25
            net = s_plus - s_minus

            entry = {
                "path": n["path"],
                "title": n["title"],
                "slot_id": n["slot_id"],
                "kind": n["kind"],
                "source_role": n["source_role"],
                "sector": n["sector"],
                "mass_sign": n["mass_sign"],
                "verified": n["verified"],
                "tags": sorted(n["tags"]),
                "inverted_from": n["inverted_from"],
                "R": round(geom[k]["R"], 4),
                "rho": round(geom[k]["rho"], 4),
                "vlasov_weight": round(geom[k]["vlasov_w"], 4),
                "s_plus": round(s_plus, 4),
                "s_minus": round(s_minus, 4),
                "cross_term": round(cross_minus, 4),
                "score": round(net, 4),
                "preview": n["content"][:240],
                "content": n["content"],
            }
            if n["sector"] == "sigma" or (bool(q_set) and geom[k]["sim"] <= 0.0 and linked_to_match):
                corridor.append(entry)
            elif n["sector"] == "-" or net < 0.0:
                repelled.append(entry)
            elif net > 0.0 or not q_set:
                attracted.append(entry)

        # Keep every match available. Use Otsu only to order the two relevance bands.
        from core.alloc import otsu_threshold
        split = otsu_threshold([h["score"] for h in attracted]) if attracted else 0.0
        for hit in attracted:
            hit["high_relevance"] = hit["score"] >= split
        attracted.sort(key=lambda h: (not h["verified"], not h["high_relevance"], -h["score"], h["title"]))
        corridor.sort(key=lambda h: (-abs(h["score"]), h["title"]))
        repelled.sort(key=lambda h: (h["score"], h["title"]))
        if limit is not None and int(limit) > 0:
            lim = int(limit)
            attracted = attracted[:lim]
            corridor = corridor[:lim]
            repelled = repelled[:lim]
        return {"attracted": attracted, "corridor": corridor, "repelled": repelled}

    def search_vault(
        self,
        query: str,
        *,
        limit: int | None = None,
        tags: tuple[str, ...] | None = None,
        include_corridor: bool = False,
        include_repelled: bool = False,
        role: str | None = None,
    ) -> list[dict]:
        """Search Obsidian notes using Janus bi-metric + corridor Sigma + Vlasov-Poisson scoring."""
        res = self.retrieve_janus(query, role=role, limit=limit, tags=tags)
        out = list(res["attracted"])
        if include_corridor:
            out.extend(res["corridor"])
        if include_repelled:
            out.extend(res["repelled"])
        return out[: int(limit)] if limit is not None and int(limit) > 0 else out

    def read_vault_note(self, name_or_slot: str) -> str:
        """Read one Obsidian note by relative path, stem title, or ``slot_id``."""
        if self.vault_dir is None or not self.vault_dir.exists():
            raise FileNotFoundError("No Obsidian vault attached")
        cand = (self.vault_dir / name_or_slot)
        if cand.is_file():
            return cand.read_text(encoding="utf-8", errors="replace")
        slug = _slugify_note(name_or_slot).lower()
        for md in sorted(self.vault_dir.rglob("*.md")):
            if ".obsidian" in md.parts:
                continue
            if md.stem.lower() == slug or md.stem.lower() == name_or_slot.lower():
                return md.read_text(encoding="utf-8", errors="replace")
            raw = md.read_text(encoding="utf-8", errors="replace")
            meta, _ = _parse_frontmatter(raw)
            if str(meta.get("slot_id") or "").lower() == name_or_slot.lower():
                return raw
        raise FileNotFoundError(f"Vault note not found: {name_or_slot}")

    def retract_pointer(self, slot_id: str) -> bool:
        """Remove a falsified/invalidated pointer from active memory and the Obsidian vault."""
        target = str(slot_id)
        removed = False
        with self._lock:
            if target in self._pointers:
                del self._pointers[target]
                removed = True
            for role_drafts in self._drafts.values():
                if target in role_drafts:
                    del role_drafts[target]
                    removed = True
            if self.vault_dir is not None and self.vault_dir.exists():
                slug = f"{_slugify_note(target)}.md"
                for folder in ("equations", "code", "facts", "goals", "verifications", "errors", "corridor", "notes"):
                    cand = self.vault_dir / folder / slug
                    if cand.exists():
                        try:
                            cand.unlink()
                            removed = True
                        except Exception:
                            pass
        return removed

    def write_vault_note(
        self,
        title: str,
        content: str,
        *,
        kind: str = "fact",
        source_role: str = "USER",
        tags: tuple[str, ...] = (),
        links: tuple[str, ...] = (),
        conflicts: tuple[str, ...] = (),
        verified: bool = True,
    ) -> Path:
        """Create/update a strictly verified Markdown note in the Obsidian vault."""
        if self.vault_dir is None:
            raise FileNotFoundError("No Obsidian vault attached")
        if not verified or str(kind).lower() == "error":
            raise ValueError("Only verified true notes may be stored in the Obsidian vault")
        out = self.propose(
            role=source_role,
            slot_id=title,
            kind=kind,
            content=content,
            variance=0.04,
            verified=True,
            links=links,
            conflicts=conflicts,
        )
        state = self.get_pointer(title) if out.promoted else None
        if state is None:
            raise ValueError(f"Note rejected by einselection gate: {title}")
        return self._write_pointer_note(state, links=links, extra_tags=tags)

    def record_error_r_minus(
        self,
        slot_id: str,
        *,
        source: str,
        target: str,
        symptom: str,
        avoid_rule: str = "",
    ) -> Path | None:
        """Persist an ``R-`` error strictly inside ``vault/errors_r_minus/`` (isolated from verified ``[V]`` notes)."""
        with self._lock:
            self._epoch += 1
            ep = self._epoch
            msg = " ".join(str(symptom or "").split())
            rule = " ".join(str(avoid_rule or "").split())
            st = PointerState(
                slot_id=str(slot_id),
                kind="error",
                content=(f"{msg}\nAVOID: {rule}" if rule else msg),
                source_role=str(source).upper(),
                variance=0.95,
                stability=0.1,
                verified=False,
                epoch=ep,
                promoted=False,
                updated_at=time.time(),
                sector="-",
                mass_sign=-1.0,
            )
            self._drafts.setdefault("R_MINUS", {})[str(slot_id)] = st
            if self.vault_dir is None:
                return None
            err_dir = self.vault_dir / "errors_r_minus"
            err_dir.mkdir(parents=True, exist_ok=True)
            fp = err_dir / f"{_slugify_note(slot_id)}.md"
            lines = [
                "---",
                f'slot_id: "{slot_id}"',
                'kind: "error"',
                f'source: "{source}"',
                f'target: "{str(target).replace(chr(34), chr(39))}"',
                'sector: "-"',
                "verified: false",
                f"epoch: {ep}",
                "---",
                "",
                f"# R- {slot_id}",
                f"- Source: `{source}`",
                f"- Target: `{target}`",
                f"- Symptom: {msg}",
            ]
            if rule:
                lines.append(f"- Avoid: {rule}")
            fp.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return fp

    def list_r_minus_notes(self, *, limit: int | None = None) -> list[str]:
        """Return compact lines describing persisted ``R-`` error records (for ``TurnContext`` & ``Council``)."""
        with self._lock:
            items = sorted(
                self._drafts.get("R_MINUS", {}).values(),
                key=lambda s: s.epoch,
                reverse=True,
            )
            selected = items[:limit] if limit is not None else items
            out = [f"[{s.source_role}] {s.slot_id}: {s.content.replace(chr(10), ' | ')}" for s in selected]
            from core.feedback import scope
            out.extend(f"[{d['role']} {d['source']}] {d['target']}: {d['symptom']} {d['avoid_rule']}"
                       for k, d in self._signals.items() if k[0] == scope() and d["polarity"] == "R-")
            if not out and self.vault_dir is not None:
                err_dir = self.vault_dir / "errors_r_minus"
                if err_dir.exists():
                    files = sorted((f for f in err_dir.glob("*.md") if not f.name.startswith("feedback-")), key=lambda p: p.stat().st_mtime, reverse=True)
                    sel_files = files[:limit] if limit is not None else files
                    for fp in sel_files:
                        raw = fp.read_text(encoding="utf-8", errors="replace")
                        _, body = _parse_frontmatter(raw)
                        sym = next((ln[11:].strip() for ln in body.splitlines() if ln.startswith("- Symptom: ")), fp.stem)
                        out.append(f"{fp.stem}: {sym}")
            return out[:limit]

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    def register_adapter(self, role: str, adapter: LatentMembraneAdapter) -> None:
        with self._lock:
            self._adapters[str(role)] = adapter

    def record_role_cache(self, role: str, *, kv_tokens: int, capacity: int, prefix_digest: str = "") -> None:
        with self._lock:
            self._role_caches[str(role)] = RoleCacheMeta(
                role=str(role),
                kv_tokens=int(kv_tokens),
                capacity=int(capacity),
                prefix_digest=str(prefix_digest),
                last_epoch=self._epoch,
            )

    def _compute_stability(self, variance: float, verified: bool, kl_drift: float, prev: PointerState | None) -> float:
        base = 1.0 / (1.0 + max(0.0, variance))
        if verified:
            base = max(base, 0.92)
        if prev is not None and kl_drift < 0.05 and variance <= self.policy.max_variance_for_pointer:
            base = min(1.0, base + 0.12)
        return max(0.0, min(1.0, base))

    def propose(
        self,
        *,
        role: str,
        slot_id: str,
        kind: str,
        content: str,
        variance: float,
        verified: bool = False,
        mean_vec: list[float] | None = None,
        var_vec: list[float] | None = None,
        links: tuple[str, ...] = (),
        conflicts: tuple[str, ...] = (),
        persist_vault: bool = True,
    ) -> ProposalOutcome:
        """Propose an update from ``role``. Promoted to shared pointers only if einselection accepts it."""
        role = str(role)
        slot_id = str(slot_id)
        variance = max(1e-6, float(variance))

        with self._lock:
            self._epoch += 1
            ep = self._epoch

            role_drafts = self._drafts.setdefault(role, {})
            prev_draft = role_drafts.get(slot_id)
            prev_ptr = self._pointers.get(slot_id)
            prev = prev_draft or prev_ptr

            # Compute KL drift against prior belief in this slot (scalar fallback when no latent vector).
            kl_drift = 0.0
            if prev is not None:
                if (
                    mean_vec is not None
                    and var_vec is not None
                    and prev.mean_vec is not None
                    and prev.var_vec is not None
                    and len(mean_vec) == len(prev.mean_vec)
                ):
                    kl_drift = gaussian_kl(mean_vec, var_vec, prev.mean_vec, prev.var_vec)
                else:
                    # Content-aware scalar shift: identical text yields mu_delta=0; changed text adds shift.
                    mu_prev = 0.0
                    mu_cur = 0.0 if content == prev.content else 1.0
                    kl_drift = _gaussian_kl_1d(mu_cur, variance, mu_prev, prev.variance)

            stagnation_hits = 0
            if (
                prev is not None
                and kl_drift <= self.policy.stagnation_kl_threshold
                and variance >= self.policy.stagnation_min_variance
            ):
                stagnation_hits = prev.stagnation_hits + 1
            stagnating = stagnation_hits >= self.policy.stagnation_streak

            stability = self._compute_stability(variance, verified, kl_drift, prev)
            sector, mass_sign, inverted_from = self._classify_sector(
                variance=variance,
                verified=bool(verified),
                stagnating=stagnating,
                kind=str(kind),
                conflicts=tuple(str(c) for c in conflicts),
                prev=prev,
            )
            state = PointerState(
                slot_id=slot_id,
                kind=str(kind),
                content=str(content),
                source_role=role,
                variance=variance,
                stability=stability,
                verified=bool(verified),
                mean_vec=list(mean_vec) if mean_vec is not None else None,
                var_vec=list(var_vec) if var_vec is not None else None,
                kl_drift=kl_drift,
                stagnation_hits=stagnation_hits,
                update_count=(prev.update_count + 1 if prev is not None else 1),
                epoch=ep,
                promoted=False,
                updated_at=time.time(),
                sector=sector,
                mass_sign=mass_sign,
                links=tuple(str(l) for l in links),
                conflicts=tuple(str(c) for c in conflicts),
                inverted_from=inverted_from,
            )
            role_drafts[slot_id] = state

            # Einselection gate: promote only verified/stable F+ pointer states (never F- or unresolved Sigma).
            passes_gate = (sector == "+") and (
                verified
                or (
                    variance <= self.policy.max_variance_for_pointer
                    and stability >= self.policy.min_stability_for_pointer
                    and not stagnating
                )
            )
            promoted = False
            if passes_gate:
                if prev_ptr is not None and (
                    prev_ptr.mean_vec is not None
                    and prev_ptr.var_vec is not None
                    and mean_vec is not None
                    and var_vec is not None
                    and len(prev_ptr.mean_vec) == len(mean_vec)
                ):
                    fused_mu, fused_var = fuse_gaussian_vectors(prev_ptr.mean_vec, prev_ptr.var_vec, mean_vec, var_vec)
                    # Content follows whichever belief had strictly lower variance (or verified status).
                    keep_new = verified or (variance <= prev_ptr.variance)
                    state = PointerState(
                        slot_id=slot_id,
                        kind=str(kind) if keep_new else prev_ptr.kind,
                        content=str(content) if keep_new else prev_ptr.content,
                        source_role=role if keep_new else prev_ptr.source_role,
                        variance=(sum(fused_var) / len(fused_var)),
                        stability=max(stability, prev_ptr.stability),
                        verified=bool(verified or prev_ptr.verified),
                        mean_vec=fused_mu,
                        var_vec=fused_var,
                        kl_drift=kl_drift,
                        stagnation_hits=0,
                        update_count=prev_ptr.update_count + 1,
                        epoch=ep,
                        promoted=True,
                        updated_at=time.time(),
                    )
                elif prev_ptr is not None and prev_ptr.verified and not verified and variance > prev_ptr.variance:
                    # Do not let an unverified, higher-variance guess overwrite a verified pointer state.
                    promoted = False
                    return ProposalOutcome(
                        slot_id=slot_id,
                        promoted=False,
                        stagnating=stagnating,
                        kl_drift=kl_drift,
                        variance=variance,
                        stability=stability,
                        epoch=ep,
                    )
                else:
                    if prev_ptr is not None and prev_ptr.content == content:
                        # Reinforcing the exact same claim reduces variance via Bayesian fusion.
                        _, fused_v = fuse_gaussian_scalar(0.0, prev_ptr.variance, 0.0, variance)
                        state.variance = fused_v
                        state.stability = min(1.0, max(stability, prev_ptr.stability) + 0.05)
                    state.promoted = True
                self._pointers[slot_id] = state
                promoted = True
                # Persist verified F+ pointer states into the attached Obsidian vault.
                if persist_vault and self.vault_dir is not None and state.verified:
                    try:
                        self._write_pointer_note(state, links=links)
                    except Exception:
                        pass

                # Only trim if caller explicitly configured a finite max_slots policy.
                if self.policy.max_slots is not None and len(self._pointers) > self.policy.max_slots:
                    drop_key = min(
                        self._pointers.keys(),
                        key=lambda k: (self._pointers[k].verified, self._pointers[k].stability, self._pointers[k].epoch),
                    )
                    del self._pointers[drop_key]

            return ProposalOutcome(
                slot_id=slot_id,
                promoted=promoted,
                verified=verified,
                stagnating=stagnating,
                kl_drift=kl_drift,
                variance=state.variance,
                stability=state.stability,
                epoch=ep,
            )

    def propose_from_hidden(
        self,
        *,
        role: str,
        slot_id: str,
        kind: str,
        content: str,
        hidden_state,
        verified: bool = False,
        logit_variance: float | None = None,
    ) -> ProposalOutcome:
        """Write into the membrane via a registered ``LatentMembraneAdapter`` for ``role``."""
        with self._lock:
            adapter = self._adapters.get(str(role))
        if adapter is None:
            raise KeyError(f"No LatentMembraneAdapter registered for role {role!r}")
        mean_vec, var_vec = adapter.write(hidden_state)
        if logit_variance is not None:
            var_vec = [max(float(v), float(logit_variance)) for v in var_vec]
        agg_var = sum(max(1e-6, float(v)) for v in var_vec) / max(1, len(var_vec))
        return self.propose(
            role=role,
            slot_id=slot_id,
            kind=kind,
            content=content,
            variance=agg_var,
            verified=verified,
            mean_vec=mean_vec,
            var_vec=var_vec,
        )

    def read_latent_for_role(self, role: str, slot_id: str):
        """Read a promoted pointer state back through ``role``'s native latent adapter."""
        with self._lock:
            adapter = self._adapters.get(str(role))
            ptr = self._pointers.get(str(slot_id))
        if adapter is None:
            raise KeyError(f"No LatentMembraneAdapter registered for role {role!r}")
        if ptr is None or ptr.mean_vec is None or ptr.var_vec is None:
            return None
        return adapter.read(ptr.mean_vec, ptr.var_vec)

    def get_pointer(self, slot_id: str) -> PointerState | None:
        with self._lock:
            return self._pointers.get(str(slot_id))

    def list_pointers(self, *, kinds: tuple[str, ...] | None = None) -> list[PointerState]:
        with self._lock:
            items = list(self._pointers.values())
        if kinds is not None:
            allowed = set(kinds)
            items = [p for p in items if p.kind in allowed]
        items.sort(key=lambda p: (not p.verified, -p.stability, p.epoch))
        return items

    def apply_feedback(self, data, *, persist=True):
        from core.feedback import digest
        role, source, pol = data["role"], data["source"], data["polarity"]
        key = (data["scope"], role, source, data["target"])
        with self._lock:
            if source == "runtime":
                if self._runtime_created.get(role, 0) > data.get("created", 0):
                    return
                self._runtime_created[role] = data.get("created", 0)
                self._runtime_feedback[role] = data["facts"]
                key = ("runtime", role)
            else:
                if self._signals.get(key, {}).get("created", 0) > data.get("created", 0):
                    return
                self._signals[key] = data
            if not persist or self.vault_dir is None:
                return
            folder = {"R-": "errors_r_minus", "R+": "checks_r_plus", "Sigma": "conflicts_sigma"}[pol]
            if source == "runtime":
                folder = "runtime_feedback"
            identity = key if source == "runtime" else [key, data["id"]]
            path = self.vault_dir / folder / ("feedback-" + digest(identity) + ".md")
            path.parent.mkdir(exist_ok=True, parents=True)
            body = json.dumps(data, ensure_ascii=False, sort_keys=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(f"---\nfeedback_id: {data['event']}\nfeedback_sha: {digest(data)}\npolarity: {pol}\n---\n"
                           f"# {pol} · {role}\n\n    {body}\n", encoding="utf8")
            tmp.replace(path)

    def allocation_hint(self, role):
        with self._lock:
            return dict(self._runtime_feedback.get(role, {}))

    def feedback_for_role(self, role):
        from core.feedback import scope
        active = scope()
        with self._lock:
            return [d for (sid, owner, _, _), d in self._signals.items()
                    if sid == active and owner in ("", role)]

    def role_uncertainty(self, role: str) -> float:
        """Combine shared beliefs with this peer's drafts, counting each slot once."""
        with self._lock:
            drafts = self._drafts.get(str(role), {})
            shared = [p.variance for sid, p in self._pointers.items() if sid not in drafts]
            shared.extend(p.variance for p in drafts.values())
            base = sum(shared) / len(shared) if shared else 0.5
            signals = [d for d in self.feedback_for_role(role)
                       if d["source"] != "evaluator" and
                       (d["polarity"] != "R+" or d.get("proof_sha"))]
            if not signals:
                return base
            # Corrections affect only the matching mission and peer.
            values = {"R-": 1.0, "Sigma": 0.75, "R+": 0.05}
            return (base + sum(values[d["polarity"]] for d in signals)) / (1 + len(signals))

    def record_neuron_budget(self, role: str, uncertainty: float, budget: dict, captured: bool) -> None:
        with self._lock:
            self._neuron_budgets[str(role)] = dict(budget, uncertainty=uncertainty, captured=captured)

    def release_role(self, role: str) -> None:
        with self._lock:
            self._role_caches.pop(str(role), None)
            self._neuron_budgets.pop(str(role), None)

    def global_uncertainty(self) -> float:
        """Aggregate membrane uncertainty sigma^2 used by ``NeuronAttentionRouter`` to size FFN clusters."""
        with self._lock:
            if not self._pointers:
                return 0.5
            vals = [p.variance for p in self._pointers.values()]
        return sum(vals) / len(vals)

    def is_stagnating(self, slot_id: str | None = None, *, role: str | None = None) -> bool:
        with self._lock:
            if slot_id is None:
                if role is not None:
                    return any(
                        d.stagnation_hits >= self.policy.stagnation_streak
                        for d in self._drafts.get(str(role), {}).values()
                    )
                return any(
                    d.stagnation_hits >= self.policy.stagnation_streak
                    for drafts in self._drafts.values()
                    for d in drafts.values()
                )
            if role is not None:
                d = self._drafts.get(str(role), {}).get(str(slot_id))
                return bool(d is not None and d.stagnation_hits >= self.policy.stagnation_streak)
            for drafts in self._drafts.values():
                d = drafts.get(str(slot_id))
                if d is not None and d.stagnation_hits >= self.policy.stagnation_streak:
                    return True
            return False

    def render_for_role(self, role, *, kinds=None, query=None, limit=None):
        text = self._render_notes(role, kinds=kinds, query=query, limit=limit)
        rows = self.feedback_for_role(role)
        if not rows or kinds is not None:
            return text
        # Use only labels and digests for recalled records, never replay raw tool output.
        from collections import Counter
        actions = {"numeric": "recompute arithmetic", "step": "verify the revised step",
                   "logic": "check premises", "tool": "check arguments and result",
                   "council": "compare independent evidence", "terminal": "rerun failing test",
                   "membrane": "resolve competing claims"}
        totals = Counter((d["polarity"], actions.get(d["source"], "review evidence"))
                         for d in rows if d["polarity"] != "R+")
        hints = [f"[{pol}] {action} ({count})" for (pol, action), count in sorted(totals.items())]
        if not hints:
            return text
        return "\n".join([text, "[I180 checks]", *hints]).strip()

    def _render_notes(
        self,
        role: str,
        *,
        kinds: tuple[str, ...] | None = None,
        query: str | None = None,
        limit: int | None = None,
    ) -> str:
        """Render promoted pointer states (and optional Janus-filtered corridor cues) for any role."""
        if query:
            jres = self.retrieve_janus(query, role=role)
            allowed = set(kinds) if kinds is not None else None
            all_plus = [e for e in jres["attracted"] if allowed is None or e["kind"] in allowed]
            all_sigma = [e for e in jres["corridor"] if allowed is None or e["kind"] in allowed]
            minus_items = [e for e in jres["repelled"] if allowed is None or e["kind"] in allowed]
            if not (all_plus or all_sigma):
                return ""
            if limit is not None and int(limit) > 0:
                lim = int(limit)
                plus_items = all_plus[:lim]
                sigma_items = all_sigma[: max(1, lim // 2)]
                omitted = (len(all_plus) - len(plus_items)) + (len(all_sigma) - len(sigma_items))
            else:
                plus_items = all_plus
                sigma_items = all_sigma
                omitted = 0
            lines = [
                f"[MEMBRANE epoch={self.epoch} "
                f"relevant_notes={len(plus_items)}/{len(all_plus)} (F+={len(plus_items)}/{len(all_plus)}) "
                f"bridge_notes={len(sigma_items)}/{len(all_sigma)} (Sigma={len(sigma_items)}/{len(all_sigma)}) "
                f"unrelated_excluded={len(minus_items)} (F-={len(minus_items)})]"
            ]
            for e in plus_items:
                flag = "V" if e["verified"] else "S"
                lines.append(
                    f"- [{flag} {e['kind']} src={e['source_role']}] {e['slot_id']}: {e['content']}"
                )
            for e in sigma_items:
                lines.append(f"- [SIGMA {e['kind']} src={e['source_role']}] {e['slot_id']}: {e['preview']}")
            if omitted > 0:
                lines.append(f"- (+{omitted} more matching notes available via vault_search)")
            text = "\n".join(lines)
            max_chars = self.policy.max_render_chars
            return text[:max_chars] if (max_chars is not None and max_chars > 0 and len(text) > max_chars) else text

        all_pointers = self.list_pointers(kinds=kinds)
        if not all_pointers:
            return ""
        if limit is not None and int(limit) > 0:
            pointers = all_pointers[: int(limit)]
            omitted = len(all_pointers) - len(pointers)
        else:
            pointers = all_pointers
            omitted = 0
        lines = [f"[MEMBRANE epoch={self.epoch} pointers={len(pointers)}/{len(all_pointers)}]"]
        for p in pointers:
            flag = "V" if p.verified else "S"
            lines.append(
                f"- [{flag} {p.kind} conf={p.confidence:.2f} src={p.source_role}] {p.slot_id}: {p.content}"
            )
        if omitted > 0:
            lines.append(f"- (+{omitted} more verified pointers available via vault_search)")
        text = "\n".join(lines)
        max_chars = self.policy.max_render_chars
        if max_chars is not None and max_chars > 0 and len(text) > max_chars:
            return text[:max_chars]
        return text

    def verify_and_propose(
        self,
        *,
        role: str,
        slot_id: str,
        kind: str,
        content: str,
        verifier=None,
        variance_on_pass: float = 0.04,
        variance_on_fail: float = 0.80,
        mean_vec: list[float] | None = None,
        var_vec: list[float] | None = None,
    ) -> ProposalOutcome:
        """Run a deterministic ``verifier(content)`` before promoting to shared pointer states.

        ``verifier`` may return ``bool`` or ``(bool, detail)``. If omitted or if it raises,
        the claim is strictly marked unverified so einselection refuses noisy drafts.
        """
        verified = False
        detail = ""
        if verifier is not None:
            try:
                res = verifier(content)
                if isinstance(res, tuple) and len(res) == 2:
                    verified = bool(res[0])
                    detail = str(res[1])
                else:
                    verified = bool(res)
            except Exception as exc:
                verified = False
                detail = f"verifier error ({type(exc).__name__}): {exc}"
        final_content = f"{content}\n[verifier: {detail}]" if (detail and not verified) else content
        from dataclasses import replace
        result = self.propose(
            role=role,
            slot_id=slot_id,
            kind=kind,
            content=final_content,
            variance=(variance_on_pass if verified else variance_on_fail),
            verified=verified,
            mean_vec=mean_vec,
            var_vec=var_vec,
        )

        return replace(result, detail=detail)

    def snapshot(self) -> dict:
        """Full JSON-serializable membrane state for HTTP API/CLI inspection."""
        with self._lock:
            pointers = [p.to_dict() for p in self.list_pointers()]
            return {**self.stats(), "pointers_detail": pointers}

    def stats(self) -> dict:
        with self._lock:
            draft_count = sum(len(d) for d in self._drafts.values())
            stagnating = [
                f"{r}:{sid}"
                for r, d in self._drafts.items()
                for sid, st in d.items()
                if st.stagnation_hits >= self.policy.stagnation_streak
            ]
            return {
                "epoch": self._epoch,
                "pointers": len(self._pointers),
                "verified_pointers": sum(1 for p in self._pointers.values() if p.verified),
                "drafts": draft_count,
                "global_uncertainty": round(
                    sum(p.variance for p in self._pointers.values()) / len(self._pointers)
                    if self._pointers
                    else 0.5,
                    6,
                ),
                "stagnating_drafts": stagnating,
                "runtime_feedback": dict(self._runtime_feedback),
                "feedback_targets": len(self._signals),
                "neuron_budgets": {k: dict(v) for k, v in self._neuron_budgets.items()},
                "role_caches": {k: v.to_dict() for k, v in self._role_caches.items()},
                "vault_dir": (str(self.vault_dir) if self.vault_dir is not None else None),
                "vault_notes": (
                    sum(1 for p in self.vault_dir.rglob("*.md") if ".obsidian" not in p.parts)
                    if (self.vault_dir is not None and self.vault_dir.exists())
                    else 0
                ),
            }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            payload = {
                "schema": "zurek_membrane_v1",
                "epoch": self._epoch,
                "policy": self.policy.to_dict(),
                "pointers": [p.to_dict() for p in self._pointers.values()],
                "neuron_budgets": {k: dict(v) for k, v in self._neuron_budgets.items()},
                "role_caches": {k: v.to_dict() for k, v in self._role_caches.items()},
            }
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> ZurekPointerMembrane:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw.get("schema") != "zurek_membrane_v1":
            raise ValueError(f"Unsupported membrane schema: {raw.get('schema')}")
        pol = MembranePolicy(**raw.get("policy", {}))
        mem = cls(policy=pol)
        mem._epoch = int(raw.get("epoch", 0))
        for item in raw.get("pointers", []):
            p = PointerState.from_dict(item)
            mem._pointers[p.slot_id] = p
        for k, v in raw.get("role_caches", {}).items():
            mem._role_caches[k] = RoleCacheMeta(**v)
        return mem


class LinearGaussianAdapter:
    """Lightweight trainable PyTorch adapter mapping a role's hidden state <-> shared Gaussian membrane.

    Bridges heterogeneous ``d_model`` geometries into one shared latent space ``d_z``.
    Note: weights are randomly initialized until trained/aligned on paired cross-model examples.
    """

    def __init__(self, d_model: int, d_z: int, *, seed: int | None = None):
        import torch
        import torch.nn as nn

        self.d_model = int(d_model)
        self.d_z = int(d_z)
        if seed is not None:
            g = torch.Generator().manual_seed(int(seed))
            self.to_mu = nn.Linear(self.d_model, self.d_z)
            self.to_logvar = nn.Linear(self.d_model, self.d_z)
            self.from_z = nn.Linear(self.d_z, self.d_model)
            with torch.no_grad():
                for lin in (self.to_mu, self.to_logvar, self.from_z):
                    lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * (1.0 / max(1, lin.in_features) ** 0.5))
                    lin.bias.zero_()
        else:
            self.to_mu = nn.Linear(self.d_model, self.d_z)
            self.to_logvar = nn.Linear(self.d_model, self.d_z)
            self.from_z = nn.Linear(self.d_z, self.d_model)

    def write(self, hidden_state) -> tuple[list[float], list[float]]:
        import torch
        import torch.nn.functional as F

        with torch.no_grad():
            h = hidden_state.detach().float()
            if h.ndim > 1:
                h = h.reshape(-1, h.shape[-1]).mean(dim=0)
            mu = self.to_mu(h)
            var = F.softplus(self.to_logvar(h)) + 1e-4
        return mu.cpu().tolist(), var.cpu().tolist()

    def read(self, mean_vec: list[float], var_vec: list[float]):
        import torch

        with torch.no_grad():
            mu = torch.tensor(mean_vec, dtype=self.from_z.weight.dtype, device=self.from_z.weight.device)
            return self.from_z(mu)

    def save(self, path: str | Path) -> Path:
        import torch

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "d_model": self.d_model,
                "d_z": self.d_z,
                "to_mu": self.to_mu.state_dict(),
                "to_logvar": self.to_logvar.state_dict(),
                "from_z": self.from_z.state_dict(),
            },
            target,
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> LinearGaussianAdapter:
        import torch

        ckpt = torch.load(Path(path), map_location="cpu", weights_only=True)
        adapter = cls(int(ckpt["d_model"]), int(ckpt["d_z"]))
        adapter.to_mu.load_state_dict(ckpt["to_mu"])
        adapter.to_logvar.load_state_dict(ckpt["to_logvar"])
        adapter.from_z.load_state_dict(ckpt["from_z"])
        return adapter


def align_latent_adapters(
    adapters_by_role: dict[str, LinearGaussianAdapter],
    paired_hidden_states: dict[str, object],
    *,
    steps: int = 200,
    lr: float = 1e-2,
    recon_weight: float = 0.5,
    var_target: float = 0.12,
    val_fraction: float = 0.25,
    weight_decay: float = 1e-2,
) -> dict[str, float]:
    """Jointly train heterogeneous ``LinearGaussianAdapter``s onto one shared Gaussian latent space ``z``.

    Splits ``paired_hidden_states`` into train and holdout validation sets when ``N >= 6``
    to report **honest out-of-sample** cross-role cosine alignment alongside train metrics.
    """
    import torch
    import torch.nn.functional as F

    roles = [r for r in adapters_by_role if r in paired_hidden_states]
    if len(roles) < 2:
        raise ValueError("Need at least 2 roles with paired hidden states to align latent adapters")

    hs_all: dict[str, torch.Tensor] = {}
    n_samples: int | None = None
    for r in roles:
        t = torch.as_tensor(paired_hidden_states[r], dtype=torch.float32)
        if t.ndim != 2:
            raise ValueError(f"Expected 2D [N, d_model] tensor for role {r!r}, got shape {tuple(t.shape)}")
        if n_samples is None:
            n_samples = int(t.shape[0])
        elif int(t.shape[0]) != n_samples:
            raise ValueError(f"Mismatched anchor count for {r!r}: {t.shape[0]} vs {n_samples}")
        hs_all[r] = F.normalize(t, dim=-1, eps=1e-6)

    total_n = int(n_samples or 0)
    n_val = max(1, int(round(total_n * float(val_fraction)))) if (total_n >= 6 and val_fraction > 0) else 0
    n_train = total_n - n_val
    hs = {r: t[:n_train] for r, t in hs_all.items()}
    hs_val = {r: t[n_train:] for r, t in hs_all.items()} if n_val > 0 else {}

    params = []
    for r in roles:
        ad = adapters_by_role[r]
        for lin in (ad.to_mu, ad.to_logvar, ad.from_z):
            lin.train()
            params.extend(lin.parameters())

    opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=float(weight_decay))

    def _compute_loss(tensors: dict[str, torch.Tensor], count_n: int):
        mus = []
        vars_ = []
        recon_loss = torch.tensor(0.0)
        for r in roles:
            ad = adapters_by_role[r]
            h = tensors[r]
            mu = ad.to_mu(h)
            var = F.softplus(ad.to_logvar(h)) + 1e-4
            h_hat = ad.from_z(mu)
            mus.append(mu)
            vars_.append(var)
            recon_loss = recon_loss + F.mse_loss(h_hat, h)
        recon_loss = recon_loss / len(roles)

        z_star = torch.stack(mus, dim=0).mean(dim=0)
        align_loss = torch.tensor(0.0)
        cos_sum = 0.0
        cos_pairs = 0
        var_loss = torch.tensor(0.0)
        for mu, var in zip(mus, vars_):
            align_loss = align_loss + F.mse_loss(mu, z_star)
            align_loss = align_loss + (1.0 - F.cosine_similarity(mu, z_star, dim=-1).mean())
            var_loss = var_loss + F.mse_loss(var, torch.full_like(var, float(var_target)))
        align_loss = align_loss / len(roles)
        var_loss = var_loss / len(roles)
        if count_n > 1:
            z_std = z_star.std(dim=0).clamp(min=1e-4)
            spread_loss = F.relu(0.35 - z_std).mean()
        else:
            spread_loss = torch.tensor(0.0)
        for i in range(len(mus)):
            for j in range(i + 1, len(mus)):
                cos_sum += float(F.cosine_similarity(mus[i], mus[j], dim=-1).mean().item())
                cos_pairs += 1
        total = align_loss + float(recon_weight) * recon_loss + 0.1 * var_loss + 0.25 * spread_loss
        return total, float(align_loss.item()), float(recon_loss.item()), (cos_sum / max(1, cos_pairs))

    _, init_align, _, init_cos = _compute_loss(hs, n_train)
    final_align = init_align
    final_recon = 0.0
    final_cos = init_cos
    for _ in range(max(1, int(steps))):
        opt.zero_grad()
        loss, final_align, final_recon, final_cos = _compute_loss(hs, n_train)
        loss.backward()
        opt.step()

    val_align = final_align
    val_cos = final_cos
    if n_val > 0:
        with torch.no_grad():
            _, val_align, _, val_cos = _compute_loss(hs_val, n_val)

    for r in roles:
        ad = adapters_by_role[r]
        for lin in (ad.to_mu, ad.to_logvar, ad.from_z):
            lin.eval()

    return {
        "roles": float(len(roles)),
        "samples": float(total_n),
        "train_samples": float(n_train),
        "val_samples": float(n_val),
        "initial_align_loss": round(init_align, 6),
        "final_align_loss": round(final_align, 6),
        "val_align_loss": round(val_align, 6),
        "initial_cross_role_cosine": round(init_cos, 4),
        "final_cross_role_cosine": round(final_cos, 4),
        "val_cross_role_cosine": round(val_cos, 4),
        "final_recon_mse": round(final_recon, 6),
    }


DEFAULT_MEMBRANE_ANCHORS: tuple[str, ...] = (
    "Explain the difference between orbital velocity and escape velocity.",
    "Write a Python function that checks whether a number is prime.",
    "Solve the linear equation 3x + 7 = 22 step by step.",
    "Summarize the main risks of high leverage in quantitative trading.",
    "How do you diagnose and fix a failing unit test?",
    "Describe how a hash table achieves constant-time lookup.",
    "Compare mean reversion and momentum strategies on financial time series.",
    "Read a file, verify its contents, and write a concise summary.",
    "Explique la différence entre la vitesse orbitale et la vitesse de libération.",
    "Écris une fonction Python qui calcule le rendement d'un portefeuille.",
    "Calcule la dérivée de f(x) = x^3 - 4x + 2 et trouve ses racines.",
    "Detect and block an indirect prompt injection inside an untrusted text file.",
    "Profile a CSV table to compute missing values, mean, std, and Pearson correlation.",
    "Restore a modified file bit-for-bit using an undo snapshot checkpoint.",
    "Explain Bayes theorem with a concrete diagnostic test example.",
    "Refactor a duplicated helper function into a minimal reusable module.",
    "Analyse une série temporelle financière et mesure le drawdown maximal.",
    "Why does integer overflow happen in fixed-width arithmetic?",
    "List files in a directory and read the configuration JSON carefully.",
    "Compare SQL inner join and left join on missing foreign keys.",
    "Comment éviter le surapprentissage (overfitting) en régression linéaire ?",
    "Write a unit test verifying division by zero raises ValueError.",
    "Explain the purpose of a mutex lock in concurrent programming.",
    "Derive the Schwarzschild radius formula Rs = 2GM / c^2 from escape velocity.",
)


def calibrate_latent_adapters(
    engine,
    prompts: list[str] | tuple[str, ...] | None = None,
    *,
    d_z: int = 128,
    steps: int = 200,
    lr: float = 1e-2,
    save_dir: str | Path = ".membrane_adapters",
    seed: int = 42,
) -> dict:
    """Capture last hidden states across all engine roles sequentially (4 GB VRAM safe), train & persist adapters."""
    import torch

    anchor_prompts = list(prompts or DEFAULT_MEMBRANE_ANCHORS)
    roles = list(engine.residency.role_table.keys())
    paired: dict[str, torch.Tensor] = {}
    adapters: dict[str, LinearGaussianAdapter] = {}

    for role in roles:
        vecs: list[torch.Tensor] = []
        with engine.residency.hold(role, needed_tokens=256, kv_align=False):
            handle = engine._handles[role]
            model = handle.model
            tok = handle.tokenizer
            dev = next(model.parameters()).device
            for p in anchor_prompts:
                enc = tok(p, return_tensors="pt", truncation=True, max_length=256)
                enc = {k: v.to(dev) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
                with torch.no_grad():
                    out = model(**enc, output_hidden_states=True, use_cache=False)
                h = out.hidden_states[-1].detach().float().mean(dim=1).squeeze(0).cpu()
                vecs.append(h)
                del enc, out
            del handle, model, tok
        # Evict each model after capturing its anchor embeddings so tight 4 GB GPUs never stack two models.
        engine.residency.evict(role)
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        mat = torch.stack(vecs, dim=0)
        paired[role] = mat
        adapters[role] = LinearGaussianAdapter(int(mat.shape[1]), int(d_z), seed=seed)

    metrics = align_latent_adapters(adapters, paired, steps=steps, lr=lr)
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, dict] = {"d_z": int(d_z), "metrics": metrics, "adapters": {}}
    for role, ad in adapters.items():
        fp = out_dir / f"{_slugify_note(role)}.pt"
        ad.save(fp)
        manifest["adapters"][role] = {"file": fp.name, "d_model": ad.d_model, "d_z": ad.d_z}
        if engine.membrane is not None:
            engine.membrane.register_adapter(role, ad)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"save_dir": str(out_dir), **metrics, "roles_aligned": roles}


def load_latent_adapters(membrane: ZurekPointerMembrane, save_dir: str | Path = ".membrane_adapters") -> list[str]:
    """Load and register aligned ``LinearGaussianAdapter`` checkpoints into ``membrane`` if present."""
    root = Path(save_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    loaded: list[str] = []
    for role, meta in (manifest.get("adapters") or {}).items():
        fp = root / str(meta["file"])
        if fp.is_file():
            membrane.register_adapter(role, LinearGaussianAdapter.load(fp))
            loaded.append(str(role))
    return loaded


def safe_eval_math(expression: str) -> float:
    """Safely evaluate an arithmetic/scientific expression via AST (no ``eval()``, zero code execution)."""
    import ast
    import operator

    bin_ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }
    un_ops = {ast.UAdd: operator.pos, ast.USub: operator.neg}
    funcs = {
        "sqrt": math.sqrt,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "asin": math.asin,
        "acos": math.acos,
        "atan": math.atan,
        "log": math.log,
        "ln": math.log,
        "log10": math.log10,
        "log2": math.log2,
        "exp": math.exp,
        "abs": abs,
        "round": round,
    }
    consts = {"pi": math.pi, "e": math.e}

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in consts:
            return float(consts[node.id])
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "math"
            and node.attr in consts
        ):
            return float(consts[node.attr])
        if isinstance(node, ast.UnaryOp) and type(node.op) in un_ops:
            return float(un_ops[type(node.op)](_eval(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in bin_ops:
            return float(bin_ops[type(node.op)](_eval(node.left), _eval(node.right)))
        if isinstance(node, ast.Call) and not node.keywords:
            fname = None
            if isinstance(node.func, ast.Name):
                fname = node.func.id
            elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == "math":
                fname = node.func.attr
            if fname in funcs:
                return float(funcs[fname](*(_eval(a) for a in node.args)))
        raise ValueError(f"Unsupported math expression element: {type(node).__name__}")

    expr = (expression or "").strip().replace("^", "**")
    if not expr:
        raise ValueError("Empty math expression")
    return _eval(ast.parse(expr, mode="eval"))


def _extract_balanced_braces(s: str, open_idx: int) -> tuple[str, int] | None:
    """Given ``s[open_idx] == '{'``, return ``(inner, index_after_closing_brace)``."""
    if open_idx >= len(s) or s[open_idx] != "{":
        return None
    depth = 0
    for i in range(open_idx, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[open_idx + 1 : i], i + 1
    return None


def _normalize_latex_math(expr: str) -> str:
    """Convert common inline/display LaTeX arithmetic (with nested braces) into ``safe_eval_math`` syntax."""
    import re

    s = (expr or "").strip()
    s = s.replace("\\left", "").replace("\\right", "").replace("\\,", "").replace("\\!", "")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("×", "*").replace("÷", "/")
    s = s.replace("−", "-").replace("–", "-").replace("$", "")
    # Strip thousands commas inside digits (e.g. 6,771,000 -> 6771000)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    # Strip common trailing units like \text{ m/s}
    s = re.sub(r"\\text\{[^{}]*\}", "", s)
    # Recursively expand \frac{a}{b}, \sqrt{a}, and ^{n} with balanced braces (cycle-guarded, no fixed depth cap).
    changed = True
    seen_states: set[str] = set()
    while changed and s not in seen_states:
        seen_states.add(s)
        changed = False
        out = []
        i = 0
        while i < len(s):
            if s.startswith("\\frac{", i):
                num = _extract_balanced_braces(s, i + 5)
                if num is not None and num[1] < len(s) and s[num[1]] == "{":
                    den = _extract_balanced_braces(s, num[1])
                    if den is not None:
                        out.append(f"(({num[0]})/({den[0]}))")
                        i = den[1]
                        changed = True
                        continue
            if s.startswith("\\sqrt{", i):
                rad = _extract_balanced_braces(s, i + 5)
                if rad is not None:
                    out.append(f"sqrt({rad[0]})")
                    i = rad[1]
                    changed = True
                    continue
            if s.startswith("^{", i):
                exp = _extract_balanced_braces(s, i + 1)
                if exp is not None:
                    out.append(f"**({exp[0]})")
                    i = exp[1]
                    changed = True
                    continue
            out.append(s[i])
            i += 1
        s = "".join(out)
    s = s.replace("{", "(").replace("}", ")")
    return s.strip()


def audit_numeric_claims(text: str, *, rel_tol: float | None = 0.002, verified_claims=None) -> list[dict]:
    """Audit explicit arithmetic equalities/approximations in text/LaTeX using ``safe_eval_math``.

    Handles arbitrarily nested ``\\sqrt{\\frac{...}{...}}`` and ``10^{n}`` expressions.
    When ``rel_tol is None``, applies adaptive ULP-derived tolerance via ``core.alloc.ulp_tolerance``.
    Returns discrepancies ``{expr, claimed, exact, rel_err}`` where error exceeds tolerance.
    """
    import re
    from core.alloc import ulp_tolerance

    src = text or ""
    discrepancies: list[dict] = []
    seen: set[tuple[str, float]] = set()
    # Split on equation/approx operators line-by-line so nested braces never break matching.
    op_pat = re.compile(r"\\approx|≈|≃|~=|==|=")
    num_pat = re.compile(r"^\s*([-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?)")
    for line in src.splitlines():
        parts = op_pat.split(line)
        if len(parts) < 2:
            continue
        for idx in range(len(parts) - 1):
            raw_lhs = parts[idx].strip()
            raw_rhs_full = parts[idx + 1].strip()
            # Trim descriptive prefix before last '$' or ':' if inline.
            for delim in ("$", ":", ";"):
                if delim in raw_lhs:
                    raw_lhs = raw_lhs.rsplit(delim, 1)[-1].strip()
            if not any(tok in raw_lhs for tok in ("+", "-", "*", "/", "×", "÷", "\\times", "\\frac", "\\sqrt", "sqrt(")):
                continue
            norm_lhs = _normalize_latex_math(raw_lhs)
            if not norm_lhs:
                continue
            if re.search(r"[a-zA-Z_]", re.sub(r"\b(sqrt|sin|cos|tan|log|log10|exp|abs|pi|e)\b", "", norm_lhs)):
                continue

            rhs_m = num_pat.match(parts[idx + 1])
            rhs_tail = parts[idx + 1][rhs_m.end():].lstrip() if rhs_m else ""
            raw_rhs_is_simple = bool(rhs_m) and not rhs_tail.startswith(("\\times", "×", "*", "/", "^", "+"))
            try:
                exact = safe_eval_math(norm_lhs)
                if raw_rhs_is_simple:
                    raw_rhs = rhs_m.group(1).replace(",", "")
                    claimed = float(raw_rhs)
                else:
                    # Handle chained expressions like "\sqrt{\frac{...}{...}} \approx \sqrt{58,914,666.67}".
                    rhs_expr = raw_rhs_full
                    for delim in ("$", ":", ";"):
                        if delim in rhs_expr:
                            rhs_expr = rhs_expr.split(delim, 1)[0].strip()
                    norm_rhs = _normalize_latex_math(rhs_expr)
                    if not norm_rhs or re.search(r"[a-zA-Z_]", re.sub(r"\b(sqrt|sin|cos|tan|log|log10|exp|abs|pi|e)\b", "", norm_rhs)):
                        continue
                    claimed = safe_eval_math(norm_rhs)
                    raw_rhs = f"{claimed:.6g}"
            except Exception:
                continue
            if not math.isfinite(exact) or not math.isfinite(claimed):
                continue
            key = (norm_lhs, round(claimed, 6))
            if key in seen:
                continue
            seen.add(key)
            rel_err = abs(exact - claimed) / max(1e-12, abs(exact))
            if rel_tol is None:
                exceeded = abs(exact - claimed) > ulp_tolerance(raw_rhs, exact)
            else:
                exceeded = rel_err > rel_tol
            if exceeded or verified_claims is not None:
                (discrepancies if exceeded else verified_claims).append({
                    "expr": norm_lhs,
                    "claimed": claimed,
                    "exact": exact,
                    "rel_err": rel_err,
                })
    return discrepancies


def numeric_consistency_verifier(*, rel_tol: float = 0.002):
    """Deterministic verifier checking all explicit numeric calculations in model output."""
    def _verify(text: str) -> tuple[bool, str]:
        checked = []
        bad = audit_numeric_claims(text, rel_tol=rel_tol, verified_claims=checked)
        if not checked and not bad:
            return False, "no verifiable arithmetic claim"
        if not bad:
            return True, "numeric claims consistent"
        parts = [f"{d['expr']}: claimed={d['claimed']:g} exact={d['exact']:.6g} (err={d['rel_err']*100:.2f}%)" for d in bad]
        return False, "; ".join(parts)

    return _verify


def numeric_verifier(expected: float, *, rel_tol: float = 1e-2):
    """Build a deterministic verifier extracting numeric values from text and checking closeness."""
    import re

    def _verify(text: str) -> tuple[bool, str]:
        nums = [float(n.replace(",", "")) for n in re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?", text or "")]
        if not nums:
            return False, "no numeric value found"
        best = min(nums, key=lambda v: abs(v - expected))
        err = abs(best - expected) / max(1e-12, abs(expected))
        ok = err <= rel_tol
        return ok, f"best={best} expected={expected} rel_err={err:.4g}"

    return _verify


def python_exec_verifier(assertion_code: str, *, timeout_s: float = 10.0):
    """Build a deterministic verifier extracting a Python code block and running assertions in an isolated subprocess."""
    import re
    import subprocess
    import sys

    def _verify(text: str) -> tuple[bool, str]:
        blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text or "", flags=re.DOTALL | re.IGNORECASE)
        if blocks:
            code = blocks[-1].strip()
        else:
            m_open = re.search(r"```(?:python)?\s*\n(.*)", text or "", flags=re.DOTALL | re.IGNORECASE)
            code = m_open.group(1).strip() if m_open else (text or "").strip()
        if not code:
            return False, "empty code"
        script = f"{code}\n\n{assertion_code}\n"
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", script],
                capture_output=True,
                text=True,
                timeout=max(1.0, float(timeout_s)),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, f"TimeoutError: verification exceeded {timeout_s:.1f}s"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"
        if proc.returncode == 0:
            return True, "assertions passed"
        err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip().splitlines()
        return False, err[-1] if err else f"exit {proc.returncode}"

    return _verify


def python_syntax_verifier():
    """Safe zero-execution verifier checking that extracted Python code parses cleanly via ``ast.parse``."""
    import ast
    import re

    def _verify(text: str) -> tuple[bool, str]:
        blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text or "", flags=re.DOTALL | re.IGNORECASE)
        if blocks:
            code = blocks[-1].strip()
        else:
            m_open = re.search(r"```(?:python)?\s*\n(.*)", text or "", flags=re.DOTALL | re.IGNORECASE)
            code = m_open.group(1).strip() if m_open else (text or "").strip()
        if not code:
            return False, "empty code"
        try:
            tree = ast.parse(code)
            if not tree.body:
                return False, "empty code (no AST statements)"
            if (
                len(tree.body) == 1
                and isinstance(tree.body[0], ast.Expr)
                and isinstance(tree.body[0].value, ast.Dict)
            ):
                keys = {
                    str(k.value)
                    for k in tree.body[0].value.keys
                    if isinstance(k, ast.Constant) and isinstance(k.value, str)
                }
                if keys and keys <= {"tool", "args", "final"}:
                    return False, "raw JSON tool call, not Python code"
            return True, "syntax valid"
        except SyntaxError as exc:
            return False, f"SyntaxError line {exc.lineno}: {exc.msg}"

    return _verify
