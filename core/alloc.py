"""Primitives mathématiques d'allocation matérielle adaptative (lois L1-L6, stdlib pure).

Chemin:
    runtime.py (L1/L3) · engine.py (L1/L2/L6) · agent.py (L2/L4/L5) · cli.py (L2/L4)
    data_tools.py (L5) · membrane.py (L5/L6) · code_chain.py (L5) · safeguards.py (L5) · council.py (L6)

Contrats:
    - Aucune dépendance externe, aucune taille machine codée en dur (fonctionne de 4 Go à 80+ Go VRAM).
    - Toutes les structures en ligne (``ActivationModel``, ``FragmentationTracker``,
      ``LogNormalTimeoutTracker``, ``ByteLRUCache``) sont thread-safe via ``RLock``.

Math:
    - L1 Activation: A(c) = alpha + beta*c + gamma*c^2 ; chunk max = racine positive de gamma*c^2 + beta*c + (alpha - scratch) <= 0.
    - L2 Contexte: knapsack glouton par ratio priorité/coût ; pagination = floor((tok_budget / tok_per_char) / avg_line_chars).
    - L3 Granule EOQ: g = ceil_align(sqrt(2 * tok_per_s * capture_s * 1MiB / (p_mem * kv_bpt))), p_mem = 1 / frac_free ;
      compact_ratio = (max_tokens - granule - gen_reserve) / max_tokens.
    - L4 Watchdog & arbitrage: timeout = exp(mu + z * sigma) (z=2.576) ; escalade Conseil ssi p * task_value_s > swap_s + inf_s.
    - L5 Streaming: ``ByteLRUCache`` borné en octets, ``optimal_io_chunk`` = clamp(ram_free // 256), ``HyperLogLog``, ``MisraGries``.
    - L6 Entropie & dégénérescence: H = -sum(p log2 p), ratio LZ = len(zlib.compress(b)) / len(b), tolérance ULP adaptative.
"""

from __future__ import annotations

import hashlib
import math
import shutil
import threading
import zlib
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence


def _align_down(value: int, align: int = 64) -> int:
    a = max(1, int(align))
    return max(a, (int(value) // a) * a)


def _align_up(value: int, align: int = 64) -> int:
    a = max(1, int(align))
    return -(-max(1, int(value)) // a) * a


# ---------------------------------------------------------------------------
# L1: Online quadratic activation model, adaptive margin & prefill chunking
# ---------------------------------------------------------------------------


@dataclass
class ActivationModel:
    """Online activation-bytes model ``A(c) = alpha + beta*c + gamma*c^2``."""

    alpha: float = 16.0 * 1024 * 1024
    beta: float = 64.0 * 1024
    gamma: float = 128.0
    observations: int = 0
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    @classmethod
    def from_geometry(
        cls,
        *,
        hidden_size: int = 2048,
        intermediate_size: int = 8192,
        num_heads: int = 32,
        dtype_bytes: int = 2,
    ) -> ActivationModel:
        h = max(1, int(hidden_size))
        ffn = max(1, int(intermediate_size))
        nh = max(1, int(num_heads))
        dt = max(1, int(dtype_bytes))
        return cls(
            alpha=float(max(4 * 1024 * 1024, h * dt * 2048)),
            beta=float((h + ffn) * dt * 2),
            gamma=float(max(16, nh * dt * 2)),
        )

    def predict(self, chunk_len: int) -> int:
        c = max(0.0, float(chunk_len))
        with self._lock:
            return int(max(0.0, self.alpha + self.beta * c + self.gamma * c * c))

    def observe(self, chunk_len: int, peak_bytes: int, *, lr: float = 0.2) -> None:
        c = max(1.0, float(chunk_len))
        y = max(0.0, float(peak_bytes))
        with self._lock:
            pred = self.alpha + self.beta * c + self.gamma * c * c
            if pred <= 0.0:
                return
            ratio = y / pred
            # Conservative upward adjustment on spikes; gentle downward decay on slack.
            adj = (1.0 - lr) + lr * min(4.0, max(0.25, ratio))
            if ratio > 1.0:
                adj = max(adj, min(4.0, ratio))
            self.alpha *= adj
            self.beta *= adj
            self.gamma *= adj
            self.observations += 1

    def solve_max_chunk(self, scratch_bytes: int, *, align: int = 64, min_chunk: int = 64) -> int:
        """Positive root of ``gamma*c^2 + beta*c + alpha <= scratch_bytes``."""
        with self._lock:
            avail = max(0.0, float(scratch_bytes) - self.alpha)
            if avail <= 0.0:
                return max(1, int(min_chunk))
            if self.gamma <= 1e-9:
                c = avail / max(1.0, self.beta)
            else:
                disc = self.beta * self.beta + 4.0 * self.gamma * avail
                c = (-self.beta + math.sqrt(max(0.0, disc))) / (2.0 * self.gamma)
        return max(int(min_chunk), _align_down(int(c), align))


@dataclass
class FragmentationTracker:
    """Welford online tracker for allocator fragmentation variance (drives L1 margin)."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0
    max_seen: float = 0.0
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    def observe(self, gap_bytes: float) -> None:
        x = max(0.0, float(gap_bytes))
        with self._lock:
            self.count += 1
            delta = x - self.mean
            self.mean += delta / self.count
            self.m2 += delta * (x - self.mean)
            if x > self.max_seen:
                self.max_seen = x

    @property
    def std(self) -> float:
        with self._lock:
            if self.count < 2:
                return self.mean * 0.25
            return math.sqrt(max(0.0, self.m2 / (self.count - 1)))

    def adaptive_margin(self, *, base_floor_bytes: int = 64 * 1024 * 1024, os_obs_bytes: int = 0) -> int:
        with self._lock:
            est = self.mean + 3.0 * self.std if self.count >= 2 else float(base_floor_bytes)
        return int(max(base_floor_bytes, os_obs_bytes, est))


# ---------------------------------------------------------------------------
# L2: Real tokenizer density, P^2 streaming quantile, Knapsack & disk spill
# ---------------------------------------------------------------------------


class TokenizerDensityTracker:
    """Online EMA estimator of real ``tokens / char`` per content type (replaces ``// 3``)."""

    _DEFAULT_PRIOR = {"code": 0.34, "json": 0.38, "prose": 0.26, "default": 0.31}

    def __init__(self, ema_alpha: float = 0.2) -> None:
        self._alpha = max(0.05, min(0.5, float(ema_alpha)))
        self._rates: dict[str, dict[str, float]] = {}
        self._lock = threading.RLock()

    @staticmethod
    def classify(text: str) -> str:
        s = (text or "").lstrip()
        if not s:
            return "default"
        if s.startswith(("{", "[")) and '"' in s[:200]:
            return "json"
        if any(k in s[:400] for k in ("def ", "class ", "import ", "return ", "Traceback ")):
            return "code"
        return "prose"

    def observe(self, role: str, text: str, token_count: int) -> float:
        if not text or token_count <= 0:
            return self.rate(role, self.classify(text))
        kind = self.classify(text)
        ratio = max(0.08, min(1.5, float(token_count) / max(1, len(text))))
        with self._lock:
            rmap = self._rates.setdefault(str(role), {})
            prev = rmap.get(kind, self._DEFAULT_PRIOR[kind])
            updated = (1.0 - self._alpha) * prev + self._alpha * ratio
            rmap[kind] = updated
            return updated

    def rate(self, role: str, kind: str = "default") -> float:
        with self._lock:
            rmap = self._rates.get(str(role), {})
            if kind in rmap:
                return rmap[kind]
            if rmap:
                return sum(rmap.values()) / len(rmap)
        return self._DEFAULT_PRIOR.get(kind, self._DEFAULT_PRIOR["default"])

    def estimate_tokens(self, role: str, text: str, tokenizer=None) -> int:
        if not text:
            return 0
        if tokenizer is not None:
            try:
                ids = tokenizer.encode(text, add_special_tokens=False)
                n = len(ids)
                self.observe(role, text, n)
                return max(1, n)
            except Exception:
                pass
        kind = self.classify(text)
        return max(1, int(math.ceil(len(text) * self.rate(role, kind))))


class StreamingQuantile:
    """Bounded-memory streaming quantile tracker (Reservoir / sorted window) for ``T_gen_res``."""

    def __init__(self, p: float = 0.90, default_val: float = 256.0, window: int = 128) -> None:
        self._p = max(0.5, min(0.99, float(p)))
        self._default = float(default_val)
        self._window = max(8, int(window))
        self._samples: list[float] = []
        self._lock = threading.RLock()

    def observe(self, value: float) -> None:
        v = max(0.0, float(value))
        with self._lock:
            self._samples.append(v)
            if len(self._samples) > self._window:
                del self._samples[0 : len(self._samples) - self._window]

    def value(self) -> float:
        with self._lock:
            if not self._samples:
                return self._default
            s = sorted(self._samples)
            idx = min(len(s) - 1, max(0, int(math.ceil(self._p * len(s))) - 1))
            return s[idx]


@dataclass
class ContextItem:
    """One candidate context block participating in Lagrangian knapsack selection (L2)."""

    key: str
    text: str
    priority: int              # higher = strictly more important (e.g. mission=100, exact=90, r_minus=80, sigma=70, checklist=60, codechain=50, mem=40, hist=20)
    cost_tokens: int
    relevance: float = 1.0     # [0, 1] Janus/recency relevance score
    required: bool = False
    compact_fn: Callable[[int], str] | None = None


def knapsack_select(
    items: Sequence[ContextItem],
    token_budget: int | None,
    *,
    estimate_fn: Callable[[str], int] | None = None,
) -> list[tuple[ContextItem, str]]:
    """Select/compress items maximizing information value within ``token_budget``.

    - If ``token_budget is None`` or total cost fits: returns ALL items verbatim (0 truncation).
    - Otherwise packs by strict priority tier first, then marginal density ``relevance / cost``;
      if an item does not fit fully and provides ``compact_fn``, compacts to exact remaining tokens.
    """
    est = estimate_fn or (lambda s: max(1, (len(s) + 2) // 3))
    valid = [it for it in items if it.text]
    if not valid:
        return []
    total = sum(max(0, it.cost_tokens) for it in valid)
    if token_budget is None or total <= int(token_budget):
        return [(it, it.text) for it in valid]

    rem = max(0, int(token_budget))
    chosen: dict[str, tuple[ContextItem, str]] = {}

    # 1. Always reserve required items first (never drop mission / exact anchor).
    for it in sorted((x for x in valid if x.required), key=lambda x: (-x.priority, -x.relevance)):
        c = max(0, it.cost_tokens)
        if c <= rem or rem == 0:
            chosen[it.key] = (it, it.text)
            rem = max(0, rem - c)
        elif it.compact_fn is not None and rem > 0:
            comp = it.compact_fn(rem)
            chosen[it.key] = (it, comp)
            rem = max(0, rem - est(comp))
        else:
            chosen[it.key] = (it, it.text)
            rem = 0

    # 2. Pack optional items by (priority tier DESC, relevance/cost DESC).
    opt = [x for x in valid if not x.required]
    opt.sort(key=lambda x: (-x.priority, -(x.relevance / max(1, x.cost_tokens))))
    for it in opt:
        if rem <= 0:
            break
        c = max(1, it.cost_tokens)
        if c <= rem:
            chosen[it.key] = (it, it.text)
            rem -= c
        elif it.compact_fn is not None:
            comp = it.compact_fn(rem)
            cc = est(comp)
            if comp and cc <= rem:
                chosen[it.key] = (it, comp)
                rem -= cc

    # Preserve original caller order for prefix stability.
    return [chosen[it.key] for it in valid if it.key in chosen]


def compute_page_lines(
    token_budget: int,
    text_sample: str = "",
    *,
    tokens_per_char: float = 0.34,
    default_line_chars: int = 48,
    min_lines: int = 16,
) -> int:
    """Optimal lines per tool page derived directly from active role's token budget (L2)."""
    if token_budget <= 0:
        return min_lines
    if text_sample:
        lines = text_sample.splitlines()
        avg_chars = sum(len(ln) + 1 for ln in lines) / max(1, len(lines))
    else:
        avg_chars = float(default_line_chars)
    chars_budget = float(token_budget) / max(0.08, float(tokens_per_char))
    return max(int(min_lines), int(chars_budget / max(1.0, avg_chars)))


def spill_to_disk(
    state_dir: str | Path,
    content: str,
    *,
    prefix: str = "tool_out",
) -> tuple[Path, str]:
    """Persist full raw text content-addressed by SHA-256 so nothing is ever irreversibly truncated."""
    digest = hashlib.sha256((content or "").encode("utf-8", errors="replace")).hexdigest()
    spill_dir = Path(state_dir) / "spill"
    spill_dir.mkdir(parents=True, exist_ok=True)
    fp = spill_dir / f"{prefix}_{digest[:16]}.txt"
    if not fp.exists():
        fp.write_text(content or "", encoding="utf-8", errors="replace")
    return fp, digest


# ---------------------------------------------------------------------------
# L3: Optimal KV granule (EOQ) and compaction trigger threshold
# ---------------------------------------------------------------------------


def compute_optimal_granule(
    *,
    kv_bytes_per_token: int,
    free_bytes: int,
    total_bytes: int,
    tok_per_sec: float = 20.0,
    capture_sec: float = 0.35,
    align: int = 64,
    min_granule: int = 128,
) -> int:
    """EOQ-derived KV allocation granule balancing recapture cost vs VRAM slack."""
    kv_bpt = max(1, int(kv_bytes_per_token))
    free_b = max(0, int(free_bytes))
    tot_b = max(1, int(total_bytes))
    if free_b <= 0:
        return max(align, int(min_granule))
    frac_free = max(0.02, min(1.0, free_b / tot_b))
    # Shadow price of memory grows hyperbolically as free memory approaches zero.
    p_mem = 1.0 / frac_free
    eoq = math.sqrt((2.0 * max(1.0, tok_per_sec) * max(0.01, capture_sec) * (1024 * 1024)) / (p_mem * kv_bpt))
    hi = max(min_granule, int((free_b * 0.20) // kv_bpt))
    g = int(max(min_granule, min(hi, eoq)))
    # Clamp nicely to power/multiple of align for clean tensor shapes.
    return max(align, _align_up(g, align))


def compute_compact_ratio(
    *,
    max_tokens: int,
    granule: int,
    gen_reserve_tokens: int = 0,
    min_ratio: float = 0.15,
    max_ratio: float = 0.98,
) -> float:
    """Exact compaction trigger derived from granule overhead + output reserve (replaces 0.55 / 0.70)."""
    mt = int(max_tokens)
    if mt <= 0:
        return 0.75
    usable = mt - max(0, int(granule)) - max(0, int(gen_reserve_tokens))
    ratio = usable / float(mt)
    return max(min_ratio, min(max_ratio, ratio))


# ---------------------------------------------------------------------------
# L4: Adaptive log-normal timeout & economic council arbitrage
# ---------------------------------------------------------------------------


class LogNormalTimeoutTracker:
    """Tracks ``ln(duration_s)`` per command class and computes adaptive idle watchdog."""

    def __init__(self, *, z: float = 2.576, default_s: float = 30.0, min_s: float = 10.0) -> None:
        self._z = float(z)
        self._default_s = float(default_s)
        self._min_s = float(min_s)
        self._stats: dict[str, list[float]] = {}  # [n, mean, m2]
        self._lock = threading.RLock()

    def observe(self, key: str, duration_s: float) -> None:
        x = math.log(max(0.05, float(duration_s)))
        with self._lock:
            n, mu, m2 = self._stats.get(str(key), [0.0, 0.0, 0.0])
            n += 1.0
            delta = x - mu
            mu += delta / n
            m2 += delta * (x - mu)
            self._stats[str(key)] = [n, mu, m2]

    def timeout(self, key: str, *, fallback_s: float | None = None) -> float:
        base = self._default_s if fallback_s is None else float(fallback_s)
        with self._lock:
            st = self._stats.get(str(key))
            if not st or st[0] < 3.0:
                return max(self._min_s, base)
            n, mu, m2 = st
            sigma = math.sqrt(max(0.0, m2 / (n - 1.0)))
            return max(self._min_s, math.exp(min(8.0, mu + self._z * sigma)))


def should_retry_by_novelty(
    current_sig: str,
    previous_sigs: Sequence[str],
    *,
    alpha: float = 2.0,
    beta: float = 2.0,
    value_over_cost: float = 2.5,
) -> bool:
    """Allow retry only when error novelty is non-zero and expected gain exceeds step cost (L4)."""
    if not previous_sigs:
        return True
    cur_sha = hashlib.sha256((current_sig or "").encode("utf-8", errors="replace")).hexdigest()
    prev_shas = {
        hashlib.sha256((p or "").encode("utf-8", errors="replace")).hexdigest()
        for p in previous_sigs
    }
    if cur_sha in prev_shas:
        return False
    cur_toks = set((current_sig or "").lower().split())
    if not cur_toks:
        return False
    max_jacc = 0.0
    for p in previous_sigs:
        pt = set((p or "").lower().split())
        if not pt:
            continue
        inter = len(cur_toks & pt)
        union = len(cur_toks | pt)
        if union > 0:
            max_jacc = max(max_jacc, inter / union)
    novelty = 1.0 - max_jacc
    p_fix_base = alpha / max(1e-6, alpha + beta)
    expected_gain = (p_fix_base * (0.4 + 0.6 * novelty)) * value_over_cost
    return novelty > 0.05 and expected_gain > 1.0


def should_escalate_council_economically(
    *,
    failure_prob: float,
    swap_cost_s: float,
    inference_cost_s: float,
    task_value_s: float = 120.0,
) -> bool:
    """Trigger Council iff expected value of resolving deadlock exceeds swap + inference cost."""
    p = max(0.0, min(1.0, float(failure_prob)))
    cost = max(0.0, float(swap_cost_s)) + max(0.0, float(inference_cost_s))
    return (p * float(task_value_s)) > cost


# ---------------------------------------------------------------------------
# L5: Byte-bounded LRU cache, optimal I/O chunk, HyperLogLog & Misra-Gries
# ---------------------------------------------------------------------------


def optimal_io_chunk(ram_free_bytes: int, *, min_bytes: int = 64 * 1024, max_bytes: int = 16 * 1024 * 1024) -> int:
    if ram_free_bytes <= 0:
        return 1024 * 1024
    return int(max(min_bytes, min(max_bytes, ram_free_bytes // 256)))


class ByteLRUCache:
    """Thread-safe LRU cache bounded strictly by estimated RAM bytes (never entry-count flush)."""

    def __init__(self, max_bytes: int) -> None:
        self._max_bytes = max(4096, int(max_bytes))
        self._cur_bytes = 0
        self._data: OrderedDict[str, tuple[object, int]] = OrderedDict()
        self._lock = threading.RLock()

    def set_max_bytes(self, max_bytes: int) -> None:
        with self._lock:
            self._max_bytes = max(4096, int(max_bytes))
            self._evict_locked()

    def _evict_locked(self) -> None:
        while self._cur_bytes > self._max_bytes and self._data:
            _k, (_v, nb) = self._data.popitem(last=False)
            self._cur_bytes = max(0, self._cur_bytes - nb)

    def get(self, key: str):
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            self._data.move_to_end(key)
            return item[0]

    def put(self, key: str, value: object, nbytes: int) -> None:
        nb = max(1, int(nbytes))
        with self._lock:
            if key in self._data:
                _old, old_nb = self._data.pop(key)
                self._cur_bytes = max(0, self._cur_bytes - old_nb)
            if nb > self._max_bytes:
                return
            self._data[key] = (value, nb)
            self._cur_bytes += nb
            self._evict_locked()

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._cur_bytes = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


class HyperLogLog:
    """Compact HyperLogLog cardinality estimator (``p=12`` -> ~1.6% error in 4 KiB)."""

    def __init__(self, p: int = 12) -> None:
        self.p = max(4, min(16, int(p)))
        self.m = 1 << self.p
        self.registers = bytearray(self.m)
        if self.m == 16:
            self._alpha = 0.673
        elif self.m == 32:
            self._alpha = 0.697
        elif self.m == 64:
            self._alpha = 0.709
        else:
            self._alpha = 0.7213 / (1.0 + 1.079 / self.m)

    def add(self, value: str) -> None:
        h = int.from_bytes(hashlib.blake2b(value.encode("utf-8", errors="replace"), digest_size=8).digest(), "big")
        idx = h >> (64 - self.p)
        rem = (h << self.p) & ((1 << 64) - 1)
        rho = (64 - rem.bit_length()) + 1 if rem else (64 - self.p + 1)
        if rho > self.registers[idx]:
            self.registers[idx] = min(63, rho)

    def count(self) -> int:
        z = sum(2.0 ** (-r) for r in self.registers)
        est = self._alpha * (self.m * self.m) / max(1e-12, z)
        zeros = self.registers.count(0)
        if est <= 2.5 * self.m and zeros > 0:
            est = self.m * math.log(self.m / float(zeros))
        return int(round(est))


class MisraGries:
    """Streaming heavy-hitters tracker in strictly bounded O(k) memory."""

    def __init__(self, k: int = 64) -> None:
        self.k = max(2, int(k))
        self.counters: dict[str, int] = {}

    def add(self, item: str, count: int = 1) -> None:
        if item in self.counters:
            self.counters[item] += count
        elif len(self.counters) < self.k:
            self.counters[item] = count
        else:
            drop_min = min(min(self.counters.values()), count)
            for key in list(self.counters.keys()):
                self.counters[key] -= drop_min
                if self.counters[key] <= 0:
                    del self.counters[key]

    def most_common(self, n: int | None = None) -> list[tuple[str, int]]:
        items = sorted(self.counters.items(), key=lambda kv: -kv[1])
        return items if n is None else items[: max(0, int(n))]


def adaptive_disk_quota_bytes(path: str | Path, *, fraction: float = 0.05, floor_bytes: int = 64 * 1024 * 1024) -> int:
    """Allow checkpoint retention up to ``fraction`` of live free disk space."""
    try:
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(target).free
        return int(max(floor_bytes, free * max(0.005, min(0.25, float(fraction)))))
    except Exception:
        return int(floor_bytes)


# ---------------------------------------------------------------------------
# L6: Otsu threshold, ULP tolerance, LZ loop detection & Shannon entropy
# ---------------------------------------------------------------------------


def otsu_threshold(values: Sequence[float], *, bins: int = 32, min_floor: float = 0.0) -> float:
    """Compute optimal bimodal split threshold maximizing inter-class variance (zero magic cutoff)."""
    vals = [float(v) for v in values if math.isfinite(v)]
    if len(vals) < 4:
        return min_floor
    vmin, vmax = min(vals), max(vals)
    if vmax - vmin <= 1e-9:
        return max(min_floor, vmin)
    n_bins = max(4, min(bins, len(vals)))
    hist = [0] * n_bins
    for v in vals:
        idx = min(n_bins - 1, int((v - vmin) / (vmax - vmin) * n_bins))
        hist[idx] += 1
    total = float(len(vals))
    sum_all = sum((vmin + (i + 0.5) * (vmax - vmin) / n_bins) * c for i, c in enumerate(hist))
    w_bg = 0.0
    sum_bg = 0.0
    best_var = -1.0
    best_thr = (vmin + vmax) * 0.5
    for i, c in enumerate(hist[:-1]):
        w_bg += c
        if w_bg <= 0:
            continue
        w_fg = total - w_bg
        if w_fg <= 0:
            break
        center = vmin + (i + 0.5) * (vmax - vmin) / n_bins
        sum_bg += center * c
        mu_bg = sum_bg / w_bg
        mu_fg = (sum_all - sum_bg) / w_fg
        var_b = w_bg * w_fg * ((mu_bg - mu_fg) ** 2)
        if var_b > best_var:
            best_var = var_b
            best_thr = vmin + (i + 1.0) * (vmax - vmin) / n_bins
    return max(min_floor, best_thr)


def ulp_tolerance(claimed_str: str, exact_val: float, *, min_rel_tol: float = 1e-6) -> float:
    """Half-last-digit rounding tolerance derived directly from displayed precision of ``claimed_str``."""
    s = (claimed_str or "").strip().replace(",", "")
    if not s:
        return max(1e-9, abs(exact_val) * min_rel_tol)
    # Handle scientific notation like 1.23e+05
    exp_shift = 0
    if "e" in s.lower():
        mant, exp_p = s.lower().split("e", 1)
        try:
            exp_shift = int(exp_p)
        except ValueError:
            exp_shift = 0
    else:
        mant = s
    if "." in mant:
        frac_digits = len(mant.split(".", 1)[1])
    else:
        frac_digits = 0
    half_ulp = 0.5 * (10.0 ** (exp_shift - frac_digits))
    return max(half_ulp * 1.05, abs(exact_val) * min_rel_tol)


def lz_compression_ratio(text_or_bytes: str | bytes) -> float:
    """Normalized zlib compression ratio (lower => higher repetition / degenerate loop)."""
    raw = text_or_bytes.encode("utf-8", errors="replace") if isinstance(text_or_bytes, str) else bytes(text_or_bytes)
    if len(raw) < 24:
        return 1.0
    comp = zlib.compress(raw, level=1)
    # Subtract zlib envelope (~10 bytes) so short legitimate strings aren't penalized.
    payload_len = max(1, len(comp) - 10)
    return min(1.0, payload_len / float(len(raw)))


def adaptive_repetition_penalty(recent_text: str, *, base: float = 1.0, gain: float = 0.35, ref_ratio: float = 0.45) -> float:
    """Smooth repetition penalty: exact 1.0 (zero distortion) when healthy, rises only on repetition."""
    if not recent_text or len(recent_text) < 48:
        return base
    r = lz_compression_ratio(recent_text)
    if r >= ref_ratio:
        return base
    return min(1.35, base + gain * ((ref_ratio - r) / max(1e-6, ref_ratio)))


def shannon_entropy_bits(text: str) -> float:
    """Shannon entropy in bits per character (used for secret detection & loop diagnostics)."""
    if not text:
        return 0.0
    counts: dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    n = float(len(text))
    return -sum((c / n) * math.log2(c / n) for c in counts.values() if c > 0)
