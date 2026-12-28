"""Conseil LLM séquentiel en 3 étapes (anti-swap VRAM, preuve déterministe prioritaire).

Chemin:
    IntrospectionController.should_escalate_council() / CLI --council -> run_council() [@council_scope]
        Étape 1 (R1 -> ... -> Rn): opinions indépendantes + vérificateur déterministe
        Étape 2 (Rn -> ... -> R1): revue croisée anonymisée (labels mélangés, anti-biais de position)
        Étape 3 (chairman): synthèse finale + re-vérification déterministe
        -> TurnContext (R+ / R- / Sigma) -> Feedback -> SQLite / CodeChain / Membrane

Contrats:
    - Une opinion vérifiée (verified=True) domine strictement tout vote majoritaire non vérifié.
    - Désaccord numérique scalaire sans preuve -> émission de ``Sigma`` sur chaque pair concerné (aucun gagnant certifié).
    - Une synthèse qui échoue à la vérification déterministe est rejetée (override exact ou retour à l'opinion vérifiée).
    - Au plus 4 swaps pour 3 rôles grâce à l'inversion d'ordre à l'étape 2.

Math:
    - Dégénérescence: unique_ratio = |set(toks)|/|toks| < 0.25 ou lz_compression_ratio(text) < 0.22 (len >= 48).
    - Tolérance exacte sur requête arithmétique: rel_tol = 1e-4 via ``numeric_verifier``.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable

from core.alloc import adaptive_repetition_penalty, lz_compression_ratio
from core.membrane import (
    ZurekPointerMembrane,
    audit_numeric_claims,
    numeric_verifier,
    python_syntax_verifier,
    safe_eval_math,
)
from core.quality_gates import check_code_constraints


def _is_base_model_role(engine, role: str) -> bool:
    """Detect non-instruct/base peers (e.g. ``Jet-Nemotron-4B``) needing completion/few-shot format."""
    try:
        spec = (getattr(getattr(engine, "residency", None), "role_table", {}) or {}).get(role)
        model_id = str(getattr(spec, "model_id", "") or getattr(spec, "model_path", "") or "").lower()
        if "jet-nemotron" in model_id and "instruct" not in model_id and "chat" not in model_id:
            return True
        if model_id.endswith("-base") or "/base" in model_id:
            return True
        tok = engine.get_tokenizer(role) if hasattr(engine, "get_tokenizer") else None
        if tok is not None and not getattr(tok, "chat_template", None):
            return True
    except Exception:
        pass
    return False


def _extract_actionable_directives(text: str) -> tuple[str, str]:
    """Extract optional ``AVOID:`` and ``NEXT:`` directives from Stage 3 chairman output."""
    avoid_rule = ""
    next_action = ""
    m_av = re.search(r"(?im)^AVOID\s*:\s*(.+)$", text or "")
    if m_av:
        avoid_rule = m_av.group(1).strip()
    m_nx = re.search(r"(?im)^NEXT\s*:\s*(.+)$", text or "")
    if m_nx:
        next_action = m_nx.group(1).strip()
    return avoid_rule, next_action


_QUERY_EXPR_RE = re.compile(
    r"(?:sqrt\(\s*[\d.+\-*/^ ()]+\)|(?:\(\s*[\d.]+\s*[+\-*/^×÷]\s*[\d.+\-*/^×÷ ()]+\)|(?<!\d)\d+(?:\.\d+)?(?:\s*[+\-*/^×÷]\s*\d+(?:\.\d+)?)+))",
    re.IGNORECASE,
)


def _extract_query_exact_value(query: str) -> tuple[str, float] | None:
    """Extract and safely evaluate a single explicit arithmetic expression inside ``query`` (skips ISO dates)."""
    src = str(query or "")
    for m in _QUERY_EXPR_RE.finditer(src):
        raw = m.group(0).strip()
        # Skip ISO dates like 2026-01 or 2026-12-27 and hyphenated versions/ranges.
        if re.fullmatch(r"20\d{2}-\d{2}(?:-\d{2})?", raw):
            continue
        if "-" in raw and not any(op in raw for op in ("+", "*", "/", "^", "×", "÷", "sqrt")):
            continue
        norm = raw.replace("×", "*").replace("÷", "/")
        try:
            val = float(safe_eval_math(norm))
        except Exception:
            continue
        if val == val and abs(val) < float("inf"):
            return norm, val
    return None


@dataclass(frozen=True)
class CouncilOpinion:
    role: str
    text: str
    verified: bool | None = None
    verify_reason: str = ""
    discrepancies: tuple[str, ...] = ()
    cached_tokens: int = 0
    replayed_tokens: int = 0


@dataclass(frozen=True)
class CouncilReview:
    reviewer_role: str
    raw_text: str
    critiques: dict[str, str]
    parsed_ranking: tuple[str, ...]
    label_to_role: dict[str, str]


@dataclass(frozen=True)
class CouncilResult:
    query: str
    chairman: str
    final_answer: str
    opinions: tuple[CouncilOpinion, ...]
    reviews: tuple[CouncilReview, ...]
    aggregate_rankings: tuple[dict, ...]
    winner_role: str
    winner_verified: bool | None
    role_swaps: int
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "chairman": self.chairman,
            "winner_role": self.winner_role,
            "winner_verified": self.winner_verified,
            "role_swaps": self.role_swaps,
            "aggregate_rankings": list(self.aggregate_rankings),
            "opinions": [
                {
                    "role": o.role,
                    "verified": o.verified,
                    "verify_reason": o.verify_reason,
                    "discrepancies": list(o.discrepancies),
                    "preview": o.text[:240],
                }
                for o in self.opinions
            ],
            "reviews_count": len(self.reviews),
            "final_answer": self.final_answer,
        }


def parse_ranking_strict(ranking_text: str, valid_labels: list[str] | tuple[str, ...]) -> tuple[dict[str, str], list[str]]:
    """Parse anonymized peer-review ranking strictly (JSON first, then numbered ``FINAL RANKING:`` / ``Ranking:`` section)."""
    from agent.router import extract_json_object

    allowed = set(valid_labels)
    short_to_label = {lbl.split()[-1].upper(): lbl for lbl in valid_labels if lbl.startswith("Response ")}

    def _norm_label(raw_item: object) -> str | None:
        s = str(raw_item).strip().strip('"').strip("'")
        if s in allowed:
            return s
        up = s.upper()
        if up in short_to_label:
            return short_to_label[up]
        m = re.fullmatch(r"(?:RESPONSE\s+)?([A-Z])", up)
        if m and m.group(1) in short_to_label:
            return short_to_label[m.group(1)]
        return None

    critiques: dict[str, str] = {}
    parsed = extract_json_object(ranking_text)
    if isinstance(parsed, dict):
        raw_crit = parsed.get("critiques")
        if isinstance(raw_crit, dict):
            for k, v in raw_crit.items():
                nk = _norm_label(k)
                if nk is not None:
                    critiques[nk] = str(v)
        raw_rank = parsed.get("ranking")
        if isinstance(raw_rank, list):
            seen: list[str] = []
            for item in raw_rank:
                lbl = _norm_label(item)
                if lbl is not None and lbl not in seen:
                    seen.append(lbl)
            if seen:
                return critiques, seen
        elif isinstance(raw_rank, str):
            seen = []
            for tok in re.split(r"\s*[>,;/]\s*", raw_rank):
                lbl = _norm_label(tok)
                if lbl is not None and lbl not in seen:
                    seen.append(lbl)
            if seen:
                return critiques, seen

    # Handle truncated JSON where '"ranking": [...]' closed cleanly before '"critiques": {...' finished.
    m_arr = re.search(r'"ranking"\s*:\s*\[([^\]]+)\]', ranking_text)
    if m_arr:
        seen = []
        for raw_item in m_arr.group(1).split(","):
            lbl = _norm_label(raw_item)
            if lbl is not None and lbl not in seen:
                seen.append(lbl)
        if seen:
            return critiques, seen

    section = ""
    if "FINAL RANKING:" in ranking_text:
        section = ranking_text.split("FINAL RANKING:", 1)[1]
    else:
        m_sec = re.search(r"(?im)^ranking\s*:\s*(.+)$", ranking_text)
        if m_sec:
            section = m_sec.group(1)
    if section:
        seen = []
        for m in re.findall(r"\d+\.\s*(Response [A-Z])", section):
            if m in allowed and m not in seen:
                seen.append(m)
        if seen:
            return critiques, seen
        for m in re.findall(r"Response [A-Z]", section):
            if m in allowed and m not in seen:
                seen.append(m)
        if seen:
            return critiques, seen
        for tok in re.findall(r"\b([A-Z])\b", section):
            lbl = short_to_label.get(tok)
            if lbl is not None and lbl not in seen:
                seen.append(lbl)
        if seen:
            return critiques, seen
    return critiques, []


def aggregate_rankings(
    reviews: list[CouncilReview],
    opinions_by_role: dict[str, CouncilOpinion],
) -> list[dict]:
    """Aggregate peer ranks and promote deterministic verification strictly above majority vote."""
    positions: dict[str, list[int]] = defaultdict(list)
    for rev in reviews:
        for pos, label in enumerate(rev.parsed_ranking, start=1):
            role = rev.label_to_role.get(label)
            if role and role in opinions_by_role:
                positions[role].append(pos)

    n_roles = max(1, len(opinions_by_role))
    rows: list[dict] = []
    for role, op in opinions_by_role.items():
        pos_list = positions.get(role, [])
        avg_rank = (sum(pos_list) / len(pos_list)) if pos_list else float(n_roles)
        # Normalized confidence weight in (0, 1]: rank 1 -> 1.0, last rank -> ~1/n_roles.
        rank_conf = max(0.05, min(1.0, (n_roles + 1.0 - avg_rank) / n_roles))
        # Deterministic proof strictly dominates subjective peer vote.
        ver_tier = 2 if op.verified is True else (1 if op.verified is None else 0)
        if op.verified is True:
            eff_conf = max(0.75, rank_conf)
        elif op.verified is False:
            eff_conf = min(0.25, rank_conf * 0.4)
        else:
            eff_conf = rank_conf
        rows.append(
            {
                "role": role,
                "verified": op.verified,
                "verify_reason": op.verify_reason,
                "average_rank": round(avg_rank, 2),
                "rankings_count": len(pos_list),
                "confidence": round(eff_conf, 3),
                "_ver_tier": ver_tier,
            }
        )

    rows.sort(key=lambda r: (-r["_ver_tier"], r["average_rank"], r["role"]))
    for r in rows:
        r.pop("_ver_tier", None)
    return rows


def _is_degenerate_text(text: str) -> bool:
    """Detect obvious greedy repetition loops via L6 LZ compression ratio + unique-token entropy."""
    raw = (text or "").strip()
    toks = raw.split()
    if len(toks) < 6:
        return False
    unique_ratio = len(set(toks)) / len(toks)
    if unique_ratio < 0.25:
        return True
    return len(raw) >= 48 and lz_compression_ratio(raw) < 0.22


def _verify_opinion(
    role: str,
    text: str,
    *,
    kind: str = "fact",
    verifier: Callable[[str], bool | tuple[bool, str]] | None = None,
    forbidden_imports: list[str] | tuple[str, ...] | None = None,
) -> tuple[bool | None, str, tuple[str, ...]]:
    discs: list[str] = []
    if _is_degenerate_text(text):
        return False, "degenerate repetition loop", ("degenerate output",)
    # Content-based constraint verification on fenced Python code blocks (never keyed to role name).
    if forbidden_imports:
        code_blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text or "", flags=re.DOTALL | re.IGNORECASE)
        for blk in code_blocks:
            c_hits = check_code_constraints(blk, forbidden_imports)
            if c_hits:
                discs.extend(c_hits)
                return False, f"constraint violation: {'; '.join(c_hits)}", tuple(discs)
    # Content-based verification (never keyed to a hardcoded role name like "MATH" or "CODE").
    has_math_expr = any(tok in (text or "") for tok in ("=", "≈", "\\sqrt", "sqrt(", "\\frac"))
    if kind == "equation" or has_math_expr:
        found = audit_numeric_claims(text, rel_tol=0.002)
        for d in found:
            discs.append(
                f"{d['expr']}: claimed={d['claimed']:g} exact={d['exact']:.6g} (err={d['rel_err']*100:.2f}%)"
            )
        if discs:
            return False, f"numeric discrepancy: {'; '.join(discs)}", tuple(discs)

    vf = verifier
    if vf is None and kind == "code":
        vf = python_syntax_verifier()
    if vf is None:
        return None, "no deterministic verifier", tuple(discs)
    try:
        res = vf(text)
    except Exception as exc:
        return False, f"verifier error: {type(exc).__name__}: {exc}", tuple(discs)
    if isinstance(res, tuple):
        return bool(res[0]), str(res[1]), tuple(discs)
    return bool(res), ("verified" if res else "verifier rejected"), tuple(discs)


from core.feedback import council_scope, digest


@council_scope
def run_council(
    engine,
    query: str,
    *,
    roles: list[str] | tuple[str, ...] | None = None,
    chairman: str | None = None,
    kind: str = "fact",
    context: str = "",
    slot_id: str | None = None,
    verifier: Callable[[str], bool | tuple[bool, str]] | None = None,
    membrane: ZurekPointerMembrane | None = None,
    turn_ctx=None,
    introspection=None,
    code_chain=None,
    forbidden_imports: list[str] | tuple[str, ...] | None = None,
    max_new_tokens: int | None = None,
    cancel_event=None,
    on_token=None,
    scope: str = "council",
    seed: int = 42,
) -> CouncilResult:
    """Run a 4 GB-VRAM-friendly sequential 3-stage anonymized LLM Council with proof-first arbitration.

    When ``turn_ctx`` (or ``introspection`` / ``code_chain`` / ``membrane``) is provided, ALL 3 stages
    receive the unified briefing containing mission, constraints, checklist, ``I180_ANCHOR``,
    ``[R- FORBIDDEN]`` prior failures, ``CodeChain R+/R-``, ``Sigma`` conflicts, and ``[EXACT_VALUES]``.
    """
    from agent.router import strip_thinking

    table = getattr(getattr(engine, "residency", None), "role_table", {})
    def finding(peer, verdict, reason, answer):
        if turn_ctx is None:
            return
        old = turn_ctx.active_role
        turn_ctx.active_role = peer
        try:
            target = slot_id or "council"
            proof = digest([query, answer, reason])
            if verdict is True:
                turn_ctx.add_r_plus("council", target, reason, proof_sha=proof)
            elif verdict is False:
                turn_ctx.add_r_minus("council", target, reason, proof_sha=proof)
            else:
                turn_ctx.add_sigma("council", target, reason)
        finally:
            turn_ctx.active_role = old

    all_roles = list(roles) if roles else list(table.keys())
    if not all_roles:
        raise ValueError("No roles available to run council")

    eff_mem = membrane if membrane is not None else getattr(engine, "membrane", None)
    eff_forbidden = list(forbidden_imports or ())
    if not eff_forbidden and turn_ctx is not None and hasattr(turn_ctx, "forbidden_imports"):
        eff_forbidden = turn_ctx.forbidden_imports()

    # Build ONE shared cross-organ briefing for Stage 1, Stage 2, and Stage 3.
    brief_parts: list[str] = []
    if turn_ctx is not None and hasattr(turn_ctx, "render_council_brief"):
        brief_parts.append(
            turn_ctx.render_council_brief(
                introspection=introspection,
                code_chain=code_chain,
                membrane=eff_mem,
                last_event=context,
            )
        )
    else:
        if introspection is not None and turn_ctx is not None:
            anc = introspection.anchor_block(turn_ctx.session_id)
            if anc:
                brief_parts.append(anc)
        if code_chain is not None:
            rc = code_chain.render_r_context()
            if rc:
                brief_parts.append(f"[CODECHAIN R+/R-]\n{rc}")
        if eff_mem is not None:
            mb = eff_mem.render_for_role("COUNCIL", query=query)
            if mb:
                brief_parts.append(mb)
            if hasattr(eff_mem, "list_r_minus_notes"):
                err_notes = eff_mem.list_r_minus_notes(limit=None)
                if err_notes:
                    brief_parts.append("[R- FORBIDDEN — PREVIOUS FAILURES]\n" + "\n".join(f"- {e}" for e in err_notes))
        if context.strip():
            brief_parts.append(f"[BLOCKER EVENT]\n{context.strip()}")
    council_brief = "\n\n".join(p for p in brief_parts if p and p.strip())

    chair = chairman if (chairman and chairman in all_roles) else all_roles[0]
    # Stage 1 order puts chairman FIRST so reversed Stage 2 ends with chairman resident for Stage 3!
    stage1_order = [chair] + [r for r in all_roles if r != chair]
    stage2_order = list(reversed(stage1_order))
    role_history: list[str] = []

    def _note_role(r: str) -> None:
        role_history.append(r)

    def _gen(
        role: str,
        prompt: str,
        sub_scope: str,
        *,
        enable_thinking: bool | None = None,
        tok_limit: int | None = None,
    ) -> object:
        _note_role(role)
        base_mode = _is_base_model_role(engine, role)
        eff_think = (False if role == chair else None) if enable_thinking is None else enable_thinking
        eff_tokens = max_new_tokens if tok_limit is None else tok_limit
        if base_mode:
            # Base/non-instruct models (e.g. Jet-Nemotron-4B) loop on chat templates and meta-instructions.
            if kind == "code" and sub_scope == "s1":
                r_avoid = "\n".join(
                    f"# Avoid: {ln.lstrip('- ').strip()}"
                    for ln in prompt.splitlines()
                    if ln.lstrip().startswith("- [R-")
                )
                ctx_py = ""
                if "[FILE " in (context or ""):
                    raw_blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", context or "", flags=re.DOTALL | re.IGNORECASE)
                    if raw_blocks:
                        ctx_py = "\n\n".join(b.strip() for b in raw_blocks if b.strip()) + "\n\n"
                eff_prompt = (
                    f"# Task: {query}\n"
                    "# Pure Python standard library only (no numpy/scipy/pandas).\n"
                    + (f"{r_avoid}\n" if r_avoid else "")
                    + ctx_py
                    + "# Corrected pure Python stdlib implementation:\n"
                )
            elif kind == "code":
                eff_prompt = (
                    "Task: pure Python stdlib function (concise, no numpy).\n"
                    f"{prompt}\n"
                    "Solution:\n```python\n"
                )
            else:
                eff_prompt = (
                    "Answer concisely in 2-3 sentences.\n"
                    f"Problem: {query if sub_scope == 's1' else prompt}\n"
                    "Answer: "
                )
            rp = adaptive_repetition_penalty(prompt)
            gen_kw: dict = {
                "use_chat_template": False,
                "no_repeat_ngram_size": 5,
                "do_sample": False,
                **({"repetition_penalty": rp} if rp > 1.0 else {}),
            }
        else:
            eff_prompt = prompt
            gen_kw = {
                "use_chat_template": True,
                "enable_thinking": eff_think,
                "do_sample": False,
            }
        return engine.generate(
            role,
            eff_prompt,
            max_new_tokens=eff_tokens,
            scope=f"{scope}:{sub_scope}:{role}",
            cancel_event=cancel_event,
            on_token=on_token,
            **gen_kw,
        )

    # Auto-derive exact arithmetic proof from the question itself so Council never labels wrong mental math "(VERIFIED)".
    q_exact = _extract_query_exact_value(query)
    eff_verifier = verifier
    if eff_verifier is None and q_exact is not None and kind in ("equation", "fact"):
        eff_verifier = numeric_verifier(q_exact[1], rel_tol=1e-4)

    def _peer_brief_budget(peer_role: str, extra_chars: int = 0) -> int | None:
        res_mgr = getattr(engine, "residency", None)
        if res_mgr is None or not hasattr(res_mgr, "role_context_budget"):
            return None
        try:
            rb = res_mgr.role_context_budget(peer_role)
            mt = int(rb.get("max_tokens", 0) or 0)
            if mt <= 0:
                # Tight VRAM: NEVER return None (= unlimited!), fall back to a compact mission+R- budget.
                return 384
            return max(128, int(mt * 0.55) - (extra_chars // 3))
        except Exception:
            return 384

    # --- Stage 1: Independent first opinions (briefed within each peer's live KV budget via L2 knapsack) ---
    exact_hint_s1 = (
        f"[EXACT_EVALUATOR]: {q_exact[0]} = {q_exact[1]:.12g}\n\n"
        if q_exact is not None
        else ""
    )
    opinions: list[CouncilOpinion] = []
    for role in stage1_order:
        if cancel_event is not None and cancel_event.is_set():
            break
        if turn_ctx is not None and hasattr(turn_ctx, "render_council_brief"):
            s1_brief = turn_ctx.render_council_brief(
                introspection=introspection,
                code_chain=code_chain,
                membrane=eff_mem,
                last_event=context,
                token_budget=_peer_brief_budget(role, len(query) + len(exact_hint_s1) + 220),
            )
        else:
            s1_b_lim = _peer_brief_budget(role, len(query) + len(exact_hint_s1) + 220)
            s1_brief = council_brief[: (s1_b_lim * 3)] if (s1_b_lim is not None and len(council_brief) > s1_b_lim * 3) else council_brief
        ctx_block = f"{s1_brief}\n\n" if s1_brief else ""
        s1_prompt = (
            f"{ctx_block}"
            f"{exact_hint_s1}"
            f"{query}\n"
            "Answer concisely and accurately. Do NOT repeat any approach listed under [R- FORBIDDEN]. "
            "End with optional lines:\nAVOID: <what must not be repeated>\nNEXT: <exact next tool/fix step>"
        )
        gen = _gen(role, s1_prompt, "s1")
        cleaned = strip_thinking(gen.text) or gen.text.strip()
        is_base = _is_base_model_role(engine, role)
        if is_base and "### " in cleaned:
            cleaned = cleaned.split("### ", 1)[0].strip()
        if is_base and kind == "code" and cleaned and not cleaned.lstrip().startswith(("def ", "import ", "from ", "class ", "```", "#", '"""', "'''")):
            cleaned = "# " + cleaned
        ver, reason, discs = _verify_opinion(
            role,
            cleaned,
            kind=kind,
            verifier=eff_verifier,
            forbidden_imports=eff_forbidden,
        )
        if ver is not None:
            for check in discs or (reason,):
                finding(role, ver, check, cleaned)
        opinions.append(
            CouncilOpinion(
                role=role,
                text=cleaned,
                verified=ver,
                verify_reason=reason,
                discrepancies=discs,
                cached_tokens=int(getattr(gen, "cached_tokens", 0)),
                replayed_tokens=int((getattr(gen, "receipt", {}) or {}).get("replayed_tokens", 0)),
            )
        )

    if not opinions:
        return CouncilResult(
            query=query,
            chairman=chair,
            final_answer="Council cancelled before collecting any opinion.",
            opinions=(),
            reviews=(),
            aggregate_rankings=(),
            winner_role=chair,
            winner_verified=False,
            role_swaps=0,
            metadata={"cancelled": True},
        )

    opinions_by_role = {o.role: o for o in opinions}

    # --- Stage 2: Anonymized peer review in REVERSE order (minimizes VRAM swaps) ---
    reviews: list[CouncilReview] = []
    if len(opinions) >= 2:
        from itertools import permutations as _perms

        rng = random.Random(seed)
        for reviewer in stage2_order:
            if cancel_event is not None and cancel_event.is_set():
                break
            perm = list(opinions)
            rng.shuffle(perm)
            labels = [f"Response {chr(65 + i)}" for i in range(len(perm))]
            label_to_role = {lbl: op.role for lbl, op in zip(labels, perm)}
            resp_block = "\n\n".join(f"{lbl}:\n{op.text}" for lbl, op in zip(labels, perm))
            json_label_list = ", ".join(json.dumps(l) for l in labels)
            crit_fields = ", ".join(f'{json.dumps(l)}: "<short critique>"' for l in labels)
            if turn_ctx is not None and hasattr(turn_ctx, "render_council_brief"):
                short_brief = turn_ctx.render_council_brief(
                    introspection=introspection,
                    code_chain=code_chain,
                    membrane=eff_mem,
                    last_event=context,
                    token_budget=_peer_brief_budget(reviewer, len(query) + len(resp_block) + 220),
                )
            else:
                short_brief = council_brief
            review_prompt = (
                f"Question: {query}\n\n"
                + (f"Mission/R- constraints:\n{short_brief}\n\n" if short_brief else "")
                + f"Anonymized candidate responses:\n\n{resp_block}\n\n"
                "Evaluate accuracy, respect for [CONSTRAINTS] and [R- FORBIDDEN], and verifiability. "
                "Do NOT favor length. Rank all candidates from BEST to WORST.\n"
                f"Valid format example: {{\"ranking\": [{json_label_list}], \"critiques\": {{{crit_fields}}}}}"
            )
            # Fast constrained exact-permutation scoring (guarantees valid rankings, 0 <think> waste).
            exact_used = False
            raw_rev = ""
            crits: dict[str, str] = {}
            ranked: list[str] = []
            import math as _math
            if (hasattr(engine, "_handles") or getattr(engine, "supports_exact_choice", False)):
                choice_tok_budget = max(16, len(" > ".join(labels)) + 8)
                if len(labels) <= 4 or _math.factorial(len(labels)) <= 24:
                    perm_choices = [" > ".join(p) for p in _perms(labels)]
                    choice_prompt = (
                        f"{review_prompt}\n\n"
                        "Best-to-worst ranking (output ONLY the exact order): "
                    )
                    try:
                        gen_c = engine.generate(
                            reviewer,
                            choice_prompt,
                            max_new_tokens=choice_tok_budget,
                            scope=f"{scope}:s2_exact:{reviewer}",
                            cancel_event=cancel_event,
                            use_chat_template=False,
                            exact_choices=perm_choices,
                            on_token=on_token,
                            do_sample=False,
                        )
                        if (getattr(gen_c, "receipt", {}) or {}).get("mode") == "constrained_exact_choice":
                            _note_role(reviewer)
                            raw_rev = f"Ranking: {gen_c.text.strip()}"
                            crits, ranked = parse_ranking_strict(raw_rev, labels)
                            exact_used = bool(ranked)
                    except TypeError:
                        exact_used = False
                else:
                    # Pairwise exact-choice Copeland tournament in O(n^2) for arbitrarily many peers.
                    wins: dict[str, int] = {lbl: 0 for lbl in labels}
                    for i in range(len(labels)):
                        for j in range(i + 1, len(labels)):
                            la, lb = labels[i], labels[j]
                            pair_prompt = (
                                f"{review_prompt}\n\n"
                                f"Which single response is BETTER between {la} and {lb}? "
                            )
                            try:
                                gen_p = engine.generate(
                                    reviewer,
                                    pair_prompt,
                                    max_new_tokens=max(8, len(la) + len(lb)),
                                    scope=f"{scope}:s2_pair:{reviewer}:{i}_{j}",
                                    cancel_event=cancel_event,
                                    use_chat_template=False,
                                    exact_choices=[la, lb],
                                    on_token=on_token,
                                    do_sample=False,
                                )
                                if (getattr(gen_p, "receipt", {}) or {}).get("mode") == "constrained_exact_choice":
                                    winner_lbl = gen_p.text.strip()
                                    if winner_lbl in wins:
                                        wins[winner_lbl] += 1
                            except TypeError:
                                break
                    if sum(wins.values()) > 0:
                        _note_role(reviewer)
                        ranked = sorted(labels, key=lambda l: (-wins[l], l))
                        raw_rev = f"Ranking: {' > '.join(ranked)}"
                        exact_used = True

            if not exact_used:
                tmpl_est = max(64, len(json_label_list) + len(crit_fields) + 96)
                s2_budget = max(tmpl_est, int(max_new_tokens)) if max_new_tokens is not None else None
                gen = _gen(reviewer, review_prompt, "s2", enable_thinking=False, tok_limit=s2_budget)
                raw_rev = strip_thinking(gen.text) or gen.text.strip()
                crits, ranked = parse_ranking_strict(raw_rev, labels)
                if not ranked and not (cancel_event is not None and cancel_event.is_set()):
                    raw_prompt = f'{review_prompt}\nJSON:\n{{"ranking": ['
                    retry_est = max(32, len(json_label_list) + 24)
                    gen2 = engine.generate(
                        reviewer,
                        raw_prompt,
                        max_new_tokens=(min(retry_est, s2_budget) if s2_budget is not None else retry_est),
                        scope=f"{scope}:s2_raw:{reviewer}",
                        cancel_event=cancel_event,
                        use_chat_template=False,
                        on_token=on_token,
                        do_sample=False,
                    )
                    cand_rev = '{"ranking": [' + (strip_thinking(gen2.text) or gen2.text.strip())
                    crits2, ranked2 = parse_ranking_strict(cand_rev, labels)
                    if ranked2:
                        raw_rev, crits, ranked = cand_rev, crits2, ranked2
            if turn_ctx is not None and not (cancel_event is not None and cancel_event.is_set()):
                old_role = turn_ctx.active_role
                turn_ctx.active_role = reviewer
                try:
                    if ranked:
                        turn_ctx.add_r_plus("ranking", "format", "parsed ranking", proof_sha=digest(ranked))
                    else:
                        turn_ctx.add_r_minus("ranking", "format", "invalid peer ranking", proof_sha=digest(raw_rev))
                finally:
                    turn_ctx.active_role = old_role
            reviews.append(
                CouncilReview(
                    reviewer_role=reviewer,
                    raw_text=raw_rev,
                    critiques=crits,
                    parsed_ranking=tuple(ranked),
                    label_to_role=label_to_role,
                )
            )

    if turn_ctx is not None:
        # Disagreement on a scalar with a common unit is a conflict, not a verdict.
        answers = {o.role: o.text.strip() for o in opinions if o.verified is None}
        if len(answers) > 1 and all(re.fullmatch(r"[+-]?\d+(?:\.\d+)?", a) for a in answers.values()):
            from decimal import Decimal
            if len({Decimal(a) for a in answers.values()}) > 1:
                for peer in answers:
                    finding(peer, None, "Conflicting numeric answers from peers", answers[peer])
    agg = aggregate_rankings(reviews, opinions_by_role)
    winner_row = agg[0]
    winner_role = str(winner_row["role"])
    winner_op = opinions_by_role[winner_row["role"]]
    winner_conf = float(winner_row["confidence"])

    # Push winning proposal into ZurekPointerMembrane with rank-weighted variance sigma^2.
    eff_mem = membrane if membrane is not None else getattr(engine, "membrane", None)
    if eff_mem is not None and slot_id and winner_op.verified is not False:
        eff_var = max(0.02, min(0.95, 1.0 - winner_conf))
        eff_mem.propose(
            role=winner_role,
            slot_id=slot_id,
            kind=kind,
            content=winner_op.text,
            variance=eff_var,
            verified=(winner_op.verified is True),
        )

    # --- Stage 3: Chairman synthesis (proofs strictly override votes) ---
    op_lines = []
    for row in agg:
        op = opinions_by_role[row["role"]]
        v_tag = (
            "[VERIFIED]" if op.verified is True
            else ("[REJECTED BY VERIFIER]" if op.verified is False else "[UNVERIFIED]")
        )
        disc_txt = f"\nVerifier note: {op.verify_reason}" if op.verify_reason else ""
        op_lines.append(
            f"### {op.role} {v_tag} (avg_rank={row['average_rank']}, conf={row['confidence']}){disc_txt}\n{op.text}"
        )
    rev_lines = []
    for rv in reviews:
        rev_lines.append(f"- {rv.reviewer_role} ranked: {' > '.join(rv.parsed_ranking) or 'unparsed'}")

    exact_chair_block = (
        f"\n[EXACT_EVALUATOR — MANDATORY, OVERRIDES ALL OPINIONS]\n{q_exact[0]} = {q_exact[1]:.12g}\n"
        if q_exact is not None
        else ""
    )
    chair_brief = (
        turn_ctx.render_council_brief(
            introspection=introspection,
            code_chain=code_chain,
            membrane=eff_mem,
            last_event=context,
            token_budget=(
                _peer_brief_budget(chair, len(query) + sum(len(x) for x in op_lines) + 260)
                if len(opinions) >= 2
                else None
            ),
        )
        if (turn_ctx is not None and hasattr(turn_ctx, "render_council_brief"))
        else council_brief
    )
    chair_prompt = (
        f"You are the Chairman synthesizing an internal LLM Council.\n"
        f"Original problem: {query}\n"
        + (f"\n{chair_brief}\n" if chair_brief else "")
        + f"{exact_chair_block}\n"
        "Candidate opinions (ranked; deterministic verifier ALWAYS overrides peer votes):\n"
        + "\n\n".join(op_lines)
        + ("\n\nPeer rankings:\n" + "\n".join(rev_lines) if rev_lines else "")
        + "\n\nProduce ONE concise, accurate final answer or concrete next diagnostic step. "
        "Prefer [VERIFIED] opinions, reject any [REJECTED BY VERIFIER] claim and anything under [R- FORBIDDEN], "
        "copy verified numeric values verbatim WITHOUT rounding (e.g. keep 12.345, do NOT round to 12.35), "
        "NEVER write '(VERIFIED)' unless marked [VERIFIED] or proven by [EXACT_EVALUATOR], "
        "explicitly flag anything still unverified, and end with:\n"
        "AVOID: <specific failed pattern not to repeat>\n"
        "NEXT: <concrete next edit/test step>"
    )
    if cancel_event is not None and cancel_event.is_set():
        final_answer = winner_op.text
    else:
        s3_gen = _gen(chair, chair_prompt, "s3")
        final_answer = strip_thinking(s3_gen.text) or s3_gen.text.strip()

    avoid_rule, next_action = _extract_actionable_directives(final_answer)

    # Hard proof-first guard: never ship a hallucinated "(VERIFIED)" tag or wrong mental arithmetic over exact_eval.
    any_verified = any(o.verified is True for o in opinions) or (q_exact is not None)
    if not any_verified and re.search(r"(?i)\(\s*verified\s*\)", final_answer):
        final_answer = re.sub(r"(?i)\(\s*verified\s*\)", "(UNVERIFIED)", final_answer)
    if q_exact is not None:
        expr_q, exact_q = q_exact
        exact_ok, _ = numeric_verifier(exact_q, rel_tol=1e-4)(final_answer)
        if not exact_ok:
            finding(chair, False, f"exact value mismatch for {expr_q}", final_answer)
            final_answer = (
                f"{exact_q:.12g} (exact: {expr_q} = {exact_q:.12g})\n"
                f"[EXACT_EVALUATOR override — peer opinions rejected]"
            )
            winner_verified = True
        else:
            winner_verified = winner_op.verified
    else:
        winner_verified = winner_op.verified

    if final_answer != winner_op.text and (eff_verifier is not None or kind == "code" or "=" in final_answer):
        result, detail, issues = _verify_opinion(chair, final_answer, kind=kind,
                                               verifier=eff_verifier, forbidden_imports=eff_forbidden)
        if result is not None:
            for issue in issues or (detail,):
                finding(chair, result, issue, final_answer)
            winner_verified = result
            if not result and winner_op.verified is True:
                final_answer, winner_verified = winner_op.text, True
    if final_answer != winner_op.text and eff_verifier is None and kind != "code" and q_exact is None:
        if winner_verified is True:
            winner_verified = None
    role_swaps = sum(1 for i in range(1, len(role_history)) if role_history[i] != role_history[i - 1])
    return CouncilResult(
        query=query,
        chairman=chair,
        final_answer=final_answer,
        opinions=tuple(opinions),
        reviews=tuple(reviews),
        aggregate_rankings=tuple(agg),
        winner_role=winner_role,
        winner_verified=winner_verified,
        role_swaps=role_swaps,
        metadata={
            "stage1_order": stage1_order,
            "stage2_order": stage2_order,
            "slot_id": slot_id,
            "brief_injected": bool(council_brief),
            "r_minus_seen": (len(turn_ctx.r_minus_entries()) if turn_ctx is not None else 0),
            "avoid_rule": avoid_rule,
            "next_action": next_action,
            **({"exact_evaluator": {"expr": q_exact[0], "value": q_exact[1]}} if q_exact is not None else {}),
        },
    )
