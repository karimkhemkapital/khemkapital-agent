"""Contrat d'état unifié par tour (``TurnContext``) partagé entre Agent, I180, CodeChain, Membrane et Conseil.

Chemin:
    FractalAgent._build_turn_context() -> TurnContext.create() -> Feedback.attach(ctx)
        <- Outils / QualityGates / Terminal / CodeChain / Council / Introspection / Safeguards
        -> RRecord (R+ / R- / Sigma) -> Feedback.publish()
        -> render_brief() / render_council_brief() (Knapsack L2 vers les prompts LLM_1 / LLM_2 / Council)

Contrats:
    - ``add_r_plus()`` sans ``proof_sha`` est automatiquement rétrogradé en ``Sigma`` (aucune validation sans preuve).
    - Identité de déduplication: rid = SHA256(role|polarity|source|target|symptom)[:32].
    - Un nouveau ``R+`` sur le même (role, source, target) désactive les signaux antérieurs tout en conservant l'historique.
    - ``constraints`` et ``exact_values`` sont extraits de façon déterministe (0 token LLM).

Math:
    - Sélection du brief du Conseil via Knapsack glouton (priorité / coût tokens) sous ``token_budget`` (L2).
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass, field


from core.alloc import ContextItem, knapsack_select

_FILE_TARGET_RE = re.compile(r"\b([\w\-]+\.(?:py|ipynb|js|ts|csv|tsv|xlsx|parquet|json|md|txt))\b", re.IGNORECASE)
_STDLIB_RE = re.compile(r"(?i)\b(?:stdlib(?:\s+(?:pure|only|uniquement))?|python\s+pur|pure\s+python|python\s+standard(?:\s+uniquement)?)\b")
_NO_NUMPY_RE = re.compile(r"(?i)\b(?:sans|no|without|ni)\s+numpy\b")
_NO_SCIPY_RE = re.compile(r"(?i)\b(?:sans|no|without|ni)\s+scipy\b")
_NO_PANDAS_RE = re.compile(r"(?i)\b(?:sans|no|without|ni)\s+pandas\b")
_TEST_REQ_RE = re.compile(r"(?i)\b(?:test|tests|test_\w+|\w+_test\.py|teste[rz]?|verify(?:ing|ies|ied)?|v[eé]rifie[rz]?|assert|pytest|unittest|prouve[rz]?|conservation)\b")
_SOURCE_REQ_RE = re.compile(r"(?i)\b(?:source|r[eé]f[eé]rence|th[eè]se|article|arxiv|doi|pickands|enregistre[rz]?\s+la\s+r[eé]f)\b")
_TENSION_REQ_RE = re.compile(r"(?i)\b(?:tension|conflit|limite\s+th[eé]orique|mise\s+en\s+garde|sigma)\b")
_NB_REQ_RE = re.compile(r"(?i)(?:\.ipynb|notebooks/|cartograph)")
_CREATE_REQ_RE = re.compile(r"(?i)\b(?:create|write|generate|build|implement|nouveau\s+module|cr[eé]e[rz]?|[eé]cri[rs]|construi[rs]|impl[eé]mente[rz]?)\b")


def extract_mission_constraints(goal: str) -> dict[str, object]:
    """Deterministically extract hard constraints and deliverables from ``goal`` (0 LLM tokens)."""
    txt = str(goal or "")
    forbidden_imports: list[str] = []
    if _STDLIB_RE.search(txt):
        for lib in ("numpy", "scipy", "pandas", "matplotlib", "torch"):
            if lib not in forbidden_imports:
                forbidden_imports.append(lib)
    if _NO_NUMPY_RE.search(txt) and "numpy" not in forbidden_imports:
        forbidden_imports.append("numpy")
    if _NO_SCIPY_RE.search(txt) and "scipy" not in forbidden_imports:
        forbidden_imports.append("scipy")
    if _NO_PANDAS_RE.search(txt) and "pandas" not in forbidden_imports:
        forbidden_imports.append("pandas")

    all_files = list(dict.fromkeys(_FILE_TARGET_RE.findall(txt)))
    py_targets = [f for f in all_files if f.lower().endswith(".py") and not f.lower().startswith("test_")]
    nb_targets = [f for f in all_files if f.lower().endswith(".ipynb")]
    table_targets = [f for f in all_files if f.lower().endswith((".csv", ".tsv", ".xlsx", ".parquet"))]

    return {
        "stdlib_only": bool(_STDLIB_RE.search(txt)),
        "forbidden_imports": forbidden_imports,
        "requires_code_write": bool(_CREATE_REQ_RE.search(txt) and py_targets),
        "requires_tests": bool(_TEST_REQ_RE.search(txt)),
        "requires_source": bool(_SOURCE_REQ_RE.search(txt)),
        "requires_tension": bool(_TENSION_REQ_RE.search(txt)),
        "requires_map": bool(_NB_REQ_RE.search(txt)),
        "py_targets": py_targets,
        "nb_targets": nb_targets,
        "table_targets": table_targets,
    }


@dataclass
class RRecord:
    """One unified ``R+`` / ``R-`` / ``Sigma`` entry shared across I180, CodeChain, Membrane & Council."""

    rid: str
    polarity: str          # "R+" | "R-" | "Sigma"
    source: str            # "gate" | "terminal" | "tool" | "truncation" | "numeric" | "evidence" | "security" | "codechain" | "council" | "i180"
    target: str
    symptom: str
    avoid_rule: str = ""
    proof_sha: str = ""
    count: int = 1
    active: bool = True
    ts: float = field(default_factory=time.time)
    role: str = ""

    def to_compact_line(self, *, max_symptom_chars: int | None = None) -> str:
        tag = f"[{self.polarity} {self.source}" + (f" x{self.count}" if self.count > 1 else "") + "]"
        tgt = f" {self.target}:" if self.target else ""
        rule = f" -> AVOID: {self.avoid_rule}" if self.avoid_rule else ""
        sym = self.symptom if (max_symptom_chars is None or len(self.symptom) <= max_symptom_chars) else (self.symptom[:max_symptom_chars].rstrip() + "...")
        return f"- {tag}{tgt} {sym}{rule}"

    def to_dict(self) -> dict:
        return {
            "id": self.rid,
            "role": self.role,
            "polarity": self.polarity,
            "source": self.source,
            "target": self.target,
            "symptom": self.symptom,
            "avoid_rule": self.avoid_rule,
            "proof_sha": self.proof_sha,
            "count": self.count,
            "active": self.active,
        }


@dataclass
class TurnContext:
    """Single source of truth for one agent turn across all local organs."""

    session_id: str
    turn_id: str
    mission: str
    constraints: dict[str, object] = field(default_factory=dict)
    r_entries: list[RRecord] = field(default_factory=list)
    exact_values: list[str] = field(default_factory=list)
    edited_code_files: list[str] = field(default_factory=list)
    blueprinted_paths: set[str] = field(default_factory=set)
    active_target: str | None = None
    guard_key: str = ""
    council_runs: list[dict] = field(default_factory=list)
    failure_streak_by_target: dict[str, int] = field(default_factory=dict)
    trunc_streak_by_target: dict[str, int] = field(default_factory=dict)
    checklist_ids: dict[str, str] = field(default_factory=dict)
    active_role: str = ""
    feedback: object = field(default=None, repr=False, compare=False)

    @classmethod
    def create(cls, session_id: str, turn_id: str, mission: str, *, guard_key: str = "") -> TurnContext:
        return cls(
            session_id=str(session_id),
            turn_id=str(turn_id),
            mission=" ".join(str(mission or "").split()),
            constraints=extract_mission_constraints(mission),
            guard_key=guard_key or f"{session_id}:t{turn_id}",
        )

    def forbidden_imports(self) -> list[str]:
        raw = self.constraints.get("forbidden_imports")
        return [str(x) for x in raw] if isinstance(raw, list) else []

    def add_exact_value(self, entry: str) -> None:
        val = str(entry or "").strip()
        if val and val not in self.exact_values:
            self.exact_values.append(val)

    def _add_r(
        self,
        polarity: str,
        source: str,
        target: str,
        symptom: str,
        *,
        avoid_rule: str = "",
        proof_sha: str = "",
    ) -> RRecord:
        norm_tgt = str(target or "").strip().replace("\\", "/")
        norm_sym = " ".join(str(symptom or "").split())
        if polarity == "R+" and not proof_sha:
            polarity = "Sigma"
        key_src = f"{self.active_role}|{polarity}|{source}|{norm_tgt}|{norm_sym}"
        rid = hashlib.sha256(key_src.encode('utf-8', errors='replace')).hexdigest()[:32]
        for previous in self.r_entries:
            if (previous.role, previous.source, previous.target) == (self.active_role, source, norm_tgt):
                if previous.polarity == "R+" or polarity == "R+":
                    previous.active = False
        for rec in self.r_entries:
            if rec.rid == rid:
                rec.count += 1
                rec.active = True
                if avoid_rule:
                    rec.avoid_rule = avoid_rule
                if proof_sha:
                    rec.proof_sha = proof_sha
                if self.feedback:
                    self.feedback.publish(self, rec)
                return rec
        rec = RRecord(
            role=self.active_role,
            rid=rid,
            polarity=polarity,
            source=source,
            target=norm_tgt,
            symptom=norm_sym,
            avoid_rule=avoid_rule,
            proof_sha=proof_sha,
        )
        self.r_entries.append(rec)
        if self.feedback:
            self.feedback.publish(self, rec)
        return rec

    def add_r_plus(self, source: str, target: str, note: str, *, proof_sha: str = "") -> RRecord:
        return self._add_r("R+", source, target, note, proof_sha=proof_sha)

    def add_r_minus(
        self,
        source: str,
        target: str,
        symptom: str,
        *,
        avoid_rule: str = "",
        proof_sha: str = "",
        bump_streak: bool = True,
    ) -> RRecord:
        rec = self._add_r("R-", source, target, symptom, avoid_rule=avoid_rule, proof_sha=proof_sha)
        if bump_streak:
            tk = str(target or "global").strip() or "global"
            if source == "truncation":
                self.trunc_streak_by_target[tk] = self.trunc_streak_by_target.get(tk, 0) + 1
            else:
                self.failure_streak_by_target[tk] = self.failure_streak_by_target.get(tk, 0) + 1
        return rec

    def add_sigma(self, source: str, target: str, note: str, *, avoid_rule: str = "") -> RRecord:
        return self._add_r("Sigma", source, target, note, avoid_rule=avoid_rule)

    def clear_streak(self, target: str = "") -> None:
        if target:
            self.failure_streak_by_target.pop(target, None)
            self.trunc_streak_by_target.pop(target, None)
        else:
            self.failure_streak_by_target.clear()
            self.trunc_streak_by_target.clear()

    def r_minus_entries(self, *, active_only: bool = True) -> list[RRecord]:
        return [r for r in self.r_entries if r.polarity == "R-" and (not active_only or r.active)]

    def sigma_entries(self, *, active_only: bool = True) -> list[RRecord]:
        return [r for r in self.r_entries if r.polarity == "Sigma" and (not active_only or r.active)]

    def r_plus_entries(self, *, active_only: bool = True) -> list[RRecord]:
        return [r for r in self.r_entries if r.polarity == "R+" and (not active_only or r.active)]

    def populate_default_checklist(
        self,
        introspection,
        *,
        enforce_code_chain: bool = True,
        workspace_root: str | None = None,
    ) -> list[dict]:
        """Populate concrete proof-gated checklist tasks in ``introspection`` from ``constraints``."""
        from pathlib import Path as _Path

        ws = _Path(workspace_root).resolve() if workspace_root else None
        created: list[dict] = []
        existing_ids = {str(it.get("id")) for it in introspection.open_tasks(self.session_id)}

        def _ensure(tid: str, title: str) -> None:
            full_id = f"t{self.turn_id}_{tid}"
            self.checklist_ids[tid] = full_id
            if full_id not in existing_ids:
                created.append(introspection.add_task(self.session_id, title, task_id=full_id))

        if enforce_code_chain and self.constraints.get("requires_map"):
            _ensure("map", "Cartograph notebooks/code via chain_map")
        for tbl in (self.constraints.get("table_targets") or []):
            _ensure(f"profile:{tbl}", f"Profile table {tbl} via profile_table")
        for pyf in (self.constraints.get("py_targets") or []):
            if self.constraints.get("requires_code_write"):
                is_existing = ws is not None and (ws / pyf).is_file()
                stem = _Path(pyf).stem
                if enforce_code_chain and not is_existing:
                    _ensure(f"bp:{pyf}", f"Seal blueprint for {pyf} (once)")
                if is_existing:
                    _ensure(f"write:{pyf}", f"Fix {pyf} in-place using edit_file (keep existing function names)")
                else:
                    _ensure(f"write:{pyf}", f"Implement {pyf} matching blueprint & constraints")
                if self.constraints.get("requires_tests"):
                    _ensure(f"test:{pyf}", f"Create & run test_{stem}.py via terminal (import {stem}, stdlib only, real asserts)")
        if enforce_code_chain and self.constraints.get("requires_source"):
            _ensure("source", "Register & link source card (chain_register_source / chain_link_source)")
        if enforce_code_chain and self.constraints.get("requires_tension"):
            _ensure("sigma", "Link theoretical tension/limit as relation=-1 (Sigma)")
        return created

    def mark_done(self, introspection, short_id: str, evidence: str) -> None:
        full_id = self.checklist_ids.get(short_id)
        if not full_id:
            return
        try:
            introspection.complete_task(self.session_id, full_id, evidence=evidence)
        except Exception:
            pass

    def open_checklist(self, introspection) -> list[dict]:
        """Return only this turn's still-open checklist items."""
        turn_ids = set(self.checklist_ids.values())
        if not turn_ids:
            return []
        return [it for it in introspection.open_tasks(self.session_id) if str(it.get("id")) in turn_ids]

    def render_brief(
        self,
        *,
        max_chars: int | None = None,
        token_budget: int | None = None,
        tokenizer=None,
        introspection=None,
        code_chain=None,
    ) -> str:
        """L2 knapsack-allocated context block keeping constraints, exact values, R-, Sigma & CodeChain aligned.

        When both ``max_chars`` and ``token_budget`` are ``None``, returns ALL sections verbatim (0 truncation).
        """
        def _est(s: str) -> int:
            if tokenizer is not None:
                try:
                    return max(1, len(tokenizer.encode(s, add_special_tokens=False)))
                except Exception:
                    pass
            return max(1, (len(s) + 2) // 3)

        eff_budget = token_budget
        if eff_budget is None and max_chars is not None and int(max_chars) > 0:
            eff_budget = max(1, int(max_chars) // 3)

        items: list[ContextItem] = []
        forb = self.forbidden_imports()
        if forb:
            t_c = f"[CONSTRAINTS] forbidden_imports={forb} (write concise minimal Python)"
            items.append(ContextItem("constraints", t_c, priority=100, cost_tokens=_est(t_c), required=True))
        if self.exact_values:
            t_e = "[EXACT_VALUES]\n" + "\n".join(f"- {v}" for v in self.exact_values)
            items.append(ContextItem("exact", t_e, priority=95, cost_tokens=_est(t_e), required=True))
        for r in self.r_plus_entries():
            line = "[R+ OBSERVED] " + r.to_compact_line()
            items.append(ContextItem("positive_" + r.rid, line, priority=75, cost_tokens=_est(line)))
        r_min = self.r_minus_entries()
        if r_min:
            t_r = "[R- AVOID — DO NOT REPEAT]\n" + "\n".join(r.to_compact_line() for r in r_min)
            items.append(ContextItem("r_minus", t_r, priority=90, cost_tokens=_est(t_r), required=False))
        sig = self.sigma_entries()
        if sig:
            t_s = "[SIGMA CONFLICTS]\n" + "\n".join(r.to_compact_line() for r in sig)
            items.append(ContextItem("sigma", t_s, priority=80, cost_tokens=_est(t_s)))
        if introspection is not None:
            open_items = self.open_checklist(introspection)
            if open_items:
                t_ck = "[CHECKLIST OPEN] " + "; ".join(f"{it['id']}: {it['title']}" for it in open_items)
                items.append(ContextItem("checklist", t_ck, priority=70, cost_tokens=_est(t_ck)))
        if code_chain is not None:
            rc = code_chain.render_r_context(active_target=self.active_target)
            if rc:
                items.append(ContextItem("codechain", rc, priority=60, cost_tokens=_est(rc)))
        selected = knapsack_select(items, eff_budget, estimate_fn=_est)
        text = "\n".join(txt for _it, txt in selected)
        if max_chars is not None and int(max_chars) > 0 and len(text) > int(max_chars):
            return text[: int(max_chars)].rstrip() + "\n...[truncated]"
        return text

    def render_council_brief(
        self,
        *,
        introspection=None,
        code_chain=None,
        membrane=None,
        last_event: str = "",
        token_budget: int | None = None,
        tokenizer=None,
    ) -> str:
        """Full cross-organ briefing passed to ALL 3 Stages of ``run_council()`` (L2 knapsack when bounded)."""
        def _est(s: str) -> int:
            if tokenizer is not None:
                try:
                    return max(1, len(tokenizer.encode(s, add_special_tokens=False)))
                except Exception:
                    pass
            return max(1, (len(s) + 2) // 3)

        items: list[ContextItem] = []
        t_m = f"[MISSION]\n{self.mission}"
        items.append(ContextItem("mission", t_m, priority=100, cost_tokens=_est(t_m), required=True))
        forb = self.forbidden_imports()
        if forb or self.constraints.get("requires_tests") or self.constraints.get("requires_source"):
            t_c = (
                "[CONSTRAINTS] "
                f"stdlib_only={bool(self.constraints.get('stdlib_only'))} "
                f"forbidden_imports={forb} "
                f"tests_required={bool(self.constraints.get('requires_tests'))} "
                f"source_required={bool(self.constraints.get('requires_source'))}"
            )
            items.append(ContextItem("constraints", t_c, priority=98, cost_tokens=_est(t_c), required=True))
        if introspection is not None:
            anc = introspection.anchor_block(self.session_id)
            if anc:
                items.append(ContextItem("anchor", anc, priority=92, cost_tokens=_est(anc)))
        if self.exact_values:
            t_e = "[EXACT_VALUES — MANDATORY VERBATIM]\n" + "\n".join(f"- {v}" for v in self.exact_values)
            items.append(ContextItem("exact", t_e, priority=95, cost_tokens=_est(t_e), required=True))
        r_min = self.r_minus_entries()
        if r_min:
            t_r = (
                "[R- FORBIDDEN — PREVIOUS FAILURES, DO NOT REPEAT]\n"
                + "\n".join(r.to_compact_line() for r in r_min)
            )
            items.append(ContextItem("r_minus", t_r, priority=90, cost_tokens=_est(t_r)))
        sig = self.sigma_entries()
        if sig:
            t_s = "[SIGMA CONFLICTS]\n" + "\n".join(r.to_compact_line() for r in sig)
            items.append(ContextItem("sigma", t_s, priority=80, cost_tokens=_est(t_s)))
        r_pl = self.r_plus_entries()
        if r_pl:
            t_p = "[R+ VERIFIED SO FAR]\n" + "\n".join(r.to_compact_line() for r in r_pl)
            items.append(ContextItem("r_plus", t_p, priority=65, cost_tokens=_est(t_p)))
        if code_chain is not None:
            rc = code_chain.render_r_context(active_target=self.active_target)
            if rc:
                t_cc = f"[CODECHAIN R+/R-]\n{rc}"
                items.append(ContextItem("codechain", t_cc, priority=60, cost_tokens=_est(t_cc)))
        if membrane is not None:
            # Top semantically-relevant pointers for Council (never dump 100+ raw notebook cell cards).
            mb = membrane.render_for_role("COUNCIL", query=self.mission, limit=6)
            if mb:
                items.append(ContextItem("membrane", mb, priority=50, cost_tokens=_est(mb)))
            err_notes = getattr(membrane, "list_r_minus_notes", None)
            if callable(err_notes):
                persisted = err_notes(limit=None)
                if persisted:
                    t_pr = "[MEMBRANE R- PERSISTED]\n" + "\n".join(f"- {e}" for e in persisted)
                    items.append(ContextItem("persisted_r_minus", t_pr, priority=75, cost_tokens=_est(t_pr)))
        if last_event:
            t_ev = f"[BLOCKER EVENT]\n{last_event}"
            items.append(ContextItem("event", t_ev, priority=88, cost_tokens=_est(t_ev)))
        selected = knapsack_select(items, token_budget, estimate_fn=_est)
        return "\n\n".join(txt for _it, txt in selected)

    def summary(self) -> dict:
        return {
            "turn_id": self.turn_id,
            "constraints": dict(self.constraints),
            "r_plus_count": len(self.r_plus_entries()),
            "r_minus_count": len(self.r_minus_entries()),
            "sigma_count": len(self.sigma_entries()),
            "exact_values_count": len(self.exact_values),
            "council_runs": len(self.council_runs),
            "active_target": self.active_target,
        }
