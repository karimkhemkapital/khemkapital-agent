"""Pont unifié vers le runtime officiel ``introspection_180`` (machine à états S0->S11).

Chemin:
    FractalAgent / CLI / API / UI -> IntrospectionController
        -> introspection_180.Runtime (SQLite WAL: sessions, suspended, events, lessons, calls)
        -> Feedback (self.feedback) -> SQLite / CodeChain / Membrane
        -> should_escalate_council() -> run_council() -> apply_council_reversal() (S4/S5/S6 -> S10)
        -> finalize() (S11) -> ZurekPointerMembrane.propose(verified=True)

Contrats:
    - ``record_failure()`` écrit une seule fois vers TurnContext (ou directement Membrane/CodeChain si absent).
    - Isolation multi-contrôleurs: ``anchor_block``, ``record_failure``, ``record_step_outcome`` et
      ``control('failure')`` vérifient ``ctx.feedback is self.feedback``.
    - Circuit-breaker Conseil: au plus 1 exécution de Conseil par clé de blocage / tour.
    - ``complete_task()`` exige une preuve concrète non vide (len >= 3).
    - ``invalidate()`` rétracte immédiatement la leçon correspondante dans la Membrane.

Math:
    - Alarme d'échec: len(failures) >= 2 -> état S5 (déblocage vers S10 via retournement 180°).
    - Escalade économique sur Sigma: economical(role, role_uncertainty(role)) = p * 120 > latency_p90_s.
    - Compteurs de boucles causales: R+ = #{sign == +1}, R- = #{sign == -1} dans le graphe signé.
"""

from __future__ import annotations

import json
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from introspection_180 import PROMPT as I180_PROMPT, QUESTION as I180_QUESTION, SCHEMA as I180_SCHEMA, Runtime as _UpstreamRuntime
from introspection_180.causal_graph import graph as build_causal_matrix
from introspection_180.evidence import arithmetic as exact_arithmetic, pytest_result as _upstream_pytest_result
from introspection_180.loop_detector import CONTROL as CONTROL_TOOL
from introspection_180.memory import key as _i180_key

I180_VERSION = "i180-official-bridge-1"

_SKILL_ROOT = (Path(__file__).resolve().parent.parent / "skills" / "introspection-180").resolve()


def parse_pytest_result(tool_name: str, args: dict | None, result: Any, status: str | None = None) -> dict | None:
    """Delegate directly to the official ``introspection_180.evidence.pytest_result`` parser."""
    return _upstream_pytest_result({
        "tool_name": tool_name,
        "args": args or {},
        "result": result,
        "status": status,
    })


def read_i180_skill(file_path: str = "SKILL.md") -> str:
    """Safely read ``SKILL.md`` or any reference guide inside ``skills/introspection-180/``."""
    rel = (file_path or "SKILL.md").replace("\\", "/").lstrip("/")
    if not rel:
        rel = "SKILL.md"
    target = (_SKILL_ROOT / rel).resolve()
    if _SKILL_ROOT not in target.parents and target != _SKILL_ROOT:
        raise ValueError(f"Path outside introspection-180 skill directory: {file_path}")
    if not target.is_file():
        # Allow bare guide filename (e.g. "protocole-fr.md") inside references/.
        alt = (_SKILL_ROOT / "references" / rel).resolve()
        if _SKILL_ROOT in alt.parents and alt.is_file():
            target = alt
        else:
            raise FileNotFoundError(f"Skill guide not found: {file_path}")
    return target.read_text(encoding="utf-8", errors="replace")


def list_i180_guides() -> list[str]:
    """List available ``introspection-180`` skill documents relative to ``skills/introspection-180/``."""
    if not _SKILL_ROOT.exists():
        return []
    return sorted(p.relative_to(_SKILL_ROOT).as_posix() for p in _SKILL_ROOT.rglob("*.md"))


def _norm_path(raw: str) -> str:
    try:
        return str(Path(raw).resolve()).lower()
    except Exception:
        return str(raw or "").strip().lower()


def _extract_target_path(args: dict | None) -> str:
    a = args if isinstance(args, dict) else {}
    return str(a.get("path") or a.get("file_path") or a.get("target") or "").strip()


_UPSTREAM_TOOL_MAP = {
    "eval_math": "search_files",
    "list_dir": "list_files",
    "glob": "list_files",
    "grep": "search_files",
    "profile_table": "search_files",
    "vault_search": "search_files",
    "vault_read": "read_file",
    "read_symbol": "read_file",
    "read_notebook_cell": "read_file",
    "chain_map": "search_files",
    "chain_blueprint": "search_files",
    "chain_amend": "search_files",
    "chain_verify": "search_files",
    "chain_trace": "search_files",
    "chain_register_source": "search_files",
    "chain_link_source": "search_files",
}


def _upstream_tool_name(name: str) -> str:
    return _UPSTREAM_TOOL_MAP.get(str(name), str(name))


def _normalize_tool_result(result: Any) -> tuple[Any, str]:
    """Convert plain tool string outputs into structured status + result for upstream runtime."""
    if isinstance(result, dict):
        failed = (result.get("error") or result.get("ok") is False or result.get("success") is False
                  or str(result.get("status", "")).lower() in ("error", "failed", "blocked", "failure")
                  or any(result.get(k, 0) not in (0, "0") for k in ("exit_code", "returncode", "return_code")))
        return result, "error" if failed else "ok"
    if isinstance(result, str):
        stripped = result.strip()
        if stripped.startswith(("Tool error", "Unknown tool")):
            return {"error": stripped, "output": result}, "error"
        if stripped.startswith("Blocked:"):
            return {"error": stripped}, "blocked"
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                return _normalize_tool_result(obj)
        except Exception:
            pass
        return {"content": result, "text": result, "output": result}, "ok"
    return {"output": str(result)}, "ok"


@dataclass
class LessonRecord:
    lesson_id: str
    case_id: str
    root: str
    opposite: str
    strategy: str
    test: str
    r_plus_count: int
    r_minus_count: int
    proof_binding: str
    status: str = "valid"      # "valid" | "invalid"
    slot_id: str = ""
    created_at: float = field(default_factory=time.time)


class IntrospectionController:
    """Full lifecycle controller backed by the official ``introspection_180.Runtime`` + Obsidian."""

    def __init__(
        self,
        membrane=None,
        *,
        state_dir: str | Path | None = None,
        platform: str = "local",
        sender_id: str = "local",
        code_chain=None,
    ):
        self._lock = threading.RLock()
        self.membrane = membrane
        self.code_chain = code_chain
        self._platform = str(platform)
        self._sender_id = str(sender_id)
        self._tmpdir: tempfile.TemporaryDirectory | None = None

        if state_dir is not None:
            resolved = Path(state_dir)
        elif membrane is not None and getattr(membrane, "vault_dir", None) is not None:
            resolved = Path(membrane.vault_dir) / ".i180"
        else:
            self._tmpdir = tempfile.TemporaryDirectory(prefix="i180_mem_")
            resolved = Path(self._tmpdir.name)

        self.state_dir = resolved
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._rt = _UpstreamRuntime(self.state_dir)
        from core.feedback import Feedback
        self.feedback = Feedback(self)
        self._meta_path = self.state_dir / "bridge_meta.json"
        self._sessions: dict[str, dict] = {}
        self._lessons: dict[str, LessonRecord] = {}
        self._load_meta()

    def _load_meta(self) -> None:
        if not self._meta_path.exists():
            return
        try:
            raw = json.loads(self._meta_path.read_text(encoding="utf-8"))
            self._sessions = raw.get("sessions", {}) if isinstance(raw.get("sessions"), dict) else {}
            for lid, item in (raw.get("lessons") or {}).items():
                self._lessons[str(lid)] = LessonRecord(**item)
        except Exception:
            self._sessions = {}
            self._lessons = {}

    def _save_meta(self) -> None:
        try:
            payload = {
                "sessions": self._sessions,
                "lessons": {
                    lid: {
                        "lesson_id": r.lesson_id,
                        "case_id": r.case_id,
                        "root": r.root,
                        "opposite": r.opposite,
                        "strategy": r.strategy,
                        "test": r.test,
                        "r_plus_count": r.r_plus_count,
                        "r_minus_count": r.r_minus_count,
                        "proof_binding": r.proof_binding,
                        "status": r.status,
                        "slot_id": r.slot_id,
                        "created_at": r.created_at,
                    }
                    for lid, r in self._lessons.items()
                },
            }
            self._meta_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    def _sess_meta(self, session_id: str) -> dict:
        return self._sessions.setdefault(str(session_id), {"turn_id": "1", "full_goal": "", "inspected": []})

    def _turn_kw(self, session_id: str, turn_id: str | None = None) -> dict:
        meta = self._sess_meta(session_id)
        tid = str(turn_id if turn_id is not None else meta.get("turn_id", "1"))
        return {
            "session_id": str(session_id),
            "turn_id": tid,
            "platform": self._platform,
            "sender_id": self._sender_id,
        }

    def _ensure_active(self, session_id: str, goal: str = "active task", turn_id: str | None = None) -> None:
        sid = str(session_id)
        ident = _i180_key((self._rt.namespace, sid))
        if ident not in self._rt.active:
            self.start_turn(sid, self._sess_meta(sid).get("full_goal") or goal, turn_id=turn_id or "1")

    def start_turn(
        self,
        session_id: str,
        goal: str,
        *,
        turn_id: str = "1",
        policy: dict[str, bool] | None = None,
    ) -> dict:
        """Lifecycle hook: ``pre_llm_call`` (persists across restarts and handles ``new task``)."""
        sid = str(session_id)
        with self._lock:
            full_goal = " ".join(str(goal or "").split())
            meta = self._sess_meta(sid)
            old_goal = meta.get("full_goal", "")
            meta["turn_id"] = str(turn_id)
            explicit_new = full_goal.lower().startswith(("new task ", "nouvelle tache ", "nouveau sujet "))
            # Detect unrelated new user task in multi-turn chat (token overlap == 0 over content words)
            # and trigger official upstream `new task` suspension instead of poisoning unrelated prompts.
            auto_new = False
            if old_goal and not explicit_new:
                import re as _re

                _cont_cues = ("continue", "reprends", "reprendre", "retry", "réessaie", "reessaye", "fix again", "même tâche", "meme tache")
                low_goal = full_goal.lower()
                is_continuation = any(cue in low_goal for cue in _cont_cues)
                _stop = {
                    "le", "la", "les", "un", "une", "des", "de", "du", "et", "ou", "en", "au", "aux", "par", "pour",
                    "dans", "sur", "avec", "sans", "ce", "cet", "cette", "mon", "ton", "son", "mes", "tes", "ses",
                    "the", "and", "for", "with", "that", "this", "from", "into", "your", "our", "are", "was", "not",
                    "il", "elle", "est", "sont", "qui", "que", "quoi", "oui", "non", "via", "puis", "plus", "très",
                    "fichier", "fichiers", "file", "files", "memoire", "mémoire", "obsidian", "vérifie", "verifie",
                }
                t_old = {w for w in _re.findall(r"[a-zà-ÿ0-9_]{3,}", old_goal.lower()) if w not in _stop}
                t_new = {w for w in _re.findall(r"[a-zà-ÿ0-9_]{3,}", low_goal) if w not in _stop}
                f_old = set(_re.findall(r"[a-z0-9_.-]+\.(?:py|csv|tsv|xlsx|parquet|txt|md|json)", old_goal.lower()))
                f_new = set(_re.findall(r"[a-z0-9_.-]+\.(?:py|csv|tsv|xlsx|parquet|txt|md|json)", low_goal))
                different_targets = bool(f_old and f_new and not (f_old & f_new))
                if not is_continuation and t_old and t_new and (different_targets or len(t_old & t_new) / min(len(t_old), len(t_new)) < 0.45):
                    auto_new = True
            upstream_msg = full_goal
            if explicit_new or auto_new:
                meta["full_goal"] = full_goal
                meta["inspected"] = []
                if auto_new:
                    upstream_msg = f"new task {full_goal}"
            elif not old_goal:
                meta["full_goal"] = full_goal
                meta["inspected"] = []
            kw = self._turn_kw(sid, str(turn_id))
            if policy is not None:
                kw["policy"] = policy
            res = self._rt.event("pre_llm_call", **kw, user_message=upstream_msg)
            status = self._rt.control(sid, "status")
            if status.get("state") == "S0" and not status.get("failures") and not status.get("reversal"):
                meta["full_goal"] = full_goal
            self._save_meta()
            return {"state": status.get("state", "S0"), "case_id": status.get("case", ""), "context": (res or {}).get("context", "")}

    def before_iteration(self, session_id: str, *, api_call_count: int = 1) -> str:
        """Lifecycle hook: ``pre_api_request`` + ``iteration``."""
        sid = str(session_id)
        with self._lock:
            self._ensure_active(sid)
            kw = self._turn_kw(sid)
            self._rt.event("pre_api_request", **kw, api_call_count=int(api_call_count))
            return str(self._rt.event("iteration", **kw) or "")

    def reminder(self, session_id: str) -> str:
        sid = str(session_id)
        with self._lock:
            try:
                self._ensure_active(sid)
                return str(self._rt.event("iteration", **self._turn_kw(sid)) or "")
            except Exception:
                return ""

    def anchor_block(self, session_id: str) -> str:
        """Immutable anchor from the live persisted ``introspection_180`` case + verified Obsidian pointers."""
        sid = str(session_id)
        with self._lock:
            self._ensure_active(sid)
            st = self._rt.control(sid, "status")
            meta = self._sess_meta(sid)
            orig = meta.get("full_goal") or st.get("goal", "")
            lines = [f"[I180_ANCHOR state={st.get('state', 'S0')} failures={len(st.get('failures', []))}/2]"]
            from core.feedback import current_turn
            ctx = current_turn.get()
            if (ctx and ctx.session_id == sid and ctx.feedback is self.feedback
                    and hasattr(self.membrane, "feedback_for_role")):
                rows = self.membrane.feedback_for_role(ctx.active_role)
                counts = {pol: sum(d["polarity"] == pol for d in rows) for pol in ("R-", "Sigma", "R+")}
                lines.append(f"Active checks {ctx.active_role} {counts}")
            if orig:
                lines.append(f"Original goal: {orig}")
            if st.get("constraints"):
                lines.append(f"Constraints: {st['constraints']}")
            if st.get("criterion"):
                lines.append(f"Criterion: {st['criterion']}")
            for f in st.get("failures", ()):
                lines.append(f"Failed ({f.get('strategy') or f.get('tool')}): {f.get('problem', '')}")
            if st.get("avoided"):
                lines.append(f"Avoided failed signatures: {len(st['avoided'])}")
            rev = st.get("reversal") or {}
            if rev:
                lines.append(f"Active reversal ({rev.get('root')} -> {rev.get('opposite')}): {rev.get('strategy', '')}")
            checklist_txt = self.render_checklist(sid)
            if checklist_txt:
                lines.append(checklist_txt)
            if self.membrane is not None:
                list_ptrs = getattr(self.membrane, "list_pointers", None)
                if callable(list_ptrs):
                    verified_ids = sorted(p.slot_id for p in list_ptrs() if getattr(p, "verified", False))
                    if verified_ids:
                        lines.append("Verified Obsidian pointers [V]: " + ", ".join(verified_ids))
            if self.code_chain is not None:
                cc_sum = self.code_chain.summary()
                lines.append(
                    f"CodeChain: head={cc_sum['head_hash'][:8]} blocks={cc_sum['height']} "
                    f"files={cc_sum['files_tracked']} open_nodes={cc_sum['open_nodes']} "
                    f"sigma_conflicts={cc_sum['sigma_conflicts']}"
                )
            if self.membrane is not None and hasattr(self.membrane, "list_r_minus_notes"):
                rm_notes = self.membrane.list_r_minus_notes(limit=None)
                if rm_notes:
                    lines.append("R- Errors (DO NOT REPEAT):")
                    for rmn in rm_notes:
                        lines.append(f"- {rmn}")
            return "\n".join(lines)

    def pre_tool_call(self, session_id: str, tool_call_id: str, tool_name: str, args: dict | None) -> dict | None:
        """Lifecycle hook: official ``pre_tool_call`` + inspect-before-edit for existing files.

        For a **brand-new** file whose blueprint is already sealed in ``CodeChain``, allow
        creation cleanly without triggering the upstream ``Inspect the target before editing``
        deadlock (while keeping ``ro``, ``offline``, ``noexec``, ``S5`` and strict
        inspect-before-edit on ALL existing files intact).
        """
        if tool_name == CONTROL_TOOL:
            return None
        sid = str(session_id)
        with self._lock:
            self._ensure_active(sid)
            st = self._rt.control(sid, "status")
            exists = False
            blueprinted_new = False
            raw_tgt = _extract_target_path(args)
            if tool_name in {"write_file", "edit_file", "patch", "apply_patch"} and raw_tgt:
                try:
                    p_tgt = Path(raw_tgt)
                    ws_root = getattr(self.code_chain, "workspace_root", None) if self.code_chain is not None else None
                    resolved_tgt = (p_tgt if p_tgt.is_absolute() or ws_root is None else (Path(ws_root) / p_tgt)).resolve()
                    exists = resolved_tgt.is_file()
                    norm_tgt = str(resolved_tgt).lower()
                except Exception:
                    exists = False
                    resolved_tgt = Path(raw_tgt)
                    norm_tgt = _norm_path(raw_tgt)
                if (
                    len(st.get("failures", [])) < 2
                    and exists
                    and norm_tgt not in self._sess_meta(sid).get("inspected", [])
                ):
                    return {
                        "action": "block",
                        "message": f"Inspect the target with read_file before editing: {raw_tgt}",
                    }
                if tool_name == "write_file" and not exists and self.code_chain is not None:
                    is_bp = getattr(self.code_chain, "is_blueprinted", None)
                    if callable(is_bp) and is_bp(resolved_tgt):
                        blueprinted_new = True
            # Run the official upstream gate (S5 block, ro, offline, noexec, concurrency, avoided, conflict).
            gate = self._rt.event(
                "pre_tool_call",
                **self._turn_kw(sid),
                tool_call_id=str(tool_call_id),
                tool_name=_upstream_tool_name(tool_name),
                args=dict(args or {}),
            )
            if (
                isinstance(gate, dict)
                and gate.get("action") == "block"
                and "Inspect the target before editing" in str(gate.get("message", ""))
                and tool_name == "write_file"
                and not exists
            ):
                if blueprinted_new:
                    # Blueprint is already sealed in SHA-256 chain; permit creating the brand-new file.
                    return None
                gate = {
                    **gate,
                    "message": (
                        "Inspect an existing file/notebook or call list_dir('.') first "
                        "(do NOT call read_file on a brand-new file that does not exist yet)."
                    ),
                }
            return gate

    def post_tool_call(
        self,
        session_id: str,
        tool_call_id: str,
        tool_name: str,
        args: dict | None,
        result: Any,
        *,
        status: str | None = None,
        error_type: str | None = None,
    ) -> str:
        """Lifecycle hook: official ``post_tool_call`` (updates oversight contracts & inspected paths)."""
        if tool_name == CONTROL_TOOL:
            return "ignored"
        sid = str(session_id)
        with self._lock:
            self._ensure_active(sid)
            norm_res, inferred_status = _normalize_tool_result(result)
            # Bridge contract mismatch: cli.py:web_extract returns {url, title, content},
            # whereas oversight.research() expects {"results": [{url, content}, ...]}.
            if tool_name == "web_extract" and isinstance(norm_res, dict) and "results" not in norm_res and norm_res.get("url"):
                norm_res = {**norm_res, "results": [norm_res]}
                if isinstance(args, dict) and "urls" not in args and args.get("url"):
                    args = {**args, "urls": [args["url"]]}
            if tool_name == "read_file" and inferred_status == "ok" and self.code_chain is not None:
                root = Path(self.code_chain.workspace_root).resolve()
                fp = (root / _extract_target_path(args)).resolve()
                if fp.is_relative_to(root) and fp.is_file() and isinstance(result, str):
                    if result == fp.read_text(encoding="utf8", errors="replace"):
                        norm_res = dict(text=result, total_lines=len(result.splitlines()))
            eff_status = status if status is not None else inferred_status
            self._rt.event(
                "post_tool_call",
                **self._turn_kw(sid),
                tool_call_id=str(tool_call_id),
                tool_name=_upstream_tool_name(tool_name),
                args=dict(args or {}),
                result=norm_res,
                status=eff_status,
                error_type=error_type,
            )
            if eff_status in ("ok", "success", "completed", "observed") and tool_name in {"read_file", "vault_read", "write_file", "edit_file"}:
                raw_tgt = _extract_target_path(args)
                if raw_tgt:
                    insp = self._sess_meta(sid).setdefault("inspected", [])
                    try:
                        p_tgt = Path(raw_tgt)
                        ws_root = getattr(self.code_chain, "workspace_root", None) if self.code_chain is not None else None
                        nt = str((p_tgt if p_tgt.is_absolute() or ws_root is None else (Path(ws_root) / p_tgt)).resolve()).lower()
                    except Exception:
                        nt = _norm_path(raw_tgt)
                    if nt not in insp:
                        insp.append(nt)
                    self._save_meta()
            return "failed" if eff_status in ("error", "failed", "timeout") else ("ignored" if eff_status in ("blocked", "cancelled", "denied", "skipped") else "observed")

    def record_failure(
        self,
        session_id: str,
        *,
        source: str,
        target: str,
        symptom: str,
        avoid_rule: str = "",
        turn_ctx=None,
        record_upstream: bool = True,
    ) -> dict:
        """Unified ``R-`` failure writer shared by I180, TurnContext, CodeChain & Membrane.

        Writes ONCE to:
        1. ``introspection_180`` upstream ``failure`` ledger (optional for single minor arg typos),
        2. ``turn_ctx.add_r_minus(...)`` (so active loop + Council immediately see it),
        3. ``membrane.record_error_r_minus(...)`` (strictly in ``vault/errors_r_minus/``),
        4. ``code_chain.sync_r_minus(...)`` (audit trail in ``chain.jsonl``).
        """
        sid = str(session_id)
        if turn_ctx is None:
            from core.feedback import current_turn
            active = current_turn.get()
            if active and active.session_id == sid and active.feedback is self.feedback:
                turn_ctx = active
        sym = " ".join(str(symptom or "").split())
        tgt = str(target or "global").strip() or "global"
        rule = str(avoid_rule or "").strip()
        rec_id = ""
        if turn_ctx is not None:
            rec = turn_ctx.add_r_minus(source, tgt, sym, avoid_rule=rule)
            rec_id = rec.rid
        projected = getattr(turn_ctx, "feedback", None) is not None
        if not projected and self.membrane is not None and hasattr(self.membrane, "record_error_r_minus"):
            try:
                slot = f"rminus:{source}:{tgt}:{rec_id or len(sym)}"
                self.membrane.record_error_r_minus(slot, source=source, target=tgt, symptom=sym, avoid_rule=rule)
            except Exception:
                pass
        if not projected and self.code_chain is not None and hasattr(self.code_chain, "sync_r_minus"):
            try:
                self.code_chain.sync_r_minus(tgt, sym, avoid_rule=rule, source=source)
            except Exception:
                pass
        with self._lock:
            self._ensure_active(sid, goal=tgt)
            if record_upstream:
                try:
                    self._rt.control(sid, "failure", strategy=f"{source}:{tgt}", actual=sym, gap=rule or f"Failure: {sym}")
                except Exception:
                    pass
            st = self._rt.control(sid, "status")
            return {
                "id": rec_id,
                "state": st.get("state", "S0"),
                "failures": len(st.get("failures", [])),
                "alarm": len(st.get("failures", [])) >= 2,
            }

    def record_step_outcome(
        self,
        session_id: str,
        *,
        step_id: str,
        role: str,
        strategy: str,
        passed: bool,
        detail: str = "",
        content: str = "",
        turn_ctx=None,
    ) -> dict:
        """Record a multi-role pipeline step result into the official persisted ``S0 -> S11`` case."""
        from core.feedback import current_turn
        active = current_turn.get()
        if turn_ctx is None and active and active.session_id == str(session_id) and active.feedback is self.feedback:
            turn_ctx = active
        if turn_ctx is not None:
            prior = turn_ctx.active_role
            turn_ctx.active_role = role
        try:
            if not passed:
                return self.record_failure(
                    session_id,
                    source="step",
                    target=step_id,
                    symptom=detail or "verification failed",
                    turn_ctx=turn_ctx,
                )
            if turn_ctx is not None:
                from core.feedback import digest
                turn_ctx.add_r_plus("step", step_id, detail or "verifier passed",
                                    proof_sha=digest([session_id, role, step_id, strategy, content, detail]))
                turn_ctx.clear_streak(step_id)
        finally:
            if turn_ctx is not None:
                turn_ctx.active_role = prior
        sid = str(session_id)
        with self._lock:
            self._ensure_active(sid, goal=strategy)
            st = self._rt.control(sid, "status")
            return {"state": st["state"], "failures": len(st["failures"]), "alarm": len(st["failures"]) >= 2}

    def should_escalate_council(
        self,
        session_id: str,
        *,
        slot_id: str | None = None,
        stagnating: bool = False,
        block_reason: str = "",
        turn_ctx=None,
    ) -> str | None:
        """Return a deadlock key when I180 (S5 / 2+ failures), Zurek (KL stagnation), or TurnContext blocks.

        Never wastes a Council run on security-guard injection blocks or single simple tool-arg/file-not-found errors.
        Enforces a strict circuit-breaker: at most **1 council per deadlock key** inside a session.
        """
        br = str(block_reason or "").lower()
        if any(
            tok in br
            for tok in (
                "securityguard",
                "prompt injection",
                "unexpected keyword argument",
                "invalidargs",
                "invalid arg",
                "missing required arg",
                "tool error (valueerror)",
                "tool error (typeerror)",
                "requires 'path'",
                "not iterable",
                "filenotfounderror",
                "outside allowed scope",
                "chemin d'accès spécifié est introuvable",
                "no such file or directory",
            )
        ):
            return None
        sid = str(session_id)
        with self._lock:
            meta = self._sess_meta(sid)
            used = set(meta.get("council_used", []))
            # Hard circuit-breaker: strictly AT MOST 1 Council run per turn (prevents case/streak double-fire!).
            if turn_ctx is not None and f"turn:{sid}:{turn_ctx.turn_id}" in used:
                return None
            alarm_key: str | None = None
            try:
                st = self._rt.control(sid, "status")
                failures = len(st.get("failures", []))
                state = str(st.get("state", ""))
                case_id = str(st.get("case_id") or sid)
                if failures >= 2 or state in ("S5", "S6"):
                    alarm_key = f"turn:{sid}:{turn_ctx.turn_id}" if turn_ctx is not None else f"case:{case_id}"
            except Exception:
                alarm_key = None
            if alarm_key is None and turn_ctx is not None:
                for tgt, cnt in (turn_ctx.failure_streak_by_target or {}).items():
                    if cnt >= 2:
                        alarm_key = f"turn:{sid}:{turn_ctx.turn_id}"
                        break
                if alarm_key is None:
                    for tgt, cnt in (turn_ctx.trunc_streak_by_target or {}).items():
                        if cnt >= 2:
                            alarm_key = f"turn:{sid}:{turn_ctx.turn_id}"
                            break
            if alarm_key is None and turn_ctx is not None and turn_ctx.sigma_entries():
                role = turn_ctx.active_role
                if self.membrane is not None and self.feedback.economical(role, self.membrane.role_uncertainty(role)):
                    alarm_key = f"turn:{sid}:{turn_ctx.turn_id}"
            if alarm_key is None and stagnating:
                alarm_key = f"turn:{sid}:{turn_ctx.turn_id}" if turn_ctx is not None else f"slot:{slot_id or 'global'}"
            if alarm_key is None or alarm_key in used:
                return None
            return alarm_key

    def apply_council_reversal(
        self,
        session_id: str,
        *,
        avoid_rule: str = "",
        next_action: str = "",
        winner_summary: str = "",
    ) -> dict | None:
        """Advance an official ``S4/S5/S6`` 2-failure deadlock to ``S10`` using Council's opposite strategy.

        Preserves the full official ``introspection_180`` protocol (``draft`` -> ``S6``, ``reverse`` ->
        ``S7/S8/S9/S10``) so failed signatures enter ``avoided`` and the agent is cleanly unlocked to
        implement and test the Council-approved fix instead of staying deadlocked in ``S5`` forever.
        """
        sid = str(session_id)
        with self._lock:
            try:
                st = self._rt.control(sid, "status")
            except Exception:
                return None
            failures = list(st.get("failures") or [])
            if len(failures) != 2 or st.get("state") not in ("S4", "S5", "S6"):
                return None
            f1, f2 = failures[0], failures[1]
            goal_txt = str(st.get("goal") or self._sess_meta(sid).get("full_goal") or "resolve task").strip()
            av = (avoid_rule or "repeat the rejected failing attempt").strip()[:220]
            nx = (next_action or "apply minimal verified fix and re-run test").strip()[:220]
            ws = (winner_summary or nx).strip()[:260]
            fields = {
                "initial": f"Attempted: {goal_txt[:180]}",
                "constraints": str(st.get("constraints") or "Respect mission constraints and verify with tests."),
                "criterion": str(st.get("criterion") or "All checks and tests pass with exit code 0."),
                "recurrence": f"Two consecutive failures recorded ({f1.get('strategy', 'f1')}, {f2.get('strategy', 'f2')}). Avoid: {av}",
                "attempts": [
                    {
                        "observation": str(f1.get("problem") or f1.get("strategy") or "first failure")[:200],
                        "hypothesis": "First attempt would satisfy constraints cleanly.",
                        "basis": str(f1.get("strategy") or "initial approach")[:160],
                        "action": str(f1.get("strategy") or "attempt 1")[:160],
                        "expected": "Clean pass with zero errors.",
                        "actual": str(f1.get("problem") or "failed")[:200],
                        "gap": "Did not meet verification criterion.",
                        "impact": "Blocked task completion (1/2).",
                        "feedback": "Quality gate or test error logged to R-.",
                    },
                    {
                        "observation": str(f2.get("problem") or f2.get("strategy") or "second failure")[:200],
                        "hypothesis": "Retry would resolve the error.",
                        "basis": str(f2.get("strategy") or "retry approach")[:160],
                        "action": str(f2.get("strategy") or "attempt 2")[:160],
                        "expected": "Clean pass with zero errors.",
                        "actual": str(f2.get("problem") or "failed")[:200],
                        "gap": "Repeated failure triggered S5 alarm.",
                        "impact": "Escalated to peer Council (2/2).",
                        "feedback": "Council synthesized opposite strategy.",
                    },
                ],
                "problems": [
                    {
                        "attempt": 1,
                        "category": "execution",
                        "problem": str(f1.get("problem") or "first failure")[:200],
                        "cause": f"Flawed assumption: {av}"[:200],
                        "effect": "First verification failed.",
                        "evidence": str(f1.get("strategy") or "gate/test log")[:160],
                        "root_link": "Driven by repeating an unverified assumption.",
                    },
                    {
                        "attempt": 2,
                        "category": "validation",
                        "problem": str(f2.get("problem") or "second failure")[:200],
                        "cause": f"Same pattern persisted: {av}"[:200],
                        "effect": "Triggered S5 deadlock and Council escalation.",
                        "evidence": str(f2.get("strategy") or "gate/test log")[:160],
                        "root_link": "Confirmed recurring root defect.",
                    },
                ],
                "links": [
                    {
                        "from": 1,
                        "to": 2,
                        "sign": -1,
                        "evidence": f"Avoid repeating: {av}"[:160],
                    }
                ],
                "confrontation": f"Both failures shared the same root defect; Council directs: {ws}",
                "root": "repetition",
                "opposite": "verification",
                "opposition": f"Replace blind retry with explicit constraint check and test verification ({nx}).",
                "axioms": {
                    "perception": "Inspect exact error/gate output before editing.",
                    "hypothese": "Validate constraints and symbols explicitly.",
                    "recherche": "Check R- register and CodeChain before acting.",
                    "communication": "Share full R- brief across both Council peers.",
                    "decision": "Prefer deterministic proof over unverified intuition.",
                    "execution": "Apply minimal surgical edit avoiding R- patterns.",
                    "validation": "Require exit code 0 before sealing verified.",
                },
                "strategy": f"council-verified fix: {nx}",
                "plan": [
                    f"Apply minimal fix avoiding: {av}"[:180],
                    f"Verify with concrete test: {nx}"[:180],
                ],
                "stop": f"Stop immediately if pattern repeats: {av}"[:180],
                "test": "Run deterministic compile/gate/test check expecting exit code 0.",
                "preserve": "Keep existing verified CodeChain blocks and constraints intact.",
            }
            try:
                self._rt.control(sid, "draft", fields=fields)
                rev = self._rt.control(sid, "reverse")
                return rev if isinstance(rev, dict) else {"state": "S10"}
            except Exception:
                return None

    def record_council_result(self, session_id: str, deadlock_key: str, summary: dict) -> None:
        """Mark a deadlock key resolved-by-council (circuit-breaker) and persist summary in session metadata."""
        sid = str(session_id)
        with self._lock:
            meta = self._sess_meta(sid)
            used = list(dict.fromkeys(list(meta.get("council_used", [])) + [str(deadlock_key)]))
            meta["council_used"] = used
            hist = list(meta.get("council_history", []))
            hist.append({"key": str(deadlock_key), "summary": dict(summary)})
            meta["council_history"] = hist[-10:]
            self._save_meta()

    # --- Persistent proof-gated task checklist (survives auto-compaction & restarts) ---
    def add_task(self, session_id: str, title: str, *, task_id: str | None = None) -> dict:
        sid = str(session_id)
        with self._lock:
            items = self._sess_meta(sid).setdefault("checklist", [])
            tid = str(task_id or f"t{len(items) + 1}")
            entry = {"id": tid, "title": str(title).strip(), "done": False, "evidence": "", "ts": time.time()}
            items.append(entry)
            self._save_meta()
            return dict(entry)

    def complete_task(self, session_id: str, task_id: str, *, evidence: str) -> dict:
        """Mark a checklist item done strictly when backed by non-empty concrete ``evidence``."""
        ev = str(evidence or "").strip()
        if len(ev) < 3:
            raise ValueError("Concrete evidence is required to check off a task item")
        sid = str(session_id)
        with self._lock:
            items = self._sess_meta(sid).setdefault("checklist", [])
            for item in items:
                if str(item.get("id")) == str(task_id):
                    item["done"] = True
                    item["evidence"] = ev[:240]
                    item["ts"] = time.time()
                    self._save_meta()
                    return dict(item)
            raise KeyError(f"Task item not found: {task_id}")

    def open_tasks(self, session_id: str) -> list[dict]:
        sid = str(session_id)
        with self._lock:
            return [dict(it) for it in self._sess_meta(sid).get("checklist", []) if not it.get("done")]

    def render_checklist(self, session_id: str) -> str:
        sid = str(session_id)
        with self._lock:
            items = self._sess_meta(sid).get("checklist", [])
            if not items:
                return ""
            lines = ["Checklist:"]
            for it in items:
                mark = "x" if it.get("done") else " "
                ev = f" [proof: {it['evidence'][:80]}]" if it.get("done") and it.get("evidence") else ""
                lines.append(f"- [{mark}] {it['id']}: {it['title']}{ev}")
            return "\n".join(lines)

    def transform_llm_output(self, session_id: str, response_text: str) -> str:
        """Lifecycle hook: official ``transform_llm_output`` + open checklist guard."""
        sid = str(session_id)
        with self._lock:
            try:
                self._ensure_active(sid)
                out = self._rt.event("transform_llm_output", **self._turn_kw(sid), response_text=response_text)
                res = str(out) if out is not None else response_text
            except Exception:
                res = response_text
            remaining = self.open_tasks(sid)
            if remaining and "[OPEN_TASKS:" not in res:
                res = f"[OPEN_TASKS: {len(remaining)} remaining — {', '.join(it['id'] for it in remaining[:5])}]\n{res}"
            return res

    def active_contract(self, session_id: str) -> dict | None:
        """Inspect the live active ``oversight.py`` contract report for ``session_id`` via ``lookup``."""
        from introspection_180 import oversight as _i180_oversight

        sid = str(session_id)
        with self._lock:
            ident = _i180_key((self._rt.namespace, sid))
            p = _i180_oversight.lookup({"session_id": ident})
            return _i180_oversight.report(p) if p is not None else None

    def _latest_loop_counts(self, sid: str, rev: dict | None = None) -> tuple[int, int]:
        links = ((rev or {}).get("diagnostic") or {}).get("links") or []
        if not links:
            offset = 0
            while True:
                hist = self._rt.control(sid, "history", offset=offset)
                rows = hist.get("rows", [])
                for row in rows:
                    d = row.get("data") or {}
                    if isinstance(d.get("diagnostic"), dict) and d["diagnostic"].get("links"):
                        links = d["diagnostic"]["links"]
                nxt = hist.get("next")
                if not nxt or not rows:
                    break
                offset = nxt
        r_plus = sum(1 for e in links if int(e.get("sign", 0)) == 1)
        r_minus = sum(1 for e in links if int(e.get("sign", 0)) == -1)
        return r_plus, r_minus

    def control(self, session_id: str, action: str, data: dict | None = None) -> dict:
        """Execute official ``introspection_180`` control actions plus checklist & lesson inspection."""
        sid = str(session_id)
        a = dict(data or {})
        with self._lock:
            if action == "task_add":
                title = str(a.get("title") or "").strip()
                if not title:
                    raise ValueError("title is required for task_add")
                tid = str(a["id"]) if a.get("id") else None
                return self.add_task(sid, title, task_id=tid)
            if action == "task_complete":
                tid = str(a.get("id") or "").strip()
                if not tid:
                    raise ValueError("id is required for task_complete")
                return self.complete_task(sid, tid, evidence=str(a.get("evidence") or ""))
            if action == "task_list":
                return {"open": self.open_tasks(sid), "rendered": self.render_checklist(sid)}
            if action == "lesson":
                rec = self.get_lesson(str(a.get("id") or ""))
                if rec is None:
                    return {"found": False, "id": str(a.get("id") or "")}
                return {"found": True, **rec.__dict__}
            if action == "active_contract":
                rep = self.active_contract(sid)
                return {"active": rep is not None, "contract": rep}
            self._ensure_active(sid, goal=str(a.get("goal") or "active task"))
            if action == "invalidate":
                lid = str(a.get("id", ""))
                ans = self._rt.control(sid, "invalidate", **a)
                rec = self._lessons.get(lid)
                if rec is not None:
                    rec.status = "invalid"
                    if self.membrane is not None and rec.slot_id and hasattr(self.membrane, "retract_pointer"):
                        self.membrane.retract_pointer(rec.slot_id)
                    self._save_meta()
                    ans = {**dict(ans), "retracted_slot": rec.slot_id}
                return ans

            out = self._rt.control(sid, action, **a)
            from core.feedback import current_turn
            ctx = current_turn.get()
            if (ctx is not None and ctx.session_id == sid and ctx.feedback is self.feedback
                    and action == "failure"):
                ctx.add_r_minus("introspection", str(a.get("strategy") or "failure"),
                                str(a.get("actual") or a.get("gap") or "failure"),
                                avoid_rule=str(a.get("gap") or ""))
            if isinstance(out, dict):
                if action == "failure":
                    st = self._rt.control(sid, "status")
                    fcount = len(st.get("failures", []))
                    out = {
                        **out,
                        "state": st.get("state", out.get("state")),
                        "failures": fcount,
                        "question": I180_QUESTION if fcount >= 2 else "",
                    }
                elif action == "reverse":
                    # Annotate R+ / R- loop counts from the official signed causal graph matrix.
                    r_plus, r_minus = self._latest_loop_counts(sid, out)
                    out = {**out, "r_plus_count": r_plus, "r_minus_count": r_minus}
                elif action == "status":
                    out = {**out, "case_id": out.get("case", ""), "valid_lessons": sum(1 for l in self._lessons.values() if l.status == "valid")}
                return out
            # Official 'focus' / 'failure' return a compact string -> normalize cleanly for callers.
            st = self._rt.control(sid, "status")
            fcount = len(st.get("failures", []))
            if action == "failure":
                return {
                    "state": st["state"],
                    "failures": fcount,
                    "question": I180_QUESTION if fcount >= 2 else "",
                    "result": out,
                }
            return {"state": st["state"], "result": out}

    def finalize(self, session_id: str, assistant_response: str, *, turn_id: str | None = None) -> dict | None:
        """Lifecycle hook: official ``post_llm_call``. Mirrors sealed ``S11`` lessons into Obsidian."""
        sid = str(session_id)
        with self._lock:
            self._ensure_active(sid, turn_id=turn_id)
            st_before = self._rt.control(sid, "status")
            rev = st_before.get("reversal") or {}
            r_plus, r_minus = self._latest_loop_counts(sid, rev if isinstance(rev, dict) else None)
            kw = self._turn_kw(sid, turn_id)
            proof = self._rt.event("post_llm_call", **kw, assistant_response=str(assistant_response or ""))
            if not isinstance(proof, dict):
                return None

            lesson_id = str(proof.get("rule_id")) if proof.get("rule_id") is not None else None
            slot_id = ""

            if lesson_id is not None and rev and self.membrane is not None:
                slot_id = f"lesson:{lesson_id}:{str(rev.get('root', 'rule')).lower()}"
                rec = LessonRecord(
                    lesson_id=lesson_id,
                    case_id=str(st_before.get("case", "")),
                    root=str(rev.get("root", "")),
                    opposite=str(rev.get("opposite", "")),
                    strategy=str(rev.get("strategy", "")),
                    test=str(proof.get("test", "")),
                    r_plus_count=r_plus,
                    r_minus_count=r_minus,
                    proof_binding=str(proof.get("contract", {}).get("binding", "")),
                    slot_id=slot_id,
                )
                self._lessons[lesson_id] = rec
                content = (
                    f"Root: {rec.root} -> Opposite: {rec.opposite}\n"
                    f"Loops: R+={r_plus}, R-={r_minus}\n"
                    f"Strategy: {rec.strategy}\n"
                    f"Proof: {rec.test} => {proof.get('observed')}\n"
                    f"Binding: {rec.proof_binding[:16]}"
                )
                self.membrane.propose(
                    role="INTROSPECTION",
                    slot_id=slot_id,
                    kind="verification",
                    content=content,
                    variance=0.02,
                    verified=True,
                )
                self._save_meta()

            return {
                "state": "S11",
                "lesson_id": lesson_id,
                "slot_id": slot_id,
                "observed": proof.get("observed"),
                "test": proof.get("test"),
                "contract": proof.get("contract"),
                "version": I180_VERSION,
            }

    def get_lesson(self, lesson_id: str) -> LessonRecord | None:
        with self._lock:
            return self._lessons.get(str(lesson_id))

    def stats(self) -> dict:
        with self._lock:
            open_alarms = 0
            open_contracts = 0
            open_task_items = 0
            for sid in list(self._sessions.keys()):
                try:
                    if self.active_contract(sid) is not None:
                        open_contracts += 1
                    open_task_items += len(self.open_tasks(sid))
                    self._ensure_active(sid)
                    if len(self._rt.control(sid, "status").get("failures", [])) >= 2:
                        open_alarms += 1
                except Exception:
                    pass
            return {
                "feedback": self.feedback.summary(),
                "state_dir": str(self.state_dir),
                "active_cases": len(self._sessions),
                "open_alarms": open_alarms,
                "open_contracts": open_contracts,
                "open_tasks": open_task_items,
                "valid_lessons": sum(1 for l in self._lessons.values() if l.status == "valid"),
                "invalid_lessons": sum(1 for l in self._lessons.values() if l.status == "invalid"),
                "guides_available": len(list_i180_guides()),
            }
