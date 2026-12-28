"""Routeur fractal à deux niveaux (rôle/tâche + carte neuronale) au-dessus de ``RoleEngine``.

Chemin:
    FractalAgent / CLI / API -> FractalRouter.route() -> RouteDecision
        Niveau 1: sélection du rôle (chemin rapide ``exact_choice`` ou JSON contraint)
        Niveau 2: AttributionRegistry.resolve(role, task_signature) -> NeuronAttributionMap | None

Contrats:
    - Garantit un nom de rôle valide dans ``role_table`` (repli sûr vers ``default_role`` / ``ctrl_role`` si sortie invalide).
    - Si ``decision.source == 'fallback'`` avec sortie brute non vide, ``FractalAgent`` journalise un ``R-`` routeur.

Math:
    - Budget exact_choice: max(4, max_tok_len(role_keys) + 2) jetons.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from core.engine import RoleEngine
from core.runtime import NeuronAttributionMap, Role


def _role_key(role: Role | str) -> str:
    return role.value if isinstance(role, Role) else str(role)


_JSON_OBJ_RE = re.compile(r"\{[^{}]*\}")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_thinking(text: str) -> str:
    """Remove ``<think>...</think>`` reasoning blocks (including prompt-opened ``...</think>``) from model output."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    # Handle chat templates that append '<think>\n' to the prompt (only closing '</think>' appears in output).
    close_idx = cleaned.lower().rfind("</think>")
    if close_idx != -1:
        cleaned = cleaned[close_idx + len("</think>") :]
    # If output was truncated inside an unclosed <think> block, drop the trailing reasoning text.
    idx = cleaned.lower().find("<think>")
    if idx != -1:
        cleaned = cleaned[:idx]
    return cleaned.strip()


def _parse_json_or_py_dict(candidate: str) -> dict | None:
    """Parse a JSON object, or safely fallback to ``ast.literal_eval`` for Python dicts (True/False/None)."""
    import ast
    import warnings

    try:
        obj = json.loads(candidate)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            obj = ast.literal_eval(candidate)
        if isinstance(obj, dict) and any(k in obj for k in ("tool", "final", "steps", "ranking", "role")):
            return obj
    except Exception:
        pass
    return None


def extract_json_object(text: str) -> dict | None:
    """Extract the first valid JSON object (or fenced Python tool dict) from a small model's raw output."""
    if not text:
        return None
    stripped = strip_thinking(text)
    if not stripped:
        return None
    fenced = re.search(r"```(?:json|python|py)?\s*\n([\s\S]*?)```", stripped, flags=re.IGNORECASE)
    if fenced:
        stripped = fenced.group(1).strip()
    elif stripped.startswith("```"):
        lines = [ln for ln in stripped.splitlines() if not ln.strip().startswith("```")]
        stripped = "\n".join(lines).strip()
    obj = _parse_json_or_py_dict(stripped)
    if obj is not None:
        return obj
    # Scan balanced braces so nested JSON/Python dicts work too.
    start = stripped.find("{")
    while start != -1:
        depth = 0
        in_str = False
        quote_ch = ""
        esc = False
        for i in range(start, len(stripped)):
            ch = stripped[i]
            if esc:
                esc = False
                continue
            if ch == "\\":
                esc = True
                continue
            if in_str:
                if ch == quote_ch:
                    in_str = False
                continue
            if ch in ('"', "'"):
                in_str = True
                quote_ch = ch
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = stripped[start : i + 1]
                    obj = _parse_json_or_py_dict(candidate)
                    if obj is not None:
                        return obj
                    break
        start = stripped.find("{", start + 1)
    match = _JSON_OBJ_RE.search(stripped)
    if match:
        return _parse_json_or_py_dict(match.group(0))
    return None


@dataclass(frozen=True)
class RouteDecision:
    role: str
    task_signature: str
    max_new_tokens: int | None
    attribution: NeuronAttributionMap | None
    source: str                  # "explicit" | "ctrl_model" | "fallback"
    raw_router_output: str = ""


class AttributionRegistry:
    """Stores compiled ``NeuronAttributionMap`` objects indexed by ``(role, task_signature)``."""

    def __init__(self) -> None:
        self._maps: dict[tuple[str, str], NeuronAttributionMap] = {}

    def register(self, attr: NeuronAttributionMap) -> None:
        self._maps[attr.key] = attr

    def load_bundle(self, manifest_path: str | Path) -> list[NeuronAttributionMap]:
        """Load all attribution maps declared in a ``surgery_bundle_v1`` manifest."""
        path = Path(manifest_path)
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("schema") != "surgery_bundle_v1":
            raise ValueError(f"Unsupported surgery manifest schema: {manifest.get('schema')}")
        loaded: list[NeuronAttributionMap] = []
        for _task, rel_path in manifest.get("maps", {}).items():
            attr = NeuronAttributionMap.load_json(path.parent / rel_path)
            self.register(attr)
            loaded.append(attr)
        return loaded

    def resolve(self, role: Role | str, task_signature: str) -> NeuronAttributionMap | None:
        return self._maps.get((_role_key(role), task_signature))

    def available_signatures(self, role: Role | str) -> tuple[str, ...]:
        key = _role_key(role)
        return tuple(sorted(sig for r, sig in self._maps.keys() if r == key))


class FractalRouter:
    """Two-level generic router: (1) role/task classification, (2) neuron attribution lookup."""

    def __init__(
        self,
        engine: RoleEngine,
        attributions: AttributionRegistry | None = None,
        *,
        ctrl_role: Role | str | None = "auto",
        default_role: Role | str | None = None,
        default_max_new_tokens: int | None = None,
        router_max_new_tokens: int | None = None,
        fallback_fn: Callable[[str, tuple[str, ...]], tuple[str, str]] | None = None,
    ):
        self.engine = engine
        self.attributions = attributions or AttributionRegistry()
        self._raw_ctrl_role = ctrl_role
        self.ctrl_role = self._resolve_ctrl_role(ctrl_role)
        self._default_role = None if default_role is None else _role_key(default_role)
        self.default_max_new_tokens = None if default_max_new_tokens is None else int(default_max_new_tokens)
        self.router_max_new_tokens = None if router_max_new_tokens is None else int(router_max_new_tokens)
        self.fallback_fn = fallback_fn

    def _resolve_ctrl_role(self, ctrl_role: Role | str | None) -> str | None:
        if ctrl_role is None:
            return None
        table = self.engine.residency.role_table
        req = _role_key(ctrl_role)
        if req != "auto" and req in table:
            return req
        if req != "auto" and req != Role.CTRL.value:
            return req
        # Auto-pick highest-priority ALWAYS_RESIDENT role, else highest-priority role.
        if not table:
            return None if req == "auto" else req
        from core.runtime import ResidencyPolicy

        best = max(
            table.values(),
            key=lambda s: (s.policy == ResidencyPolicy.ALWAYS_RESIDENT, s.priority),
        )
        return _role_key(best.role)

    def _pick_default_role(self) -> str:
        table = self.engine.residency.role_table
        if not table:
            raise RuntimeError("No roles registered in RoleEngine")
        if self._default_role and self._default_role in table:
            return self._default_role
        if self.ctrl_role and self.ctrl_role in table:
            return self.ctrl_role
        return next(iter(table.keys()))

    def _build_router_prompt(self, user_request: str, tokenizer=None) -> str:
        role_lines = []
        for key, spec in self.engine.residency.role_table.items():
            sigs = self.attributions.available_signatures(key)
            sig_str = ",".join(sigs) if sigs else "full"
            desc = getattr(spec, "description", "")
            if desc:
                role_lines.append(f"- {key}: {desc} (tasks: {sig_str})")
            else:
                role_lines.append(f"- {key} (tasks: {sig_str})")
        sys_msg = (
            "Pick the best role and task for the user request. "
            "If the request requires file, tabular, shell, web, or code tool execution, pick a peer with tool/orchestration capability. "
            "Output one compact JSON object with keys role and task, nothing else.\n"
            "Available roles:\n" + "\n".join(role_lines)
        )
        if tokenizer is not None and callable(getattr(tokenizer, "apply_chat_template", None)):
            if getattr(tokenizer, "chat_template", None):
                messages = [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_request},
                ]
                for extra in ({"enable_thinking": False}, {}):
                    try:
                        return tokenizer.apply_chat_template(
                            messages,
                            tokenize=False,
                            add_generation_prompt=True,
                            **extra,
                        )
                    except TypeError:
                        continue
                    except Exception:
                        break
        return f"{sys_msg}\nRequest: {user_request}\nRoute JSON:"

    def route(
        self,
        user_request: str,
        *,
        forced_role: Role | str | None = None,
        forced_signature: str | None = None,
        max_new_tokens: int | None = None,
        cancel_event=None,
    ) -> RouteDecision:
        budget_tokens = self.default_max_new_tokens if max_new_tokens is None else int(max_new_tokens)
        table = self.engine.residency.role_table

        if forced_role is not None:
            role_id = _role_key(forced_role)
            if role_id not in table:
                raise KeyError(f"Unknown role: {role_id}")
            sig = forced_signature or "full"
            return RouteDecision(
                role=role_id,
                task_signature=sig,
                max_new_tokens=budget_tokens,
                attribution=self.attributions.resolve(role_id, sig),
                source="explicit",
            )

        raw = ""
        # Re-resolve auto controller if roles were registered after router construction.
        if self._raw_ctrl_role == "auto" or (self.ctrl_role and self.ctrl_role not in table):
            resolved_ctrl = self._resolve_ctrl_role(self._raw_ctrl_role)
            if resolved_ctrl in table:
                self.ctrl_role = resolved_ctrl

        # Level 1: controller LLM classification when registered.
        if self.ctrl_role and self.ctrl_role in table and len(table) > 1:
            ctrl_tok = None
            get_tok = getattr(self.engine, "get_tokenizer", None)
            if callable(get_tok):
                ctrl_tok = get_tok(self.ctrl_role)
            if ctrl_tok is None:
                handles = getattr(self.engine, "_handles", None)
                if isinstance(handles, dict) and self.ctrl_role in handles:
                    ctrl_tok = getattr(handles[self.ctrl_role], "tokenizer", None)
            if ctrl_tok is None:
                spec = table.get(self.ctrl_role)
                ref = (spec.model_path or spec.model_id) if spec is not None else None
                if ref:
                    try:
                        from transformers import AutoTokenizer

                        ctrl_tok = AutoTokenizer.from_pretrained(ref)
                    except Exception:
                        ctrl_tok = None
            prompt = self._build_router_prompt(user_request, tokenizer=ctrl_tok)
            # Fast exact-choice path guarantees 100% valid role enum in 1 pass (0 JSON syntax waste).
            role_keys = list(table.keys())
            if role_keys and (hasattr(self.engine, "_handles") or getattr(self.engine, "supports_exact_choice", False)):
                try:
                    choice_prompt = f"{prompt}\nSelect ONLY the single best role name: "
                    max_key_toks = (
                        max(len(ctrl_tok.encode(k, add_special_tokens=False)) for k in role_keys)
                        if (ctrl_tok is not None and callable(getattr(ctrl_tok, "encode", None)))
                        else max(len(k) for k in role_keys)
                    )
                    choice_budget = max(4, max_key_toks + 2)
                    res_c = self.engine.generate(
                        self.ctrl_role,
                        choice_prompt,
                        max_new_tokens=choice_budget,
                        scope=f"router:{self.ctrl_role}:exact",
                        cancel_event=cancel_event,
                        use_chat_template=False,
                        exact_choices=role_keys,
                        do_sample=False,
                    )
                    if (getattr(res_c, "receipt", {}) or {}).get("mode") == "constrained_exact_choice":
                        pick = str(res_c.text or "").strip()
                        if pick in table:
                            attr = self.attributions.resolve(pick, "full")
                            return RouteDecision(
                                role=pick,
                                task_signature="full",
                                max_new_tokens=budget_tokens,
                                attribution=attr,
                                source="ctrl_model_exact",
                                raw_router_output=pick,
                            )
                except TypeError:
                    pass
            try:
                result = self.engine.generate(
                    self.ctrl_role,
                    prompt,
                    max_new_tokens=self.router_max_new_tokens,
                    scope=f"router:{self.ctrl_role}",
                    cancel_event=cancel_event,
                    use_chat_template=False,
                    json_mode=True,
                    do_sample=False,
                )
            except TypeError:
                result = self.engine.generate(
                    self.ctrl_role,
                    prompt,
                    max_new_tokens=self.router_max_new_tokens,
                    scope=f"router:{self.ctrl_role}",
                    cancel_event=cancel_event,
                    use_chat_template=False,
                    do_sample=False,
                )
            raw = result.text
            from core.constrained_json import build_json_schema_validator

            schema_check = build_json_schema_validator(
                required_keys=("role",),
                enum_fields={"role": tuple(table.keys())},
            )
            ok_schema, schema_obj, _ = schema_check(raw)
            parsed = schema_obj if ok_schema else extract_json_object(raw)
            if parsed is not None:
                cand_role = str(parsed.get("role", "")).strip()
                cand_task = str(parsed.get("task", "full")).strip() or "full"
                cand_max = parsed.get("max_new_tokens")
                if cand_role in table:
                    tok_budget = budget_tokens
                    if isinstance(cand_max, int) and cand_max > 0:
                        tok_budget = cand_max if budget_tokens is None else max(budget_tokens, cand_max)
                    # Level 2: resolve neuron attribution map (falls back to full if missing).
                    attr = self.attributions.resolve(cand_role, cand_task)
                    resolved_sig = cand_task if attr is not None else "full"
                    return RouteDecision(
                        role=cand_role,
                        task_signature=resolved_sig,
                        max_new_tokens=tok_budget,
                        attribution=attr,
                        source="ctrl_model",
                        raw_router_output=raw,
                    )

        # Fallback: optional caller heuristic or default role.
        if self.fallback_fn is not None:
            role_id, sig = self.fallback_fn(user_request, tuple(table.keys()))
            if role_id in table:
                attr = self.attributions.resolve(role_id, sig)
                return RouteDecision(
                    role=role_id,
                    task_signature=sig if attr is not None else "full",
                    max_new_tokens=budget_tokens,
                    attribution=attr,
                    source="fallback",
                    raw_router_output=raw,
                )

        default_role = self._pick_default_role()
        sig = forced_signature or "full"
        attr = self.attributions.resolve(default_role, sig)
        return RouteDecision(
            role=default_role,
            task_signature=sig if attr is not None else "full",
            max_new_tokens=budget_tokens,
            attribution=attr,
            source="fallback",
            raw_router_output=raw,
        )
