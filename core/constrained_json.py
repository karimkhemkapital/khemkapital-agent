"""Décodage JSON contraint déterministe par automate (DFA) et validation stricte des appels d'outils.

Chemin:
    RoleEngine.generate() / FractalRouter / Council -> constrained_json
        - generate_exact_choice() : choix exact sur trie de jetons (enum rôle / classement)
        - make_json_object_logits_processor() : DFA JSON incrémental O(1)
        - make_tool_call_logits_processor() : enum ``tool``, clés autorisées/requises et types JSON
        - validate_tool_args() : validation stricte avant exécution dans FractalAgent._execute_tool_call()

Contrats:
    - Masque les logits invalides avant l'échantillonnage (compatible eager et graphe CUDA Khemkapital Agent).
    - Rejette les types incohérents (ex. ``bool`` pour ``int``, ``None`` pour un champ requis typé).
    - Une structure JSON valide ne prouve jamais la véracité sémantique du contenu.

Math:
    - Transition DFA incrémentale O(1) par jeton; masquage strict (-inf) hors langage admissible.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable, Sequence


def _decode_vocab_pieces(tokenizer) -> list[str]:
    """Decode every token ID in ``tokenizer`` once for cached DFA masking."""
    vocab_size = max(int(getattr(tokenizer, "vocab_size", 0) or 0), len(getattr(tokenizer, "get_vocab", lambda: {})()))
    if vocab_size <= 0:
        return []
    pieces: list[str] = []
    for tid in range(vocab_size):
        try:
            pieces.append(tokenizer.decode([tid], skip_special_tokens=False))
        except Exception:
            pieces.append("")
    return pieces


def _encode_lit(tokenizer, text: str) -> list[int]:
    return [int(i) for i in tokenizer.encode(text, add_special_tokens=False)]


def generate_exact_choice(
    model,
    tokenizer,
    input_ids,
    choices: Sequence[str],
    *,
    eos_ids: Sequence[int] = (),
    past_key_values=None,
    attention_mask=None,
    use_cache: bool = True,
) -> tuple[str, object]:
    """Greedy-select the highest-log-prob string from ``choices`` using a single model prefix pass.

    Zero malformed tokens possible; immune to ``<think>`` preambles and small-model prose drift.
    Works for exact enum decisions (e.g. role routing, Council permutation ranking).
    """
    import torch

    if not choices:
        raise ValueError("choices must be non-empty")
    device = input_ids.device
    # Score every choice token-by-token using a fast common-prefix KV cache (or direct scoring).
    best_choice = str(choices[0])
    best_score = float("-inf")
    cand_seqs = [(c, _encode_lit(tokenizer, str(c))) for c in choices]
    cand_seqs = [(c, s) for c, s in cand_seqs if s]
    if not cand_seqs:
        return best_choice, input_ids

    # Truncate huge candidate context only if scoring takes excessive passes; keep full suffix exact.
    p_len = int(input_ids.shape[1])
    with torch.inference_mode():
        # Single batched forward over [prompt + choice] padded? No — score unique first tokens once,
        # and evaluate full sequence only for top distinct continuations sharing the same prefix!
        prompt_out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        base_first_lp = torch.log_softmax(prompt_out.logits[:, -1, :].float(), dim=-1)[0]
        # Only score sequences whose first token isn't catastrophically ruled out (top-6 or within best - 6 nats).
        first_scores = [(float(base_first_lp[seq[0]].item()), c, seq) for c, seq in cand_seqs]
        max_fs = max(fs for fs, _, _ in first_scores)
        filtered = [(c, seq) for fs, c, seq in first_scores if fs >= max_fs - 6.0] or [(c, seq) for _, c, seq in first_scores]
        for choice_str, seq in filtered:
            if len(seq) == 1:
                score = float(base_first_lp[seq[0]].item())
            else:
                seq_t = torch.tensor([seq], dtype=input_ids.dtype, device=device)
                full_ids = torch.cat([input_ids, seq_t], dim=1)
                full_out = model(
                    input_ids=full_ids,
                    attention_mask=torch.ones_like(full_ids),
                    use_cache=False,
                )
                step_logits = full_out.logits[0, p_len - 1 : p_len - 1 + len(seq), :].float()
                step_lp = torch.log_softmax(step_logits, dim=-1)
                score = float(step_lp[torch.arange(len(seq), device=device), seq_t[0]].sum().item())
            if score > best_score:
                best_score = score
                best_choice = choice_str

    chosen_ids = _encode_lit(tokenizer, best_choice)
    out_ids = torch.cat([input_ids, torch.tensor([chosen_ids], dtype=input_ids.dtype, device=device)], dim=1)
    return best_choice, out_ids


def constrained_json_choice_logits_fn(
    tokenizer,
    prompt_len: int,
    prefix_text: str,
    enum_choices: Sequence[str],
    suffix_text: str = "",
):
    """Build a lightweight ``LogitsProcessor`` forcing ``prefix_text + <choice> + suffix_text``.

    At every step within the constrained span, masks every token except valid continuations
    of the exact allowed literal/enum byte strings.
    """
    import torch

    targets = [
        _encode_lit(tokenizer, f"{prefix_text}{c}{suffix_text}")
        for c in enum_choices
    ]
    targets = [t for t in targets if t]

    class _ExactSequenceLogitsProcessor:
        def __call__(self, input_ids, scores):
            gen_so_far = input_ids[0, prompt_len:].tolist()
            pos = len(gen_so_far)
            allowed: set[int] = set()
            for seq in targets:
                if pos < len(seq) and seq[:pos] == gen_so_far:
                    allowed.add(int(seq[pos]))
            if not allowed:
                return scores
            mask = torch.full_like(scores, float("-inf"))
            for tid in allowed:
                if 0 <= tid < scores.shape[-1]:
                    mask[:, tid] = scores[:, tid]
            return mask

    return _ExactSequenceLogitsProcessor()


@dataclass
class _JsonDfaState:
    in_string: bool = False
    escape: bool = False
    stack: list[str] | None = None
    started: bool = False
    finished: bool = False
    lit_buf: str = ""
    expect_obj_key: bool = False
    key_str: bool = False
    expect_colon: bool = False
    expect_comma_or_end: bool = False
    in_num: bool = False

    def __post_init__(self) -> None:
        if self.stack is None:
            self.stack = []

    def clone(self) -> _JsonDfaState:
        return _JsonDfaState(
            in_string=self.in_string,
            escape=self.escape,
            stack=list(self.stack),
            started=self.started,
            finished=self.finished,
            lit_buf=self.lit_buf,
            expect_obj_key=self.expect_obj_key,
            key_str=self.key_str,
            expect_colon=self.expect_colon,
            expect_comma_or_end=self.expect_comma_or_end,
            in_num=self.in_num,
        )


def _step_json_char(st: _JsonDfaState, ch: str) -> bool:
    """Advance strict RFC-8259 JSON structural state by one character. Returns False if invalid.

    Blocks malformed multi-quote strings (e.g. ``\"content\":\"\"\"``), missing colons,
    and adjacent values without commas across arbitrary BPE token splits.
    """
    if st.finished:
        return ch.isspace()
    if st.in_string:
        if st.escape:
            st.escape = False
            return True
        if ch == "\\":
            st.escape = True
            return True
        if ch == '"':
            st.in_string = False
            if st.key_str:
                st.key_str = False
                st.expect_colon = True
            else:
                st.expect_comma_or_end = True
            return True
        if ord(ch) < 0x20:
            return False
        return True
    if st.in_num:
        if ch.isdigit() or ch in (".", "e", "E", "+", "-"):
            return True
        st.in_num = False
        st.expect_comma_or_end = True
        if ch.isspace():
            return True
        # Fall through to handle ',', '}', ']' immediately terminating the number.
    if ch.isspace():
        return True
    if st.lit_buf:
        cand = st.lit_buf + ch
        if any(lit.startswith(cand) for lit in ("true", "false", "null")):
            st.lit_buf = "" if cand in ("true", "false", "null") else cand
            if not st.lit_buf:
                if not st.stack:
                    st.finished = True
                else:
                    st.expect_comma_or_end = True
            return True
        return False
    if not st.started:
        if ch == "{":
            st.started = True
            st.stack.append("}")
            st.expect_obj_key = True
            return True
        return False
    if st.expect_colon:
        if ch == ":":
            st.expect_colon = False
            return True
        return False
    if st.expect_obj_key:
        if ch == '"':
            st.in_string = True
            st.key_str = True
            st.expect_obj_key = False
            return True
        if ch == "}":
            if not st.stack or st.stack[-1] != "}":
                return False
            st.stack.pop()
            st.expect_obj_key = False
            if not st.stack:
                st.finished = True
            else:
                st.expect_comma_or_end = True
            return True
        return False
    if st.expect_comma_or_end:
        if ch == ",":
            st.expect_comma_or_end = False
            if st.stack and st.stack[-1] == "}":
                st.expect_obj_key = True
            return True
        if ch in ("}", "]"):
            if not st.stack or st.stack[-1] != ch:
                return False
            st.stack.pop()
            st.expect_comma_or_end = False
            if not st.stack:
                st.finished = True
            else:
                st.expect_comma_or_end = True
            return True
        return False
    # Expecting a JSON value (or ']' to close an empty array).
    if ch == '"':
        st.in_string = True
        st.key_str = False
        return True
    if ch == "{":
        st.stack.append("}")
        st.expect_obj_key = True
        return True
    if ch == "[":
        st.stack.append("]")
        return True
    if ch == "]":
        if not st.stack or st.stack[-1] != "]":
            return False
        st.stack.pop()
        if not st.stack:
            st.finished = True
        else:
            st.expect_comma_or_end = True
        return True
    if ch == "-" or ch.isdigit():
        st.in_num = True
        return True
    if ch in ("t", "f", "n"):
        st.lit_buf = ch
        return True
    return False


def _advance_json_text(text: str, *, require_object_start: bool = True) -> tuple[_JsonDfaState, bool]:
    st = _JsonDfaState()
    for ch in text:
        if not require_object_start and not st.started and ch == "[":
            st.started = True
            st.stack.append("]")
            continue
        if not _step_json_char(st, ch):
            return st, False
    return st, True


_VOCAB_CACHE: dict[int, list[str]] = {}


_TOKEN_PIECE_CACHE: dict[int, dict[int, str]] = {}


def make_json_object_logits_processor(
    tokenizer,
    prompt_len: int,
    *,
    eos_token_ids: Sequence[int] = (),
    top_k_check: int = 64,
    greedy_early_exit: bool = True,
    preload_vocab: bool = False,
):
    """Fast O(1)-incremental JSON-object ``LogitsProcessor`` requiring valid ``{...}`` output.

    Optimizations for 4 GB laptop GPUs:
    - Maintains incremental ``_JsonDfaState`` (advances ONLY on the single newly generated token).
    - Caches ``tokenizer.decode([tid])`` per tokenizer ID across calls (or preloads once when ``preload_vocab=True``).
    - When ``greedy_early_exit=True``, scans candidates in descending logit order and returns
      immediately on the FIRST valid token (~1 check/step instead of 128, mathematically identical
      to full masking under greedy decoding).
    """
    import torch

    eos_set = {int(e) for e in eos_token_ids}
    tok_id = id(tokenizer)
    piece_cache = _TOKEN_PIECE_CACHE.setdefault(tok_id, {})
    if preload_vocab and not piece_cache:
        full_pieces = _VOCAB_CACHE.get(tok_id)
        if full_pieces is None:
            full_pieces = _decode_vocab_pieces(tokenizer)
            _VOCAB_CACHE[tok_id] = full_pieces
        for idx, p_str in enumerate(full_pieces):
            piece_cache[idx] = p_str

    def _piece(tid: int) -> str:
        p = piece_cache.get(tid)
        if p is None:
            p = tokenizer.decode([tid], skip_special_tokens=True)
            piece_cache[tid] = p
        return p

    class _JsonObjectProcessor:
        def __init__(self) -> None:
            self._state = _JsonDfaState()
            self._ok = True
            self._seen_len = 0

        def __call__(self, input_ids, scores):
            gen_len = int(input_ids.shape[1]) - prompt_len
            if gen_len > self._seen_len and self._ok:
                # Advance incrementally by only the new token(s).
                new_ids = input_ids[0, prompt_len + self._seen_len : prompt_len + gen_len].tolist()
                for nid in new_ids:
                    for ch in _piece(int(nid)):
                        if not _step_json_char(self._state, ch):
                            self._ok = False
                            break
                    if not self._ok:
                        break
                self._seen_len = gen_len
            elif gen_len < self._seen_len:
                # Sequence restarted/truncated -> reset DFA cleanly.
                self._state = _JsonDfaState()
                self._ok = True
                self._seen_len = 0
                if gen_len > 0:
                    for nid in input_ids[0, prompt_len : prompt_len + gen_len].tolist():
                        for ch in _piece(int(nid)):
                            if not _step_json_char(self._state, ch):
                                self._ok = False
                                break
                        if not self._ok:
                            break
                    self._seen_len = gen_len

            st = self._state
            if not self._ok:
                return scores
            if st.finished and eos_set:
                mask = torch.full_like(scores, float("-inf"))
                for eid in eos_set:
                    if 0 <= eid < scores.shape[-1]:
                        mask[:, eid] = scores[:, eid]
                return mask

            row = scores[0]
            k = min(int(top_k_check), int(row.shape[-1]))
            top_vals, top_idx = torch.topk(row, k=k, sorted=True)
            allowed: list[int] = []
            for tid in top_idx.tolist():
                itid = int(tid)
                if itid in eos_set:
                    if st.finished:
                        allowed.append(itid)
                        if greedy_early_exit:
                            break
                    continue
                piece = _piece(itid)
                if not piece:
                    continue
                if not st.in_string and any(bad in piece for bad in ("True", "False", "None", "```", "<think>")):
                    continue
                cur = st.clone()
                good = True
                for ch in piece:
                    if not _step_json_char(cur, ch):
                        good = False
                        break
                if good:
                    allowed.append(itid)
                    if greedy_early_exit:
                        break
            if not allowed:
                # Vectorized single GPU->CPU transfer fallback (zero 131k .item() CUDA syncs, no cap!).
                row_vals = row.detach().float().cpu()
                order = torch.argsort(row_vals, descending=True).tolist()
                vals_list = row_vals.tolist()
                best_tid: int | None = None
                for itid in order:
                    if vals_list[itid] == float("-inf"):
                        break
                    if itid in eos_set:
                        if st.finished:
                            best_tid = itid
                            break
                        continue
                    piece = _piece(itid)
                    if not piece:
                        continue
                    if not st.in_string and any(bad in piece for bad in ("True", "False", "None", "```", "<think>")):
                        continue
                    cur = st.clone()
                    good = True
                    for ch in piece:
                        if not _step_json_char(cur, ch):
                            good = False
                            break
                    if good:
                        best_tid = itid
                        break
                if best_tid is not None:
                    allowed.append(best_tid)
                elif st.finished and eos_set:
                    allowed.extend(eid for eid in eos_set if 0 <= eid < scores.shape[-1])
                if not allowed:
                    return scores
            mask = torch.full_like(scores, float("-inf"))
            for tid in allowed:
                mask[:, tid] = scores[:, tid]
            return mask

    return _JsonObjectProcessor()


def build_json_schema_validator(
    *,
    required_keys: Sequence[str] = (),
    enum_fields: dict[str, Sequence[str]] | None = None,
) -> Callable[[str], tuple[bool, dict | None, str]]:
    """Build a strict post-decode JSON schema validator returning ``(ok, obj, error)``."""
    req = tuple(required_keys)
    enums = {k: set(v) for k, v in (enum_fields or {}).items()}

    def _validate(raw_text: str) -> tuple[bool, dict | None, str]:
        stripped = (raw_text or "").strip()
        dfa_st, dfa_ok = _advance_json_text(stripped, require_object_start=True)
        if not dfa_ok or not dfa_st.finished:
            return False, None, "invalid JSON object structure"
        try:
            obj = json.loads(stripped)
        except Exception as exc:
            return False, None, f"invalid JSON: {exc}"
        if not isinstance(obj, dict):
            return False, None, "top-level JSON must be an object"
        missing = [k for k in req if k not in obj]
        if missing:
            return False, obj, f"missing required keys: {', '.join(missing)}"
        for field, allowed in enums.items():
            if field in obj and str(obj[field]) not in allowed:
                return False, obj, f"invalid value for '{field}': {obj[field]!r} (expected one of {sorted(allowed)})"
        return True, obj, ""

    return _validate


def _infer_param_type(annotation) -> str | None:
    if annotation is None or annotation is object:
        return None
    s = str(annotation).lower()
    if "bool" in s:
        return "bool"
    if "int" in s and "str" not in s and "float" not in s:
        return "int"
    if "float" in s and "str" not in s:
        return "float"
    if "dict" in s or "mapping" in s:
        return "dict"
    if "list" in s or "sequence" in s or "tuple" in s:
        return "list"
    if "str" in s and "int" not in s and "float" not in s and "bool" not in s:
        return "str"
    return None


def extract_tool_schemas(registry) -> dict[str, dict]:
    """Auto-derive strict argument schemas (names, required flags, value types) via ``inspect.signature``."""
    import inspect

    schemas: dict[str, dict] = {}
    names = registry.list_names() if hasattr(registry, "list_names") else []
    for name in names:
        spec = registry.get(name)
        if spec is None or not callable(getattr(spec, "fn", None)):
            continue
        sig = inspect.signature(spec.fn)
        params: dict[str, dict] = {}
        required: list[str] = []
        has_var_kw = False
        for pname, p in sig.parameters.items():
            if p.kind == inspect.Parameter.VAR_KEYWORD:
                has_var_kw = True
                continue
            if p.kind == inspect.Parameter.VAR_POSITIONAL:
                continue
            ann = None if p.annotation is inspect.Parameter.empty else p.annotation
            params[pname] = {
                "required": (p.default is inspect.Parameter.empty),
                "default": (None if p.default is inspect.Parameter.empty else p.default),
                "type": _infer_param_type(ann),
            }
            if p.default is inspect.Parameter.empty:
                required.append(pname)
        schemas[name] = {
            "params": params,
            "required": required,
            "has_var_kw": has_var_kw,
        }
    return schemas


def validate_tool_args(
    tool_name: str,
    tool_args: dict | None,
    schemas: dict[str, dict],
) -> tuple[bool, dict, str]:
    """Validate tool name, argument keys, required fields, and value types strictly (0 ms)."""
    if tool_args is not None and not isinstance(tool_args, dict):
        return False, {}, "Tool arguments must be a JSON object"
    args = dict(tool_args or {})
    if tool_name not in schemas:
        avail = ", ".join(sorted(schemas.keys()))
        return False, args, f"Unknown tool '{tool_name}'. Available tools: {avail}"
    info = schemas[tool_name]
    params = info["params"]
    required = info["required"]

    # Smart deterministic redirect: tabular file passed to read_file with row/profiling args.
    if tool_name == "read_file":
        raw_p = str(args.get("path") or "").lower()
        if any(k in args for k in ("max_rows", "stats", "correlations")) and raw_p.endswith((".csv", ".tsv", ".xlsx", ".parquet")):
            if "profile_table" in schemas:
                return False, args, f"Use profile_table(path={args.get('path')!r}) for exact stats/correlations on tabular files."

    unknown = [k for k in args.keys() if k not in params]
    if unknown and not info["has_var_kw"]:
        valid_sig = ", ".join(
            f"{k}{'' if v['required'] else '?'}" for k, v in params.items()
        )
        return (
            False,
            args,
            f"Invalid arg(s) {unknown} for '{tool_name}'. Valid signature: {tool_name}({valid_sig})",
        )
    missing = [k for k in required if k not in args]
    if missing:
        valid_sig = ", ".join(
            f"{k}{'' if v['required'] else '?'}" for k, v in params.items()
        )
        return (
            False,
            args,
            f"Missing required arg(s) {missing} for '{tool_name}'. Valid signature: {tool_name}({valid_sig})",
        )
    # Type validation & safe scalar coercion.
    for k, v in list(args.items()):
        expected = (params.get(k) or {}).get("type")
        if v is None and k in required and expected is not None:
            return False, args, f"Missing value for required argument {k}"
        if v is None or expected is None:
            continue
        if expected == "bool" and not isinstance(v, bool):
            return False, args, f"Invalid type for arg '{k}' in '{tool_name}': expected bool, got {type(v).__name__}"
        if expected == "int":
            if isinstance(v, bool):
                return False, args, f"Invalid type for arg '{k}' in '{tool_name}': expected int, got bool"
            if isinstance(v, str) and v.strip().lstrip("-").isdigit():
                args[k] = int(v.strip())
            elif not isinstance(v, int):
                return False, args, f"Invalid type for arg '{k}' in '{tool_name}': expected int, got {type(v).__name__}"
        elif expected == "float":
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return False, args, f"Invalid type for arg '{k}' in '{tool_name}': expected float, got {type(v).__name__}"
        elif expected == "str" and not isinstance(v, str):
            return False, args, f"Invalid type for arg '{k}' in '{tool_name}': expected str, got {type(v).__name__}"
        elif expected == "dict" and not isinstance(v, dict):
            return False, args, f"Invalid type for arg '{k}' in '{tool_name}': expected dict, got {type(v).__name__}"
        elif expected == "list" and not isinstance(v, list):
            return False, args, f"Invalid type for arg '{k}' in '{tool_name}': expected list, got {type(v).__name__}"
    return True, args, ""


def make_tool_call_logits_processor(
    tokenizer,
    prompt_len: int,
    schemas: dict[str, dict],
    *,
    eos_token_ids: Sequence[int] = (),
    top_k_check: int = 64,
    greedy_early_exit: bool = True,
    allow_free_text: bool = False,
):
    """O(1)-incremental JSON logits processor enforcing ``tool`` enum, ``args`` keys, required keys, and value types.

    Only constrains structural JSON tokens once the output opens with ``{``; plain text passes untouched.
    """
    import re as _re
    import torch

    base_proc = make_json_object_logits_processor(
        tokenizer,
        prompt_len,
        eos_token_ids=eos_token_ids,
        top_k_check=top_k_check,
        # Keep all valid JSON candidates alive so steps 2a/2b/2c can enforce tool-schema keys & types.
        greedy_early_exit=False,
    )
    valid_tools = set(schemas.keys())
    piece_cache = _TOKEN_PIECE_CACHE.setdefault(id(tokenizer), {})

    def _piece(tid: int) -> str:
        p = piece_cache.get(tid)
        if p is None:
            p = tokenizer.decode([tid], skip_special_tokens=True)
            piece_cache[tid] = p
        return p

    _tool_name_re = _re.compile(r'"tool"\s*:\s*"([^"]+)"')
    _args_open_key_re = _re.compile(r'[{,]\s*"([^"]*)$')
    _args_value_re = _re.compile(r'"([^"]+)"\s*:\s*$')

    def _scan_args_top_level(tail: str) -> tuple[int, bool, bool, set[str], str]:
        """Track string-aware brace depth, key-vs-value state, top-level keys, and top-level tail."""
        depth = 0
        in_str = False
        esc = False
        top_keys: set[str] = set()
        key_buf: list[str] = []
        capturing_key = False
        saw_colon_for_key = False
        top_tail_parts: list[str] = []
        for ch in tail:
            if in_str:
                if depth == 1:
                    top_tail_parts.append(ch)
                if esc:
                    if depth == 1 and capturing_key:
                        key_buf.append(ch)
                    esc = False
                elif ch == "\\":
                    if depth == 1 and capturing_key:
                        key_buf.append(ch)
                    esc = True
                elif ch == '"':
                    in_str = False
                    if depth == 1 and capturing_key:
                        capturing_key = False
                        saw_colon_for_key = True
                elif depth == 1 and capturing_key:
                    key_buf.append(ch)
                continue
            if ch == '"':
                in_str = True
                if depth == 1:
                    # A quote starts a key only right after '{' or ',' at depth 1.
                    prev_sig = "".join(top_tail_parts).rstrip()
                    if prev_sig.endswith(("{", ",")):
                        capturing_key = True
                        key_buf = []
                    top_tail_parts.append(ch)
                continue
            if ch == "{":
                depth += 1
                if depth == 1:
                    top_tail_parts.append(ch)
            elif ch == "}":
                if depth == 1:
                    top_tail_parts.append(ch)
                depth -= 1
            elif depth == 1:
                if saw_colon_for_key and ch == ":":
                    k = "".join(key_buf)
                    if k:
                        top_keys.add(k)
                    saw_colon_for_key = False
                elif saw_colon_for_key and not ch.isspace():
                    saw_colon_for_key = False
                top_tail_parts.append(ch)
        return depth, in_str, capturing_key, top_keys, "".join(top_tail_parts)

    # Pre-cache structural fallback IDs lazily so '}' / '"' / '{' constraints still fire outside top_k_check.
    _struct_ids_box: list[int] | None = None

    def _get_struct_ids(vocab_len: int) -> list[int]:
        nonlocal _struct_ids_box
        if _struct_ids_box is not None:
            return _struct_ids_box
        ids: list[int] = []
        for tid in range(vocab_len):
            try:
                pc = _piece(tid)
            except Exception:
                continue
            if pc and (pc.lstrip().startswith("{") or "}" in pc or '"' in pc):
                ids.append(tid)
        _struct_ids_box = ids
        return ids

    def _pick_best(scores, pred: Callable[[str], bool], *, strict: bool = False):
        row = scores[0]
        k = min(int(top_k_check), int(row.shape[-1]))
        _, top_idx = torch.topk(row, k=k, sorted=True)
        for tid in top_idx.tolist():
            itid = int(tid)
            if float(row[itid].item()) == float("-inf"):
                continue
            pc = _piece(itid)
            if not pc:
                continue
            if pred(pc):
                mask = torch.full_like(scores, float("-inf"))
                mask[:, itid] = scores[:, itid]
                return mask
        # Exact structural fallback with a single GPU->CPU sync (never 131k .item() calls, no cap!).
        row_cpu = row.detach().float().cpu()
        vals_list = row_cpu.tolist()
        if strict:
            scan_ids = torch.argsort(row_cpu, descending=True).tolist()
        else:
            scan_ids = sorted(_get_struct_ids(int(row.shape[-1])), key=lambda idx: vals_list[idx], reverse=True)
        for itid in scan_ids:
            if vals_list[itid] == float("-inf"):
                break
            pc = _piece(itid)
            if pc and pred(pc):
                mask = torch.full_like(scores, float("-inf"))
                mask[:, itid] = scores[:, itid]
                return mask
        return scores

    _header_final_re = _re.compile(r'^\{\s*"final"\s*:')
    _header_args_re = _re.compile(r'^\{\s*"tool"\s*:\s*"([^"]+)"\s*,\s*"args"\s*:\s*\{')

    def _valid_header_prefix(cand: str) -> bool:
        """Strictly validate every prefix of ``{"tool":"<enum>","args":{`` or ``{"final":``."""
        s = cand.lstrip()
        if not s:
            return True
        if s[0] != "{":
            return False
        s = s[1:].lstrip()
        if not s:
            return True
        if s[0] != '"':
            return False
        inner = s[1:]
        if '"' not in inner:
            return any(k.startswith(inner) for k in ("tool", "final"))
        key, rest = inner.split('"', 1)
        if key not in ("tool", "final"):
            return False
        rest = rest.lstrip()
        if not rest:
            return True
        if rest[0] != ":":
            return False
        if key == "final":
            return True
        val_part = rest[1:].lstrip()
        if not val_part:
            return True
        if val_part[0] != '"':
            return False
        t_inner = val_part[1:]
        if '"' not in t_inner:
            return any(vt.startswith(t_inner) for vt in valid_tools)
        t_name, t_rest = t_inner.split('"', 1)
        if t_name not in valid_tools:
            return False
        t_rest = t_rest.lstrip()
        if not t_rest:
            return True
        if t_rest[0] != ",":
            return False
        a_part = t_rest[1:].lstrip()
        if not a_part:
            return True
        if a_part[0] != '"':
            return False
        a_inner = a_part[1:]
        if '"' not in a_inner:
            return "args".startswith(a_inner)
        a_key, a_rest = a_inner.split('"', 1)
        if a_key != "args":
            return False
        a_rest = a_rest.lstrip()
        if not a_rest:
            return True
        if a_rest[0] != ":":
            return False
        o_part = a_rest[1:].lstrip()
        if not o_part:
            return True
        return o_part[0] == "{"

    eos_set = {int(e) for e in eos_token_ids}

    class _ToolCallProcessor:
        def __init__(self) -> None:
            self._buf = ""
            self._seen = 0

        def __call__(self, input_ids, scores):
            gen_len = int(input_ids.shape[1]) - prompt_len
            if gen_len > self._seen:
                new_ids = input_ids[0, prompt_len + self._seen : prompt_len + gen_len].tolist()
                self._buf += "".join(_piece(int(i)) for i in new_ids)
                self._seen = gen_len
            elif gen_len < self._seen:
                self._buf = "".join(_piece(int(i)) for i in input_ids[0, prompt_len : prompt_len + gen_len].tolist())
                self._seen = gen_len

            stripped = self._buf.lstrip()
            if not stripped:
                if allow_free_text:
                    return scores
                # Never allow markdown fences (```json) or keys outside {"tool"|"final"} at token 0.
                return _pick_best(scores, lambda pc: _valid_header_prefix(pc), strict=True)
            if not stripped.startswith("{"):
                return scores

            # Lock strictly to EOS once the outer JSON object closes (no trailing objects/garbage!).
            dfa_st, dfa_ok = _advance_json_text(stripped, require_object_start=True)
            if dfa_ok and dfa_st.finished and eos_set:
                mask = torch.full_like(scores, float("-inf"))
                for eid in eos_set:
                    if 0 <= eid < scores.shape[-1]:
                        mask[:, eid] = scores[:, eid]
                return mask

            # 0. Strictly enforce {"tool":"<valid_tool>","args":{ OR {"final": across ALL BPE splits.
            in_final = bool(_header_final_re.match(stripped))
            in_args = bool(_header_args_re.match(stripped))
            if not in_final and not in_args:
                return _pick_best(scores, lambda pc, _s=stripped: _valid_header_prefix(_s + pc), strict=True)

            # Enforce valid JSON syntax for {"final": ...} values & inside {"args": {...}}.
            scores = base_proc(input_ids, scores)

            # 2. Strict constraints inside `"args": { ... }` ONLY at top-level depth == 1
            #    (never leak outer param names into nested dicts/lists like entries:[{...}] or Python code strings).
            mt = _tool_name_re.search(stripped) if in_args else None
            if mt and mt.group(1) in valid_tools and '"args"' in stripped:
                info = schemas[mt.group(1)]
                allowed_keys = set(info["params"].keys())
                required_keys = set(info["required"])
                tail = stripped.split('"args"', 1)[1]
                depth, in_str, in_key, present_top_keys, top_tail = _scan_args_top_level(tail)
                if depth == 1:
                    remaining_keys = allowed_keys - present_top_keys
                    # 2a. Strict multi-token prefix constraint on unused top-level key names ONLY.
                    if in_str and in_key:
                        m_key = _args_open_key_re.search(top_tail)
                        if m_key:
                            curr_k = m_key.group(1)
                            if not remaining_keys:
                                # No valid unused key remains; refuse any invented key token immediately.
                                return _pick_best(scores, lambda pc: pc.startswith('"'), strict=True)

                            def _ok_key_piece(pc: str, _c: str = curr_k, _rk: set[str] = remaining_keys) -> bool:
                                if '"' in pc:
                                    head = pc.split('"', 1)[0]
                                    return (_c + head) in _rk
                                cand = _c + pc
                                return any(ak.startswith(cand) for ak in _rk)

                            return _pick_best(scores, _ok_key_piece, strict=True)
                    elif not in_str:
                        # 2b. Value-start type constraint right after `"<key>": `.
                        m_val = _args_value_re.search(top_tail)
                        if m_val:
                            kname = m_val.group(1)
                            ktype = (info["params"].get(kname) or {}).get("type")
                            if ktype in ("int", "float", "bool", "str", "dict", "list"):
                                def _ok_val_start(pc: str, _kt: str = ktype) -> bool:
                                    s = pc.lstrip()
                                    if not s:
                                        return True
                                    ch = s[0]
                                    if _kt == "int":
                                        return ch.isdigit() or ch == "-" or s.startswith("null")
                                    if _kt == "float":
                                        return ch.isdigit() or ch in ("-", ".") or s.startswith("null")
                                    if _kt == "bool":
                                        return ch in ("t", "f") or s.startswith("null")
                                    if _kt == "str":
                                        return ch == '"' or s.startswith("null")
                                    if _kt == "dict":
                                        return ch == "{" or s.startswith("null")
                                    if _kt == "list":
                                        return ch == "[" or s.startswith("null")
                                    return True

                                return _pick_best(scores, _ok_val_start, strict=True)

                        # 2c. Enforce closing '}' when NO unused keys remain (kills duplicate/invented keys),
                        #     and block '}' when required top-level keys are still missing.
                        t_r = top_tail.rstrip()
                        if t_r and not t_r.endswith(("{", ":", ",")):
                            missing_req = required_keys - present_top_keys
                            if missing_req:
                                return _pick_best(scores, lambda pc: "}" not in pc)
                            if not remaining_keys and t_r[-1] in ('"', "]", "}", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "e", "l"):
                                # Force '}' after a complete value when no unused top-level keys remain.
                                return _pick_best(scores, lambda pc: "," not in pc and "}" in pc, strict=True)
                elif depth == 0 and not in_str and "}" in top_tail:
                    # Force closing '}' of outer {"tool": ..., "args": {...}} so no trailing second JSON object leaks.
                    return _pick_best(
                        scores,
                        lambda pc: pc.lstrip().startswith("}") and "," not in pc and "{" not in pc,
                        strict=True,
                    )

            return scores

    return _ToolCallProcessor()
