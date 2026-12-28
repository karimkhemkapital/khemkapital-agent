"""Portes qualité déterministes zéro-token au repos (TDD, AST, contraintes, sécurité, périmètres).

Chemin:
    FractalAgent._execute_tool_call() (write_file/edit_file) -> check_diff_gates() -> GateReport
        -> ok=False: avertissement 1 ligne ``GATE_WARN`` + enregistrement ``R-`` (source='gate')
    FractalAgent._execute_tool_call() (terminal) -> tested_files() -> CodeChain.record_verified()

Contrats:
    - 0 token injecté lorsque le diff est sain.
    - En mode ``strict_tdd``, ``TDDTracker`` bloque toute écriture production tant qu'un test n'a pas échoué (RED).
    - ``ROLE_TOOL_SCOPES`` confine ``EXPLORER`` et ``REVIEWER`` en lecture seule.
    - ``tested_files()`` n'attribue le statut vérifié qu'aux fichiers réellement couverts par les preuves de test.

Math:
    - Détection de secrets / contenu à forte entropie via ``core.alloc.shannon_entropy_bits()``.
"""

from __future__ import annotations

import ast
import difflib
import re
from dataclasses import dataclass, field
from pathlib import Path

from core.alloc import shannon_entropy_bits

_SKIP_DIRS = frozenset({
    ".git", "__pycache__", ".venv", "venv", "node_modules", "models",
    ".nf4_cache", ".membrane_adapters", ".i180", "i180", "checkpoints", "vault", "weights",
})
_EXEMPT_EXTS = frozenset({".md", ".txt", ".json", ".toml", ".yaml", ".yml", ".ini", ".cfg", ".csv", ".rst"})

# Deterministic tool allowlists separating read-only exploration from surgical coding.
ROLE_TOOL_SCOPES: dict[str, frozenset[str]] = {
    "EXPLORER": frozenset({
        "read_file", "read_symbol", "read_notebook_cell", "list_dir", "glob", "grep",
        "profile_table", "vault_search", "vault_read", "skill_view",
        "chain_map", "chain_verify", "chain_trace",
    }),
    "CODER": frozenset({
        "read_file", "read_symbol", "read_notebook_cell", "list_dir", "glob", "grep",
        "profile_table", "write_file", "edit_file", "terminal", "eval_math", "undo",
        "introspection_180", "chain_map", "chain_blueprint", "chain_amend",
        "chain_verify", "chain_trace", "chain_register_source", "chain_link_source",
    }),
    "REVIEWER": frozenset({
        "read_file", "read_symbol", "read_notebook_cell", "list_dir", "glob", "grep",
        "profile_table", "vault_search", "vault_read", "eval_math", "introspection_180",
        "chain_verify", "chain_trace", "chain_link_source",
    }),
}

_SECURITY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("dynamic eval()", re.compile(r"\beval\s*\(")),
    ("dynamic exec()", re.compile(r"\bexec\s*\(")),
    ("unsafe pickle.loads()", re.compile(r"\bpickle\.loads?\s*\(")),
    ("possible SQL f-string injection", re.compile(r'(?i)(?:execute|query)\s*\(\s*f["\']\s*(?:select|insert|update|delete)\b')),
    ("hardcoded secret token", re.compile(r"\b(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{25,}|AKIA[0-9A-Z]{16})\b")),
)


_SECRET_ASSIGN_RE = re.compile(
    r"""(?i)\b(?:api[_-]?key|secret|token|password|passwd|private[_-]?key|auth[_-]?token)\b\s*[:=]\s*["']([A-Za-z0-9+/=_\-]{20,})["']"""
)


@dataclass(frozen=True)
class GateReport:
    path: str
    added_lines: int
    removed_lines: int
    warnings: tuple[str, ...] = field(default_factory=tuple)
    security_issues: tuple[str, ...] = field(default_factory=tuple)
    max_added_lines: int = 120

    @property
    def ok(self) -> bool:
        return not self.warnings and not self.security_issues

    @property
    def needs_review(self) -> bool:
        return (not self.ok) or self.added_lines > self.max_added_lines

    def compact_warning(self) -> str:
        if self.ok:
            return ""
        items = list(self.security_issues) + list(self.warnings)
        return f"GATE_WARN ({self.path} +{self.added_lines}/-{self.removed_lines}): " + " | ".join(items)


class TDDTracker:
    """Enforces Red -> Green -> Refactor before editing production code when ``strict=True``."""

    def __init__(self, *, strict: bool = False):
        self.strict = bool(strict)
        self.state: str = "need_test"  # "need_test" | "red_seen" | "green_seen"
        self.test_runs: int = 0

    @staticmethod
    def is_test_path(path: str | Path) -> bool:
        p = Path(path)
        name = p.name.lower()
        parts = {part.lower() for part in p.parts}
        return name.startswith("test_") or name.endswith("_test.py") or "tests" in parts

    @staticmethod
    def is_exempt_path(path: str | Path) -> bool:
        p = Path(path)
        return p.suffix.lower() in _EXEMPT_EXTS or p.name.lower().startswith(".git")

    def check_write(self, path: str | Path) -> tuple[bool, str]:
        if not self.strict:
            return True, ""
        if self.is_test_path(path) or self.is_exempt_path(path):
            return True, ""
        if self.state == "need_test":
            return False, f"TDD gate: write a failing test and run it (RED) before editing production file {path}"
        return True, ""

    def record_test_run(self, exit_code: int) -> str:
        self.test_runs += 1
        if int(exit_code) != 0:
            if self.state == "need_test":
                self.state = "red_seen"
        else:
            if self.state == "red_seen":
                self.state = "green_seen"
        return self.state


def find_existing_symbols(workspace_root: str | Path, *, exclude_path: str | Path | None = None) -> dict[str, str]:
    """Index top-level Python function/class names in ``workspace_root`` to detect duplicate helpers."""
    root = Path(workspace_root).resolve()
    excl = Path(exclude_path).resolve() if exclude_path is not None else None
    symbols: dict[str, str] = {}
    if not root.exists():
        return symbols
    for fp in root.rglob("*.py"):
        if any(part in _SKIP_DIRS or part.startswith("__00 ") for part in fp.parts):
            continue
        if excl is not None:
            try:
                if fp.resolve() == excl:
                    continue
            except Exception:
                pass
        try:
            tree = ast.parse(fp.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            continue
        rel = str(fp.relative_to(root)).replace("\\", "/")
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = node.name
                if name.startswith("__") and name.endswith("__"):
                    continue
                symbols.setdefault(name, rel)
    return symbols


def check_security_patterns(added_lines: list[str]) -> list[str]:
    """Check strictly added lines for concrete security risks (no blind try/catch rules)."""
    issues: list[str] = []
    for line in added_lines:
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        for label, pat in _SECURITY_RULES:
            if pat.search(line):
                issues.append(f"security: {label}")
        for m in _SECRET_ASSIGN_RE.finditer(line):
            val = m.group(1)
            if shannon_entropy_bits(val) >= 4.0 and not val.lower().startswith(("example", "placeholder", "your_", "test_")):
                issues.append("security: high-entropy secret literal")
    return list(dict.fromkeys(issues))


def _python_ast_warnings(
    old_text: str,
    new_text: str,
    *,
    existing_symbols: dict[str, str] | None = None,
) -> list[str]:
    warns: list[str] = []
    try:
        new_tree = ast.parse(new_text)
    except SyntaxError as exc:
        return [f"syntax error line {exc.lineno}: {exc.msg}"]

    old_except_pass = 0
    old_defs: set[str] = set()
    if old_text:
        try:
            old_tree = ast.parse(old_text)
            for node in ast.walk(old_tree):
                if isinstance(node, ast.ExceptHandler) and len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                    old_except_pass += 1
            old_defs = {
                n.name for n in old_tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            }
        except SyntaxError:
            pass

    new_except_pass = 0
    for node in ast.walk(new_tree):
        if isinstance(node, ast.ExceptHandler) and len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
            new_except_pass += 1
        elif isinstance(node, ast.ClassDef) and node.name not in old_defs:
            bases = {
                (b.id if isinstance(b, ast.Name) else (b.attr if isinstance(b, ast.Attribute) else ""))
                for b in node.bases
            }
            if bases & {"ABC", "Protocol"}:
                warns.append(f"possible premature abstraction '{node.name}' ({'/'.join(sorted(bases & {'ABC', 'Protocol'}))})")
    if new_except_pass > old_except_pass:
        warns.append(f"added {new_except_pass - old_except_pass} blind except...pass")
    if "plt.show(" in new_text and "plt.show(" not in (old_text or ""):
        warns.append("blocking plt.show() call in non-interactive module")

    if existing_symbols:
        for node in new_tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name not in old_defs:
                if node.name in existing_symbols:
                    warns.append(f"symbol '{node.name}' already exists in {existing_symbols[node.name]}")
    return warns


def check_code_constraints(new_text: str, forbidden_imports: list[str] | tuple[str, ...] | set[str] | None) -> list[str]:
    """Verify Python source does not import forbidden libraries (e.g. ``numpy`` under ``stdlib_only``)."""
    forb = {str(x).strip().split(".")[0].lower() for x in (forbidden_imports or ()) if str(x).strip()}
    if not forb:
        return []
    try:
        tree = ast.parse(new_text)
    except SyntaxError:
        return []
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0].lower()
                if root in forb:
                    hits.append(f"constraint violation: forbidden import '{root}' (line {node.lineno})")
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0].lower()
            if root in forb:
                hits.append(f"constraint violation: forbidden import from '{root}' (line {node.lineno})")
    return list(dict.fromkeys(hits))


def check_blueprint_completeness(
    new_text: str,
    blueprint_symbols: list[str] | tuple[str, ...] | None,
) -> list[str]:
    """Verify planned blueprint symbols are implemented and not empty 1-line stubs."""
    expected: list[str] = []
    for raw in blueprint_symbols or ():
        name = str(raw or "").strip().split("(")[0].strip()
        if name and name not in expected:
            expected.append(name)
    if not expected:
        return []
    try:
        tree = ast.parse(new_text)
    except SyntaxError:
        return []
    defined: dict[str, ast.AST] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined[node.name] = node
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    defined.setdefault(tgt.id, node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            defined.setdefault(node.target.id, node)
    issues: list[str] = []
    missing = [s for s in expected if s not in defined]
    if missing:
        issues.append(f"blueprint incomplete: missing symbol(s) {missing[:8]}")
    # Detect pure pass/... placeholder implementations
    stubs: list[str] = []
    for sym in expected:
        node = defined.get(sym)
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        body = [
            st for st in node.body
            if not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str))
        ]
        if len(body) == 1 and isinstance(body[0], ast.Pass):
            stubs.append(sym)
        elif len(body) == 1 and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and body[0].value.value is Ellipsis:
            stubs.append(sym)
    if stubs:
        issues.append(f"stub-only symbol(s) (pass/...): {stubs[:6]}")
    return issues


def check_diff_gates(
    old_text: str,
    new_text: str,
    path: str | Path,
    *,
    workspace_root: str | Path | None = None,
    max_added_lines: int = 120,
    blueprint_symbols: list[str] | tuple[str, ...] | None = None,
    forbidden_imports: list[str] | tuple[str, ...] | set[str] | None = None,
) -> GateReport:
    """Run deterministic anti-bloat, repo-reuse, constraint, blueprint, and security checks on a single file change."""
    diff = list(
        difflib.unified_diff(
            (old_text or "").splitlines(),
            (new_text or "").splitlines(),
            lineterm="",
        )
    )
    added = [ln[1:] for ln in diff if ln.startswith("+") and not ln.startswith("+++")]
    removed = [ln[1:] for ln in diff if ln.startswith("-") and not ln.startswith("---")]

    warns: list[str] = []
    if len(added) > max_added_lines:
        warns.append(f"large diff (+{len(added)} lines > {max_added_lines})")

    sec = check_security_patterns(added)
    p = Path(path)
    if p.suffix.lower() == ".py":
        existing = find_existing_symbols(workspace_root, exclude_path=p) if workspace_root is not None else None
        warns.extend(_python_ast_warnings(old_text or "", new_text or "", existing_symbols=existing))
        warns.extend(check_code_constraints(new_text or "", forbidden_imports))
        warns.extend(check_blueprint_completeness(new_text or "", blueprint_symbols))

    return GateReport(
        path=str(path),
        added_lines=len(added),
        removed_lines=len(removed),
        warnings=tuple(warns),
        security_issues=tuple(sec),
        max_added_lines=int(max_added_lines),
    )

def tested_files(root, edited, report):
    import ast
    import re
    base = Path(root).resolve()
    linked = set()
    for node in (report or {}).get("nodes", ()):
        name, sep, _ = node.partition("::")
        if sep:
            path = base / name
        else:
            match = re.search(r"\(([\w.]+)\.", name)
            if not match:
                continue
            parts = match[1].split(".")
            candidates = [base.joinpath(*parts[:i]).with_suffix(".py") for i in range(len(parts), 0, -1)]
            path = next((p for p in candidates if p.is_file()), None)
            if not path:
                continue
        path = path.resolve()
        if not path.is_relative_to(base) or not path.is_file():
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        except (SyntaxError, OSError, UnicodeError):
            continue
        linked.add(path)
        for stmt in tree.body:
            if isinstance(stmt, ast.Import):
                names = [alias.name for alias in stmt.names]
            elif isinstance(stmt, ast.ImportFrom) and stmt.module and not stmt.level:
                names = [stmt.module, *(stmt.module + "." + alias.name for alias in stmt.names)]
            else:
                continue
            for module in names:
                linked.add(base.joinpath(*module.split(".")).with_suffix(".py").resolve())
    return [str(path) for item in edited if (path := (base / item).resolve()) in linked
            and path.is_relative_to(base) and path.is_file()]
