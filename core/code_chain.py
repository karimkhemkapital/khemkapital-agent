"""Cartographe AST / Jupyter (.ipynb) en streaming avec chaîne de hachage SHA-256 locale dans Obsidian.

Chemin:
    Agent / CLI (chain_map, chain_blueprint, chain_amend, chain_verify, chain_register_source, chain_link_source)
        -> CodeChain -> vault/ledger/chain.jsonl + head.json + vault/code_map/ + vault/sources/
    Feedback.publish() -> CodeChain.record_feedback() -> blocs r_plus / r_minus / sigma (idempotent par ``event``)
    TurnContext.render_brief() -> CodeChain.render_r_context() (pointeurs R+ / R- scellés)

Contrats:
    - Toute écriture sur un nouveau fichier ``.py``/``.ipynb`` est bloquée sans blueprint préalable (verrou greenfield).
    - Vérification d'intégrité stricte à l'ouverture et avant ajout: continuité d'index, ``prev_hash``, ``block_hash``, ``head.json``.
    - Détection de modification externe via ``_stamp()`` (taille, mtime_ns) et rechargement vérifié.
    - Lecture streaming des notebooks en ignorant les sorties/base64; pas de troncature silencieuse.

Math:
    - block_hash[i] = SHA256(canonical_json(block[i] sans 'block_hash')), avec prev_hash[0] = '0'*64.
    - content_sha256 = SHA256 du fichier ou de l'événement JSON canonique lu par blocs ``optimal_io_chunk(file_size)``.
    - L'empreinte lie le contenu au journal local; elle ne prouve pas sa véracité sémantique.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.alloc import optimal_io_chunk
from core.quality_gates import _SKIP_DIRS

CHAIN_SCHEMA = "khemkapital_agent_code_chain_v1"
GENESIS_PREV_HASH = "0" * 64
_CODE_EXTS = frozenset({".py", ".ipynb"})
_MATH_FUNCS = frozenset({
    "sqrt", "log", "log10", "log2", "exp", "sin", "cos", "tan",
    "mean", "std", "var", "sum", "cumsum", "cummax", "dot", "matmul", "norm",
})
_LATEX_RE = re.compile(r"\$\$([^$]{3,400})\$\$|\$([^$\n]{3,240})\$")
_HEADING_RE = re.compile(r"^\s{0,3}(#{1,4})\s+(.+)$", re.M)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", (text or "").strip())
    return cleaned.strip("._") or "node"


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8", errors="replace")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    try:
        size = path.stat().st_size
    except OSError:
        size = 1024 * 1024
    chunk_sz = max(65536, optimal_io_chunk(size))
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_sz)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _format_arg_sig(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    parts = [a.arg for a in fn.args.posonlyargs]
    if parts:
        parts.append("/")
    parts.extend(a.arg for a in fn.args.args)
    if fn.args.vararg:
        parts.append(f"*{fn.args.vararg.arg}")
    elif fn.args.kwonlyargs:
        parts.append("*")
    parts.extend(a.arg for a in fn.args.kwonlyargs)
    if fn.args.kwarg:
        parts.append(f"**{fn.args.kwarg.arg}")
    prefix = "async def " if isinstance(fn, ast.AsyncFunctionDef) else "def "
    return f"{prefix}{fn.name}({', '.join(parts)})"


def _extract_formulas_from_ast(node: ast.AST, source_lines: list[str], *, limit: int = 16) -> list[str]:
    """Deterministically extract compact arithmetic/math assignments and LaTeX snippets from Python AST."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(expr: str) -> None:
        clean = " ".join(expr.strip().split())[:140]
        if clean and clean not in seen and len(found) < limit:
            seen.add(clean)
            found.append(clean)

    for sub in ast.walk(node):
        if isinstance(sub, ast.Assign) and len(sub.targets) == 1:
            has_math = any(
                isinstance(n, ast.BinOp)
                or (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _MATH_FUNCS)
                or (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in _MATH_FUNCS)
                for n in ast.walk(sub.value)
            )
            if has_math:
                ln = getattr(sub, "lineno", 0)
                if 1 <= ln <= len(source_lines):
                    raw_line = source_lines[ln - 1].strip()
                    if any(op in raw_line for op in ("+", "-", "*", "/", "**", "(")) and not raw_line.startswith(("#", '"', "'")):
                        # Skip trivial string/list concatenation noise
                        if not any(q in raw_line for q in ('f"', "f'", '".join', "'.join")):
                            _add(raw_line)
    return found


def _extract_latex(text: str, *, limit: int = 12) -> list[str]:
    out: list[str] = []
    for m in _LATEX_RE.finditer(text or ""):
        eq = (m.group(1) or m.group(2) or "").strip()
        if eq and eq not in out:
            out.append(eq[:140])
            if len(out) >= limit:
                break
    return out


def _collect_vars_and_imports(tree: ast.AST) -> tuple[list[str], list[str], list[str], list[str]]:
    """Return ``(imports, calls, defines_vars, reads_vars)`` for a code block/cell."""
    imports: list[str] = []
    calls: list[str] = []
    defines: list[str] = []
    reads: list[str] = []
    imp_seen, call_seen, def_seen, read_seen = set(), set(), set(), set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                name = a.name
                if name not in imp_seen:
                    imp_seen.add(name)
                    imports.append(name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for a in node.names:
                full = f"{mod}.{a.name}" if mod else a.name
                if full not in imp_seen:
                    imp_seen.add(full)
                    imports.append(full)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                cname = node.func.id
            elif isinstance(node.func, ast.Attribute):
                cname = node.func.attr
            else:
                cname = ""
            if cname and cname not in call_seen:
                call_seen.add(cname)
                calls.append(cname)
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store):
                if not node.id.startswith("_") and node.id not in def_seen:
                    def_seen.add(node.id)
                    defines.append(node.id)
            elif isinstance(node.ctx, ast.Load):
                if not node.id.startswith("_") and node.id not in read_seen:
                    read_seen.add(node.id)
                    reads.append(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not node.name.startswith("_") and node.name not in def_seen:
                def_seen.add(node.name)
                defines.append(node.name)

    return imports, calls, defines, reads


def _extract_symbols_from_tree(tree: ast.Module, lines: list[str], *, line_offset: int = 0) -> list[dict]:
    symbols: list[dict] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = (ast.get_docstring(node) or "").splitlines()
            calls = sorted({
                (c.func.id if isinstance(c.func, ast.Name) else (c.func.attr if isinstance(c.func, ast.Attribute) else ""))
                for c in ast.walk(node)
                if isinstance(c, ast.Call)
            } - {""})
            symbols.append({
                "name": node.name,
                "kind": "function",
                "signature": _format_arg_sig(node),
                "start_line": int(node.lineno) + line_offset,
                "end_line": int(getattr(node, "end_lineno", node.lineno)) + line_offset,
                "doc": (doc[0][:120] if doc else ""),
                "calls": calls[:20],
                "formulas": _extract_formulas_from_ast(node, lines, limit=8),
            })
        elif isinstance(node, ast.ClassDef):
            doc = (ast.get_docstring(node) or "").splitlines()
            methods = [
                {
                    "name": m.name,
                    "signature": _format_arg_sig(m),
                    "start_line": int(m.lineno) + line_offset,
                    "end_line": int(getattr(m, "end_lineno", m.lineno)) + line_offset,
                }
                for m in node.body
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            symbols.append({
                "name": node.name,
                "kind": "class",
                "signature": f"class {node.name}",
                "start_line": int(node.lineno) + line_offset,
                "end_line": int(getattr(node, "end_lineno", node.lineno)) + line_offset,
                "doc": (doc[0][:120] if doc else ""),
                "methods": methods[:30],
                "formulas": _extract_formulas_from_ast(node, lines, limit=8),
            })
    return symbols


def parse_python_file(file_path: Path, rel_path: str) -> dict:
    """Parse a single Python file via AST without executing it or sending raw code to the LLM."""
    raw = file_path.read_text(encoding="utf-8", errors="replace")
    lines = raw.splitlines()
    digest = sha256_file(file_path)
    try:
        tree = ast.parse(raw)
    except SyntaxError as exc:
        return {
            "path": rel_path,
            "kind": "python",
            "status": "syntax_error",
            "content_sha256": digest,
            "total_lines": len(lines),
            "syntax_error": f"line {exc.lineno}: {exc.msg}",
            "symbols": [],
            "imports": [],
            "calls": [],
            "formulas": [],
            "cells": [],
        }
    imports, calls, _defs, _reads = _collect_vars_and_imports(tree)
    symbols = _extract_symbols_from_tree(tree, lines)
    formulas = _extract_formulas_from_ast(tree, lines, limit=24)
    return {
        "path": rel_path,
        "kind": "python",
        "status": "mapped",
        "content_sha256": digest,
        "total_lines": len(lines),
        "symbols": symbols,
        "imports": imports,
        "calls": calls,
        "formulas": formulas,
        "cells": [],
    }


def _summarize_cell_outputs(outputs: Any) -> str:
    if not isinstance(outputs, list) or not outputs:
        return "none"
    imgs = 0
    htmls = 0
    text_lines = 0
    errs = 0
    for out in outputs:
        if not isinstance(out, dict):
            continue
        otype = str(out.get("output_type") or "")
        if otype == "error":
            errs += 1
        data = out.get("data") if isinstance(out.get("data"), dict) else {}
        if any(k.startswith("image/") for k in data):
            imgs += 1
        if "text/html" in data:
            htmls += 1
        txt = out.get("text")
        if isinstance(txt, list):
            text_lines += len(txt)
        elif isinstance(txt, str):
            text_lines += len(txt.splitlines())
    parts = []
    if imgs:
        parts.append(f"{imgs} img")
    if htmls:
        parts.append(f"{htmls} html")
    if text_lines:
        parts.append(f"{text_lines} text_lines")
    if errs:
        parts.append(f"{errs} error")
    return ", ".join(parts) if parts else f"{len(outputs)} out"


def _cell_source_text(cell: dict) -> str:
    src = cell.get("source", "")
    if isinstance(src, list):
        return "".join(str(x) for x in src)
    return str(src or "")


def _fallback_scan_truncated_ipynb(raw: str, rel_path: str, digest: str) -> dict:
    """Best-effort cell header recovery when a `.ipynb` JSON file is truncated/corrupted on disk."""
    raw_lines = raw.splitlines()
    hits = []
    for m in re.finditer(r'"cell_type"\s*:\s*"(code|markdown)"', raw):
        hits.append({"cell_idx": len(hits), "cell_type": m.group(1), "approx_char": m.start()})
    return {
        "path": rel_path,
        "kind": "notebook",
        "status": "corrupt_or_truncated",
        "content_sha256": digest,
        "total_lines": len(raw_lines),
        "raw_file_lines": len(raw_lines),
        "error": "JSON parse failed (file truncated or corrupted on disk)",
        "recovered_cell_markers": len(hits),
        "symbols": [],
        "imports": [],
        "calls": [],
        "formulas": _extract_latex(raw, limit=16),
        "cells": [],
        "cell_deps": {},
    }


def _split_giant_cell_chunks(src_lines: list[str], symbols: list[dict], *, chunk_lines: int = 200) -> list[dict]:
    """Split a giant notebook cell (> ``chunk_lines``) cleanly along AST symbols or numbered line windows."""
    total = len(src_lines)
    if total <= chunk_lines:
        return []
    chunks: list[dict] = []
    if symbols:
        cursor = 1
        for sym in symbols:
            s_ln = int(sym["start_line"])
            e_ln = int(sym["end_line"])
            if s_ln > cursor:
                chunks.append({"label": f"lines_{cursor}_{s_ln - 1}", "start_line": cursor, "end_line": s_ln - 1})
            chunks.append({"label": sym["name"], "start_line": s_ln, "end_line": e_ln})
            cursor = e_ln + 1
        if cursor <= total:
            chunks.append({"label": f"lines_{cursor}_{total}", "start_line": cursor, "end_line": total})
        # Further slice any non-symbol region that is still giant
        final_chunks: list[dict] = []
        for ch in chunks:
            span = ch["end_line"] - ch["start_line"] + 1
            if span > chunk_lines and ch["label"].startswith("lines_"):
                for st in range(ch["start_line"], ch["end_line"] + 1, chunk_lines):
                    en = min(ch["end_line"], st + chunk_lines - 1)
                    final_chunks.append({"label": f"lines_{st}_{en}", "start_line": st, "end_line": en})
            else:
                final_chunks.append(ch)
        return final_chunks
    for st in range(1, total + 1, chunk_lines):
        en = min(total, st + chunk_lines - 1)
        chunks.append({"label": f"lines_{st}_{en}", "start_line": st, "end_line": en})
    return chunks


def parse_notebook_file(file_path: Path, rel_path: str, *, giant_cell_lines: int = 200) -> dict:
    """Parse a Jupyter `.ipynb` cell-by-cell, stripping heavy outputs and splitting giant cells."""
    raw = file_path.read_text(encoding="utf-8", errors="replace")
    raw_file_lines = len(raw.splitlines())
    digest = sha256_file(file_path)
    try:
        nb = json.loads(raw)
        if not isinstance(nb, dict) or not isinstance(nb.get("cells"), list):
            return _fallback_scan_truncated_ipynb(raw, rel_path, digest)
    except Exception:
        return _fallback_scan_truncated_ipynb(raw, rel_path, digest)

    cells_out: list[dict] = []
    all_symbols: list[dict] = []
    all_imports: list[str] = []
    all_formulas: list[str] = []
    var_owner: dict[str, int] = {}
    cell_deps: dict[str, list[int]] = {}
    total_source_lines = 0
    last_heading = ""

    for idx, cell in enumerate(nb["cells"]):
        if not isinstance(cell, dict):
            continue
        ctype = str(cell.get("cell_type") or "code")
        src = _cell_source_text(cell)
        src_lines = src.splitlines()
        n_lines = len(src_lines)
        total_source_lines += n_lines
        c_hash = sha256_text(src)
        out_summary = _summarize_cell_outputs(cell.get("outputs")) if ctype == "code" else "n/a"

        if ctype == "markdown":
            hm = _HEADING_RE.search(src)
            if hm:
                last_heading = hm.group(2).strip()[:100]
            eqs = _extract_latex(src, limit=8)
            all_formulas.extend(e for e in eqs if e not in all_formulas)
            cells_out.append({
                "cell_idx": idx,
                "cell_type": "markdown",
                "title": (hm.group(2).strip()[:100] if hm else last_heading),
                "lines": n_lines,
                "sha256": c_hash[:16],
                "symbols": [],
                "imports": [],
                "formulas": eqs,
                "deps_from": [],
                "outputs_summary": "n/a",
                "chunks": _split_giant_cell_chunks(src_lines, [], chunk_lines=giant_cell_lines),
            })
            continue

        # Preserve IPython magics / shell lines as semantic comments while keeping real line indices.
        cleaned_lines = [
            (
                f"pass  # [SHELL] {ln.lstrip()[1:].strip()}"
                if ln.lstrip().startswith("!")
                else (f"pass  # [MAGIC] {ln.lstrip()}" if ln.lstrip().startswith("%") else ln)
            )
            for ln in src_lines
        ]
        cleaned_src = "\n".join(cleaned_lines)
        symbols: list[dict] = []
        imports: list[str] = []
        formulas: list[str] = []
        defines: list[str] = []
        reads: list[str] = []
        parse_status = "ok"
        try:
            tree = ast.parse(cleaned_src)
            imports, _calls, defines, reads = _collect_vars_and_imports(tree)
            symbols = _extract_symbols_from_tree(tree, src_lines)
            formulas = _extract_formulas_from_ast(tree, src_lines, limit=12)
        except SyntaxError:
            parse_status = "syntax_error"

        # Compute real inter-cell data dependencies from reads vs previously defined variables.
        deps_from = sorted({var_owner[v] for v in reads if v in var_owner and var_owner[v] != idx})
        for v in defines:
            var_owner[v] = idx
        if deps_from:
            cell_deps[str(idx)] = deps_from

        for imp in imports:
            if imp not in all_imports:
                all_imports.append(imp)
        for eq in formulas:
            if eq not in all_formulas:
                all_formulas.append(eq)
        for sym in symbols:
            all_symbols.append({**sym, "cell_idx": idx})

        cells_out.append({
            "cell_idx": idx,
            "cell_type": "code",
            "title": last_heading,
            "lines": n_lines,
            "sha256": c_hash[:16],
            "parse_status": parse_status,
            "symbols": [s["name"] for s in symbols],
            "symbol_details": symbols,
            "imports": imports,
            "defines_vars": defines,
            "reads_vars": reads,
            "formulas": formulas,
            "deps_from": deps_from,
            "outputs_summary": out_summary,
            "chunks": _split_giant_cell_chunks(src_lines, symbols, chunk_lines=giant_cell_lines),
        })

    return {
        "path": rel_path,
        "kind": "notebook",
        "status": "mapped",
        "content_sha256": digest,
        "total_lines": total_source_lines,
        "raw_file_lines": raw_file_lines,
        "cell_count": len(cells_out),
        "symbols": all_symbols,
        "imports": all_imports,
        "calls": [],
        "formulas": all_formulas,
        "cells": cells_out,
        "cell_deps": cell_deps,
    }


class CodeChain:
    """Append-only SHA-256 code/blueprint/source blockchain backed by Obsidian Markdown cards."""

    def __init__(self, workspace_root: str | Path, vault_dir: str | Path):
        self.workspace_root = Path(workspace_root).resolve()
        self.vault_dir = Path(vault_dir).resolve()
        self.ledger_dir = self.vault_dir / "ledger"
        self.map_dir = self.vault_dir / "code_map"
        self.cells_dir = self.map_dir / "cells"
        self.sources_dir = self.vault_dir / "sources"
        self.chain_path = self.ledger_dir / "chain.jsonl"
        self.head_path = self.ledger_dir / "head.json"
        self._lock = threading.RLock()

        for d in (self.ledger_dir, self.map_dir, self.cells_dir, self.sources_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._blocks: list[dict] = []
        self._file_state: dict[str, dict] = {}
        self._blueprints: dict[str, dict] = {}
        self._sources: dict[str, dict] = {}
        self._links: list[dict] = []
        self._feedback_events = {}
        self._ledger_stamp = None
        if self.chain_path.exists() or self.head_path.exists():
            self._load_chain()
        if not self._blocks:
            self._append_block(
                kind="genesis",
                target=str(self.workspace_root.name or "workspace"),
                content_sha256=sha256_text(str(self.workspace_root)),
                status="genesis",
                note="CodeChain genesis block",
            )

    def _compute_hash(self, block_wo_hash: dict) -> str:
        return sha256_text(_canonical_json(block_wo_hash))

    def _stamp(self):
        return tuple((p.stat().st_size, p.stat().st_mtime_ns) if p.is_file() else None
                     for p in (self.chain_path, self.head_path))

    def _read_verified(self):
        blocks = []
        expected = GENESIS_PREV_HASH
        try:
            with self.chain_path.open(encoding="utf8") as stream:
                for line in stream:
                    block = json.loads(line)
                    if not isinstance(block, dict) or block.get("index") != len(blocks):
                        raise ValueError("index discontinuity")
                    if block.get("prev_hash") != expected:
                        raise ValueError("prev_hash mismatch")
                    expected = self._compute_hash({k:v for k,v in block.items() if k != "block_hash"})
                    if block.get("block_hash") != expected:
                        raise ValueError("block_hash mismatch")
                    blocks.append(block)
            head = json.loads(self.head_path.read_text(encoding="utf8"))
            if (not blocks or blocks[0].get("kind") != "genesis" or not isinstance(head, dict)
                    or head.get("height") != len(blocks) or head.get("head_hash") != expected):
                raise ValueError("ledger head mismatch")
        except (OSError, ValueError, TypeError) as exc:
            return [], {"ok": False, "broken_at": len(blocks), "reason": str(exc)}
        return blocks, {"ok": True, "blocks":len(blocks), "head_hash":expected[:16]}

    def _load_chain(self):
        blocks, result = self._read_verified()
        if not result["ok"]:
            raise ValueError(f"Invalid ledger at {result['broken_at']}: {result['reason']}")
        self._blocks = blocks
        self._file_state.clear()
        self._blueprints.clear()
        self._sources.clear()
        self._links.clear()
        self._feedback_events.clear()
        for block in blocks:
            self._index_block(block)
        self._ledger_stamp = self._stamp()

    def _index_block(self, blk: dict) -> None:
        event = (blk.get("meta") or {}).get("event")
        if event:
            self._feedback_events[event] = blk
        kind = str(blk.get("kind") or "")
        target = str(blk.get("target") or "")
        base_target = target.split("::", 1)[0]
        if kind in ("blueprint", "amendment") and base_target:
            self._blueprints[base_target] = blk
            self._file_state.setdefault(base_target, {
                "path": base_target,
                "status": "planned",
                "content_sha256": blk.get("content_sha256", ""),
                "last_block": blk["index"],
                "last_hash": blk["block_hash"],
            })
            if self._file_state[base_target].get("status") != "verified":
                self._file_state[base_target]["status"] = "planned" if kind == "blueprint" else self._file_state[base_target].get("status", "planned")
        elif kind in ("map", "implemented", "drift", "corrupt_or_truncated") and base_target:
            cur = self._file_state.get(base_target, {})
            self._file_state[base_target] = {
                **cur,
                "path": base_target,
                "status": str(blk.get("status") or kind),
                "content_sha256": str(blk.get("content_sha256") or ""),
                "symbols": list((blk.get("symbols_delta") or {}).get("added") or cur.get("symbols") or []),
                "formulas": list(blk.get("formulas") or cur.get("formulas") or []),
                "dependencies": dict(blk.get("dependencies") or cur.get("dependencies") or {}),
                "last_block": blk["index"],
                "last_hash": blk["block_hash"],
            }
        elif kind == "verified" and base_target:
            cur = self._file_state.get(base_target, {"path": base_target})
            cur["status"] = "verified"
            cur["evidence"] = blk.get("evidence")
            cur["last_block"] = blk["index"]
            cur["last_hash"] = blk["block_hash"]
            self._file_state[base_target] = cur
        elif kind == "source":
            self._sources[target] = blk
        elif kind == "source_link":
            self._links.append(blk)

    def _append_block(
        self,
        *,
        kind: str,
        target: str,
        content_sha256: str,
        status: str,
        symbols_delta: dict | None = None,
        dependencies: dict | None = None,
        formulas: list[str] | None = None,
        cross_links: list[dict] | None = None,
        evidence: dict | None = None,
        note: str = "",
        meta: dict | None = None,
    ) -> dict:
        with self._lock:
            if self._ledger_stamp is not None and self._stamp() != self._ledger_stamp:
                self._load_chain()
            if meta and meta.get("event") in self._feedback_events:
                return self._feedback_events[meta["event"]]
            idx = len(self._blocks)
            prev_hash = self._blocks[-1]["block_hash"] if self._blocks else GENESIS_PREV_HASH
            blk: dict = {
                "schema": CHAIN_SCHEMA,
                "index": idx,
                "timestamp": _utc_now(),
                "prev_hash": prev_hash,
                "kind": kind,
                "target": target,
                "content_sha256": content_sha256,
                "status": status,
                "symbols_delta": symbols_delta or {"added": [], "removed": [], "modified": []},
                "dependencies": dependencies or {},
                "formulas": list(formulas or []),
                "cross_links": list(cross_links or []),
                "evidence": evidence,
            }
            if note:
                blk["note"] = note[:320]
            if meta:
                blk["meta"] = meta
            blk["block_hash"] = self._compute_hash(blk)
            with self.chain_path.open("a", encoding="utf-8") as fh:
                fh.write(_canonical_json(blk) + "\n")
            self._blocks.append(blk)
            self._index_block(blk)
            self._write_head()
            return blk

    def _write_head(self) -> None:
        head = {
            "schema": CHAIN_SCHEMA,
            "height": len(self._blocks),
            "head_hash": self._blocks[-1]["block_hash"] if self._blocks else GENESIS_PREV_HASH,
            "updated_at": _utc_now(),
            "files_tracked": len(self._file_state),
            "blueprints": len(self._blueprints),
            "sources": len(self._sources),
        }
        tmp = self.head_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(head, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.head_path)
        self._ledger_stamp = self._stamp()

    def _rel(self, raw_path: str | Path) -> tuple[Path, str]:
        p = Path(raw_path)
        fp = (p if p.is_absolute() else (self.workspace_root / p)).resolve()
        if fp != self.workspace_root and self.workspace_root not in fp.parents:
            raise ValueError(f"Path outside workspace root ({self.workspace_root}): {raw_path}")
        return fp, fp.relative_to(self.workspace_root).as_posix()

    def _write_code_card(self, info: dict, block: dict) -> Path:
        rel = info["path"]
        slug = _slug(rel)
        card_path = self.map_dir / f"{slug}.md"
        status = info.get("status", "mapped")
        sector = "-" if status in ("corrupt_or_truncated", "syntax_error") else "+"
        syms = info.get("symbols") or []
        sym_lines = []
        for s in syms:
            if isinstance(s, dict):
                c_tag = f"cell {s['cell_idx']} " if "cell_idx" in s else ""
                sym_lines.append(f"- `{s.get('signature', s.get('name'))}` ({c_tag}L{s.get('start_line')}-{s.get('end_line')})")
            else:
                sym_lines.append(f"- `{s}`")
        formulas = info.get("formulas") or []
        imports = info.get("imports") or []
        cell_lines = []
        if info.get("kind") == "notebook":
            for c in (info.get("cells") or []):
                c_slug = f"{slug}_c{c['cell_idx']}"
                c_card = self.cells_dir / f"{c_slug}.md"
                deps = ", ".join(f"cell {d}" for d in c.get("deps_from") or [])
                chunks = c.get("chunks") or []
                c_body = [
                    "---",
                    f'slot_id: "cell:{rel}#{c["cell_idx"]}"',
                    'kind: "code"',
                    'source_role: "CODECHAIN"',
                    f'sector: "{sector}"',
                    f'verified: {"true" if c.get("parse_status", "ok") == "ok" else "false"}',
                    f'sha256: "{c["sha256"]}"',
                    f'block_index: {block["index"]}',
                    "tags:",
                    "  - codechain",
                    "  - notebook_cell",
                    "---",
                    "",
                    f"# {rel} — Cell {c['cell_idx']} ({c['cell_type']}, {c['lines']} lines)",
                    f"- Title: {c.get('title') or '-'}",
                    f"- Outputs: {c.get('outputs_summary', 'n/a')}",
                    f"- Symbols: {', '.join(c.get('symbols') or []) or '-'}",
                    f"- Deps from: {deps or '-'}",
                    f"- Formulas: {' | '.join(c.get('formulas') or []) or '-'}",
                ]
                if chunks:
                    c_body.append(f"- Giant cell chunks ({len(chunks)}): " + ", ".join(f"{ch['label']}(L{ch['start_line']}-{ch['end_line']})" for ch in chunks[:16]))
                c_card.write_text("\n".join(c_body) + "\n", encoding="utf-8")
                cell_lines.append(f"- [[{c_slug}]] ({c['cell_type']}, {c['lines']}L, {c.get('outputs_summary', 'n/a')})")

        lines = [
            "---",
            f'slot_id: "code:{rel}"',
            'kind: "code"',
            'source_role: "CODECHAIN"',
            f'sector: "{sector}"',
            f'verified: {"true" if status == "verified" else "false"}',
            f'status: "{status}"',
            f'content_sha256: "{info["content_sha256"]}"',
            f'block_index: {block["index"]}',
            f'block_hash: "{block["block_hash"][:16]}"',
            f'total_lines: {info.get("total_lines", 0)}',
            "tags:",
            "  - codechain",
            f"  - kind/{info.get('kind', 'file')}",
            "---",
            "",
            f"# {rel}",
            f"- Status: `{status}` | Block: `#{block['index']}` (`{block['block_hash'][:12]}`) | Lines: `{info.get('total_lines', 0)}`",
            f"- SHA-256: `{info['content_sha256'][:24]}`",
        ]
        if imports:
            lines.append("- Imports: " + ", ".join(f"`{i}`" for i in imports[:25]))
        if sym_lines:
            lines.append("\n## Symbols")
            lines.extend(sym_lines)
        if formulas:
            lines.append("\n## Formulas / Math")
            lines.extend(f"- `{f}`" for f in formulas[:20])
        if cell_lines:
            lines.append("\n## Notebook Cells")
            lines.extend(cell_lines)
        card_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return card_path

    def map_file(self, raw_path: str | Path, *, force: bool = False) -> dict:
        """Incrementally parse and seal one ``.py`` or ``.ipynb`` file into Obsidian + SHA-256 chain."""
        fp, rel = self._rel(raw_path)
        if not fp.is_file() or fp.suffix.lower() not in _CODE_EXTS:
            raise ValueError(f"Unsupported file for CodeChain: {rel}")

        cur_sha = sha256_file(fp)
        prev = self._file_state.get(rel)
        if not force and prev and prev.get("content_sha256") == cur_sha and prev.get("status") not in ("planned",):
            return {"path": rel, "action": "unchanged", "block_index": prev["last_block"], "sha256": cur_sha[:16]}

        info = parse_notebook_file(fp, rel) if fp.suffix.lower() == ".ipynb" else parse_python_file(fp, rel)
        prev_syms = set(prev.get("symbols") or []) if prev else set()
        new_syms = {s["name"] if isinstance(s, dict) else str(s) for s in (info.get("symbols") or [])}
        delta = {
            "added": sorted(new_syms - prev_syms),
            "removed": sorted(prev_syms - new_syms),
            "modified": sorted(new_syms & prev_syms) if (prev and prev.get("content_sha256") != cur_sha) else [],
        }
        kind = "corrupt_or_truncated" if info["status"] == "corrupt_or_truncated" else (
            "drift" if (prev and prev.get("status") in ("mapped", "verified", "implemented") and prev.get("content_sha256") != cur_sha)
            else "map"
        )
        blk = self._append_block(
            kind=kind,
            target=rel,
            content_sha256=info["content_sha256"],
            status=info["status"],
            symbols_delta=delta,
            dependencies={"imports": info.get("imports") or [], "cell_deps": info.get("cell_deps") or {}},
            formulas=info.get("formulas") or [],
            meta={
                "kind": info["kind"],
                "total_lines": info.get("total_lines", 0),
                "raw_file_lines": info.get("raw_file_lines", info.get("total_lines", 0)),
                "cell_count": info.get("cell_count", 0),
            },
        )
        card = self._write_code_card(info, blk)
        return {
            "path": rel,
            "action": kind,
            "status": info["status"],
            "total_lines": info.get("total_lines", 0),
            "symbols_count": len(new_syms),
            "cells_count": info.get("cell_count", 0),
            "block_index": blk["index"],
            "block_hash": blk["block_hash"][:16],
            "card": str(card),
        }

    def map_path(self, raw_path: str | Path = ".", *, force: bool = False) -> dict:
        """Map one file or recursively cartograph an entire workspace/pipeline (0 LLM tokens)."""
        fp, rel = self._rel(raw_path or ".")
        if fp.is_file():
            return {"mapped": [self.map_file(fp, force=force)], "skipped_unchanged": 0, "errors": []}

        mapped: list[dict] = []
        unchanged = 0
        errors: list[str] = []
        for cand in sorted(fp.rglob("*")):
            if not cand.is_file() or cand.suffix.lower() not in _CODE_EXTS:
                continue
            if any(part in _SKIP_DIRS or part.startswith("__00 ") for part in cand.parts):
                continue
            try:
                res = self.map_file(cand, force=force)
                if res["action"] == "unchanged":
                    unchanged += 1
                else:
                    mapped.append(res)
            except Exception as exc:
                errors.append(f"{cand.name}: {exc}")
        return {
            "root": rel,
            "mapped_count": len(mapped),
            "skipped_unchanged": unchanged,
            "errors": errors,
            "files": [
                {
                    "path": m["path"],
                    "lines": m.get("total_lines", 0),
                    "cells": m.get("cells_count", 0),
                    "symbols_count": m.get("symbols_count", 0),
                }
                for m in mapped
            ],
            "head": self.summary(),
        }

    def register_blueprint(self, entries: list[dict]) -> list[dict]:
        """Declare and seal planned files/cells/symbols/formulas/tests BEFORE writing any new code."""
        if not entries or not isinstance(entries, list):
            raise ValueError("blueprint entries must be a non-empty list of objects")
        blocks: list[dict] = []
        valid_items: list[tuple[dict, str]] = []
        for item in entries:
            if not isinstance(item, dict):
                continue
            raw_p = (
                item.get("path")
                or item.get("file")
                or item.get("name")
                or item.get("test_script")
                or item.get("test_file")
                or item.get("module")
            )
            if not raw_p or not isinstance(raw_p, str):
                continue
            p_cand = raw_p.strip()
            if not p_cand:
                continue
            try:
                fp_chk, rel_chk = self._rel(p_cand)
            except Exception:
                continue
            # Never seal a directory path (e.g. "notebooks") as a blueprint file node.
            if fp_chk.is_dir():
                continue
            if not any(rel_chk.lower().endswith(ext) for ext in (".py", ".ipynb", ".md", ".txt", ".json", ".csv")):
                continue
            valid_items.append((item, rel_chk))
        if not valid_items:
            raise ValueError("each blueprint entry requires 'path' (or 'file'/'name')")
        for item, rel in valid_items:

            def _as_list(v) -> list:
                if v is None or isinstance(v, (bool, int, float)):
                    return []
                if isinstance(v, (list, tuple, set)):
                    return list(v)
                return [v]

            raw_syms = _as_list(item.get("symbols"))
            if not raw_syms:
                for alt_key in ("functions", "methods", "classes"):
                    alt_val = item.get(alt_key)
                    if isinstance(alt_val, dict):
                        raw_syms.extend(str(k) for k in alt_val.keys() if str(k).strip())
                    elif isinstance(alt_val, (list, tuple, set)):
                        for el in alt_val:
                            if isinstance(el, dict) and el.get("name"):
                                raw_syms.append(str(el["name"]))
                            elif el:
                                raw_syms.append(str(el))
            # Normalize symbol dicts (e.g. {"name": "foo"}) into clean names.
            norm_syms: list[str] = []
            for s in raw_syms:
                sn = str(s.get("name") if isinstance(s, dict) else s).strip()
                if sn and sn not in norm_syms:
                    norm_syms.append(sn)

            spec = {
                "path": rel,
                "kind": str(item.get("kind") or ("notebook" if rel.endswith(".ipynb") else "python")),
                "symbols": norm_syms,
                "inputs": _as_list(item.get("inputs")),
                "outputs": _as_list(item.get("outputs")),
                "dependencies": _as_list(item.get("dependencies")),
                "formulas": _as_list(item.get("formulas")),
                "tests": _as_list(item.get("tests")),
                "cells": _as_list(item.get("cells")),
            }
            blk = self._append_block(
                kind="blueprint",
                target=rel,
                content_sha256=sha256_text(_canonical_json(spec)),
                status="planned",
                symbols_delta={"added": [str(s) for s in spec["symbols"]], "removed": [], "modified": []},
                dependencies={"declared": spec["dependencies"], "inputs": spec["inputs"], "outputs": spec["outputs"]},
                formulas=[str(f) for f in spec["formulas"]],
                note=str(item.get("summary") or "Blueprint registered before implementation"),
                meta=spec,
            )
            self._write_code_card(
                {
                    "path": rel,
                    "kind": spec["kind"],
                    "status": "planned",
                    "content_sha256": blk["content_sha256"],
                    "total_lines": 0,
                    "symbols": spec["symbols"],
                    "imports": spec["dependencies"],
                    "formulas": spec["formulas"],
                    "cells": [],
                },
                blk,
            )
            blocks.append({"path": rel, "block_index": blk["index"], "block_hash": blk["block_hash"][:16]})
        return blocks

    def amend_blueprint(self, target_path: str, reason: str, spec: dict | None = None) -> dict:
        """Append an immutable blueprint amendment block while preserving the original plan in history."""
        _, rel = self._rel(target_path)
        payload = {"reason": str(reason), "spec": dict(spec or {})}
        blk = self._append_block(
            kind="amendment",
            target=rel,
            content_sha256=sha256_text(_canonical_json(payload)),
            status="planned",
            symbols_delta={"added": list((spec or {}).get("symbols") or []), "removed": [], "modified": []},
            dependencies={"declared": list((spec or {}).get("dependencies") or [])},
            formulas=list((spec or {}).get("formulas") or []),
            note=str(reason),
            meta=payload,
        )
        return {"path": rel, "block_index": blk["index"], "block_hash": blk["block_hash"][:16]}

    def is_blueprinted(self, raw_path: str | Path) -> bool:
        """Return True if ``raw_path`` already has a sealed blueprint or tracked block in the chain."""
        try:
            _, rel = self._rel(raw_path)
        except Exception:
            return False
        with self._lock:
            return (rel in self._blueprints) or (rel in self._file_state)

    def get_blueprint_symbols(self, raw_path: str | Path) -> list[str]:
        """Return planned symbol names declared in the latest blueprint/amendment for ``raw_path``."""
        try:
            _, rel = self._rel(raw_path)
        except Exception:
            return []
        with self._lock:
            bp = self._blueprints.get(rel) or {}
            syms = list((bp.get("meta") or {}).get("symbols") or bp.get("symbols") or [])
            # Apply any subsequent amendments declaring added symbols.
            for blk in self._blocks:
                if blk.get("kind") == "amendment" and blk.get("target") == rel:
                    for s in ((blk.get("symbols_delta") or {}).get("added") or []):
                        sn = str(s).strip()
                        if sn and sn not in syms:
                            syms.append(sn)
            return [str(s).strip() for s in syms if str(s).strip()]

    def record_feedback(self, data):
        from core.feedback import digest
        polarity = data["polarity"]
        return self._append_block(
            kind={"R-": "r_minus", "R+": "r_plus", "Sigma": "sigma"}[polarity],
            target=data["target"], content_sha256=digest(data),
            status={"R-": "error", "R+": "observed", "Sigma": "conflict"}[polarity],
            evidence={"proof_sha": data.get("proof_sha", "")},
            note=data["symptom"], meta=data,
        )

    def sync_r_minus(self, target: str, symptom: str, *, avoid_rule: str = "", source: str = "gate") -> dict:
        """Append a failure/R- block to the SHA-256 chain so errors & retries stay auditable."""
        try:
            _, rel = self._rel(target)
        except Exception:
            rel = str(target or "global").replace("\\", "/")
        blk = self._append_block(
            kind="r_minus",
            target=rel,
            content_sha256=sha256_text(f"{source}|{rel}|{symptom}"),
            status="error",
            note=(f"{symptom[:180]} | AVOID: {avoid_rule[:100]}" if avoid_rule else symptom[:220]),
            meta={"source": source, "symptom": symptom[:240], "avoid_rule": avoid_rule[:180]},
        )
        return {"target": rel, "block_index": blk["index"], "block_hash": blk["block_hash"][:16]}

    def check_write_allowed(self, raw_path: str | Path) -> tuple[bool, str]:
        """Enforce mandatory cartography (existing files) or blueprint (new files) before writing code."""
        fp, rel = self._rel(raw_path)
        if fp.suffix.lower() not in _CODE_EXTS:
            return True, ""
        # Existing file (brownfield): auto-map or record drift transparently (0 LLM tokens).
        if fp.is_file():
            self.map_file(fp)
            return True, ""
        # New file (greenfield): STRICT blueprint lock before the very first line of code.
        if rel in self._blueprints or rel in self._file_state:
            return True, ""
        # Allow companion test file (test_<mod>.py / <mod>_test.py) when <mod>.py is already blueprinted/tracked.
        fname = fp.name
        mod_stem = ""
        if fname.startswith("test_") and fname.endswith(".py"):
            mod_stem = fname[5:-3]
        elif fname.endswith("_test.py"):
            mod_stem = fname[:-8]
        if mod_stem:
            parent_rel = Path(rel).parent
            cand_rel = (parent_rel / f"{mod_stem}.py").as_posix().lstrip("./")
            if (
                cand_rel in self._blueprints
                or cand_rel in self._file_state
                or f"{mod_stem}.py" in self._blueprints
                or f"{mod_stem}.py" in self._file_state
            ):
                return True, ""
            cand_fp = fp.parent / f"{mod_stem}.py"
            if cand_fp.is_file():
                self.map_file(cand_fp)
                return True, ""
        stem = Path(rel).stem
        return (
            False,
            f"CodeChain: écriture bloquée pour '{rel}'. Declare first with: "
            f'{{"tool":"chain_blueprint","args":{{"entries":[{{"path":"{rel}","symbols":["main"],"dependencies":[],"formulas":[],"tests":["test_{stem}"]}}]}}}}',
        )

    def record_implemented(self, raw_path: str | Path, *, reason: str = "edit") -> dict:
        """Update Obsidian map card and append an ``implemented`` block after a successful write/edit."""
        fp, rel = self._rel(raw_path)
        if not fp.is_file() or fp.suffix.lower() not in _CODE_EXTS:
            return {}
        info = parse_notebook_file(fp, rel) if fp.suffix.lower() == ".ipynb" else parse_python_file(fp, rel)
        prev = self._file_state.get(rel) or {}
        prev_syms = set(prev.get("symbols") or [])
        new_syms = {s["name"] if isinstance(s, dict) else str(s) for s in (info.get("symbols") or [])}
        blk = self._append_block(
            kind="implemented",
            target=rel,
            content_sha256=info["content_sha256"],
            status="implemented",
            symbols_delta={
                "added": sorted(new_syms - prev_syms),
                "removed": sorted(prev_syms - new_syms),
                "modified": sorted(new_syms & prev_syms),
            },
            dependencies={"imports": info.get("imports") or [], "cell_deps": info.get("cell_deps") or {}},
            formulas=info.get("formulas") or [],
            note=reason,
            meta={"total_lines": info.get("total_lines", 0), "cell_count": info.get("cell_count", 0)},
        )
        self._write_code_card(info, blk)
        return {"path": rel, "block_index": blk["index"], "block_hash": blk["block_hash"][:16]}

    def record_verified(self, raw_path: str | Path, *, test_cmd: str, exit_code: int, proof_output: str = "") -> dict | None:
        """Seal a ``verified`` block linked to concrete passing test evidence (exit_code == 0)."""
        if int(exit_code) != 0:
            return None
        fp, rel = self._rel(raw_path)
        if not fp.is_file() or not proof_output.strip():
            return None
        sha = sha256_file(fp)
        blk = self._append_block(
            kind="verified",
            target=rel,
            content_sha256=sha,
            status="verified",
            evidence={
                "test_cmd": str(test_cmd)[:180],
                "exit_code": 0,
                "proof_sha256": sha256_text(proof_output),
            },
            note=f"Verified via {test_cmd[:100]}",
        )
        return {"path": rel, "block_index": blk["index"], "block_hash": blk["block_hash"][:16]}

    def register_source(
        self,
        source_id: str,
        title: str,
        *,
        url: str = "",
        condition: str = "",
        equation: str = "",
        result: str = "",
        limits: str = "",
        raw_text: str = "",
    ) -> dict:
        """Create and chain a thesis/paper/doc card inside ``vault/sources/``."""
        sid = str(source_id).strip()
        body_obj = {
            "source_id": sid,
            "title": str(title).strip(),
            "url": str(url).strip(),
            "condition": str(condition).strip(),
            "equation": str(equation).strip(),
            "result": str(result).strip(),
            "limits": str(limits).strip(),
        }
        digest = sha256_text(_canonical_json(body_obj) + raw_text)
        blk = self._append_block(
            kind="source",
            target=sid,
            content_sha256=digest,
            status="verified" if (condition or equation or result) else "draft",
            formulas=([equation] if equation else []),
            note=title[:160],
            meta=body_obj,
        )
        fp = self.sources_dir / f"{_slug(sid)}.md"
        lines = [
            "---",
            f'slot_id: "source:{sid}"',
            'kind: "fact"',
            'source_role: "SOURCE"',
            'sector: "+"',
            f'verified: {"true" if (condition or equation or result) else "false"}',
            f'content_sha256: "{digest}"',
            f'block_index: {blk["index"]}',
            "tags:",
            "  - codechain",
            "  - source",
            "---",
            "",
            f"# {title}",
            f"- ID: `{sid}`" + (f" | URL: {url}" if url else ""),
        ]
        if condition:
            lines.append(f"- Condition: {condition}")
        if equation:
            lines.append(f"- Equation: `{equation}`")
        if result:
            lines.append(f"- Result: {result}")
        if limits:
            lines.append(f"- Limits: {limits}")
        fp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return {"source_id": sid, "block_index": blk["index"], "card": str(fp)}

    def link_source(
        self,
        target: str,
        source_id: str,
        relation: int = 1,
        note: str = "",
        *,
        evidence_ledger=None,
    ) -> dict:
        """Cross-link a file/cell with a thesis/article source (``+1`` aligned F+, ``-1`` conflict Sigma)."""
        rel_sign = 1 if int(relation) >= 0 else -1
        sourced_ok = True
        if evidence_ledger is not None and note:
            rep = evidence_ledger.verify_claims(note)
            unverified_url = (not rep.get("checked")) and bool(re.search(r"https?://", note))
            if (not rep.get("ok", True)) or unverified_url:
                sourced_ok = False
                rel_sign = -1
                note = f"[NON SOURCÉ] {note}"
        status = "verified" if (rel_sign == 1 and sourced_ok) else "sigma_conflict"
        blk = self._append_block(
            kind="source_link",
            target=str(target),
            content_sha256=sha256_text(f"{target}|{source_id}|{rel_sign}|{note}"),
            status=status,
            cross_links=[{"source": str(source_id), "relation": rel_sign, "note": note[:200]}],
            note=note[:200],
        )
        return {
            "target": str(target),
            "source_id": str(source_id),
            "relation": rel_sign,
            "sector": ("F+" if rel_sign == 1 else "Sigma"),
            "sourced": sourced_ok,
            "block_index": blk["index"],
        }

    def verify_chain(self) -> dict:
        with self._lock:
            return self._read_verified()[1]

    def trace(self, target: str) -> list[dict]:
        """Return full immutable chain lineage for ``target`` (prefix/substring match on path or symbol)."""
        q = str(target or "").strip().lower()
        with self._lock:
            return [
                {
                    "index": b["index"],
                    "kind": b["kind"],
                    "target": b["target"],
                    "status": b["status"],
                    "block_hash": b["block_hash"][:12],
                    "cross_links": b.get("cross_links") or [],
                    "note": b.get("note", ""),
                }
                for b in self._blocks
                if not q or q in str(b.get("target") or "").lower()
            ]

    def read_symbol(self, raw_path: str | Path, symbol: str) -> dict:
        """Read ONLY the exact line range of ``symbol`` (function/class/method) from a ``.py`` file."""
        fp, rel = self._rel(raw_path)
        info = parse_python_file(fp, rel)
        lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
        target_name = str(symbol).strip()
        for sym in info.get("symbols") or []:
            if sym["name"] == target_name:
                st, en = int(sym["start_line"]), int(sym["end_line"])
                code = "\n".join(f"{i}: {lines[i - 1]}" for i in range(st, min(en, len(lines)) + 1))
                return {
                    "path": rel,
                    "symbol": target_name,
                    "signature": sym["signature"],
                    "start_line": st,
                    "end_line": en,
                    "total_lines": len(lines),
                    "code": code,
                    "formulas": sym.get("formulas") or [],
                }
            for m in sym.get("methods") or []:
                if m["name"] == target_name or f"{sym['name']}.{m['name']}" == target_name:
                    st, en = int(m["start_line"]), int(m["end_line"])
                    code = "\n".join(f"{i}: {lines[i - 1]}" for i in range(st, min(en, len(lines)) + 1))
                    return {
                        "path": rel,
                        "symbol": f"{sym['name']}.{m['name']}",
                        "signature": m["signature"],
                        "start_line": st,
                        "end_line": en,
                        "total_lines": len(lines),
                        "code": code,
                    }
        raise KeyError(f"Symbol '{target_name}' not found in {rel}")

    def read_notebook_cell(
        self,
        raw_path: str | Path,
        cell_idx: int,
        *,
        start_line: int | None = None,
        end_line: int | None = None,
        max_lines: int = 160,
    ) -> dict:
        """Read clean source lines of a single ``.ipynb`` cell with explicit pagination (no base64 outputs)."""
        fp, rel = self._rel(raw_path)
        nb = json.loads(fp.read_text(encoding="utf-8", errors="replace"))
        cells = nb.get("cells") or []
        idx = int(cell_idx)
        if idx < 0 or idx >= len(cells):
            raise IndexError(f"Cell index {idx} out of range (0..{len(cells) - 1})")
        cell = cells[idx]
        src_lines = _cell_source_text(cell).splitlines()
        total = len(src_lines)
        st = max(1, int(start_line or 1))
        cap = max(1, int(max_lines))
        note = ""
        if total == 0:
            en = 0
            body = ""
            note = "empty cell (0 lines)"
        elif st > total:
            en = total
            body = ""
            note = f"start_line {st} exceeds total_lines {total}; valid range is 1..{total}"
        else:
            en = min(total, int(end_line) if end_line is not None else (st + cap - 1))
            if en < st:
                en = min(total, st + cap - 1)
            body = "\n".join(f"{i}: {src_lines[i - 1]}" for i in range(st, en + 1))
        truncated = en < total
        res = {
            "path": rel,
            "cell_idx": idx,
            "cell_type": cell.get("cell_type", "code"),
            "outputs_summary": _summarize_cell_outputs(cell.get("outputs")),
            "start_line": st,
            "end_line": en,
            "total_lines": total,
            "truncated": truncated,
            "next_start_line": (en + 1 if truncated else None),
            "source": body,
        }
        if note:
            res["note"] = note
        return res

    def render_r_context(self, *, active_target: str | None = None, max_sealed: int = 12) -> str:
        """Deterministic ``R+`` / ``R-`` context block: full pointers for active/Sigma, 1-line compact for sealed."""
        with self._lock:
            r_plus: list[str] = []
            r_minus: list[str] = []
            sigma_open = [
                lk for lk in self._links
                if any(int(cl.get("relation", 1)) < 0 for cl in (lk.get("cross_links") or []))
            ]
            if active_target:
                st = self._file_state.get(active_target)
                if st:
                    syms = ", ".join((st.get("symbols") or [])[:12])
                    r_plus.append(
                        f"- [R+ ACTIVE {st['status']}] {active_target} block#{st['last_block']} "
                        f"sha={str(st['last_hash'])[:10]} syms=[{syms}]"
                    )
            for lk in sigma_open[-5:]:
                cl = (lk.get("cross_links") or [{}])[0]
                r_plus.append(
                    f"- [R+ SIGMA conflict] {lk['target']} <-> {cl.get('source', '?')}: {cl.get('note', '')[:120]}"
                )
            verified_items = [
                st for k, st in self._file_state.items()
                if st.get("status") == "verified" and k != active_target
            ]
            for st in verified_items[-max_sealed:]:
                r_minus.append(
                    f"- [R- V block#{st['last_block']} sha={str(st['last_hash'])[:10]}] {st['path']}"
                )
            if not r_plus and not r_minus:
                return ""
            parts = []
            if r_plus:
                parts.append("[R+ FOCUS]\n" + "\n".join(r_plus))
            if r_minus:
                parts.append("[R- SEALED]\n" + "\n".join(r_minus))
            return "\n".join(parts)

    def search_cells(self, query: str, *, limit: int = 8) -> list[dict]:
        """Fast 0-token search over mapped Obsidian cell cards to jump straight to relevant notebook cells."""
        raw_q = re.findall(r"[a-zA-Z0-9_À-ÿ]{3,}", (query or "").lower())
        stop = {
            "les", "des", "une", "dans", "pour", "avec", "sur", "que", "qui", "est", "sont",
            "mon", "ton", "son", "mes", "tes", "ses", "tout", "tous", "plus", "par", "sans",
            "module", "python", "code", "fichier", "notebook", "notebooks", "ligne", "lignes",
            "cellule", "cellules", "calcul", "calcule", "faire", "creer", "crée", "ecris", "écris",
            "the", "and", "for", "with", "from", "that", "this", "into", "your", "file", "test", "tests",
        }
        q_toks = list(dict.fromkeys(t for t in raw_q if t not in stop))
        if not q_toks or not self.cells_dir.is_dir():
            return []
        scored: list[tuple[int, dict]] = []
        for fp in sorted(self.cells_dir.glob("*.md")):
            try:
                txt = fp.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            low = txt.lower()
            hits = [t for t in q_toks if t in low]
            if not hits:
                continue
            m_slot = re.search(r'slot_id:\s*"cell:([^#"]+)#(\d+)"', txt)
            if not m_slot:
                continue
            # Bonus for hits inside Symbols or Formulas lines
            sym_line = next((ln for ln in txt.splitlines() if ln.startswith("- Symbols:")), "")
            eq_line = next((ln for ln in txt.splitlines() if ln.startswith("- Formulas:")), "")
            title_line = next((ln for ln in txt.splitlines() if ln.startswith("- Title:")), "")
            score = len(hits) * 2
            score += sum(2 for t in hits if t in sym_line.lower())
            score += sum(2 for t in hits if t in eq_line.lower())
            scored.append((
                score,
                {
                    "path": m_slot.group(1),
                    "cell_idx": int(m_slot.group(2)),
                    "score": score,
                    "hits": hits[:6],
                    "symbols": sym_line[10:].strip()[:120] if sym_line else "",
                    "title": title_line[8:].strip()[:80] if title_line else "",
                },
            ))
        scored.sort(key=lambda pair: (-pair[0], pair[1]["path"], pair[1]["cell_idx"]))
        return [item for _s, item in scored[: max(1, int(limit))]]

    def summary(self) -> dict:
        with self._lock:
            open_nodes = sum(1 for s in self._file_state.values() if s.get("status") != "verified")
            sigma_conflicts = sum(
                1 for lk in self._links
                if any(int(cl.get("relation", 1)) < 0 for cl in (lk.get("cross_links") or []))
            )
            return {
                "height": len(self._blocks),
                "head_hash": self._blocks[-1]["block_hash"][:16] if self._blocks else GENESIS_PREV_HASH[:16],
                "files_tracked": len(self._file_state),
                "blueprints": len(self._blueprints),
                "sources": len(self._sources),
                "open_nodes": open_nodes,
                "sigma_conflicts": sigma_conflicts,
            }
