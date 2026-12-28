"""Point d'entrée CLI unifié (probe, surgery, prequant, infer, agent, serve, ui, undo).

Chemin:
    CLI -> _build_stack() (MemoryBudget, ResidencyManager, SharedWeights, ZurekPointerMembrane, RoleEngine, FractalRouter)
        -> _build_code_chain() + IntrospectionController (Feedback)
        -> _default_tools(..., page_lines_fn=_make_page_lines_fn()) [pagination L2 + LogNormalTimeoutTracker L4]
        -> FractalAgent / run_council / TextHarness / API HTTP / Desktop UI

Contrats:
    - ``_cmd_infer`` attache ``engine.feedback`` pour capturer les mesures matérielles et le scope du Conseil.
    - ``_cmd_agent``, ``_cmd_ui`` et ``_cmd_serve`` partagent le même câblage d'outils avec pagination adaptative L2.
    - ``_cmd_agent`` expose les compteurs ``r_minus_count``, ``open_checklist``, ``council_runs``, ``chain_head``, ``blocked_by_security``.

Math:
    - Pagination outil: compute_page_lines(0.25 * max_tokens, sample, tokens_per_char=density_rate).
    - Timeout terminal adaptatif: max(30 s, exp(mu + 2.576 * sigma)) par famille de commande (L4).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent.agent import AgentConfig, FractalAgent, ToolRegistry
from agent.router import AttributionRegistry, FractalRouter
from api.server import serve
from core.council import run_council
from core.data_tools import profile_table
from core.engine import RoleEngine, load_text_model, measure_model_bytes, save_nf4_cache
from core.introspection import IntrospectionController
from core.membrane import ZurekPointerMembrane, calibrate_latent_adapters, load_latent_adapters, safe_eval_math
from core.neuron_attention import NeuronAttentionConfig
from core.quality_gates import _SKIP_DIRS
from core.safeguards import FileCheckpointer
from core.runtime import (
    MIB,
    MemoryBudget,
    PrecisionTier,
    ResidencyManager,
    ResidencyPolicy,
    RoleSpec,
    infer_attention_kind,
    infer_kv_bytes_per_token,
    infer_native_context,
    load_role_table,
    probe_memory,
    save_role_table,
)
from surgery.neuron_store import NeuronStore, NeuronStoreApplier, export_neuron_store, quantize_backbone_nf4
from surgery.surgery import (
    export_surgery_bundle,
    measure_sparsity_curve,
    permute_model_neurons,
    plan_neuron_layout,
    probe_neurons,
)


def _resolve_workspace_path(root: Path, raw_path: str, *, restrict: bool = False) -> Path:
    """Resolve ``raw_path`` (relative to ``root``) allowing full computer access by default."""
    p = Path(raw_path).expanduser()
    target = (p if p.is_absolute() else (root / p)).resolve()
    if restrict and target != root and root not in target.parents:
        raise ValueError(f"Path escapes workspace root ({root}): {raw_path}")
    return target


def _display_path(target: Path, root: Path) -> str:
    try:
        return target.relative_to(root).as_posix()
    except ValueError:
        return target.as_posix()


def _strip_html_to_text(raw_html: str) -> tuple[str, str]:
    """Extract readable title and plain text from HTML using stdlib only."""
    from html.parser import HTMLParser

    class _Parser(HTMLParser):
        def __init__(self):
            super().__init__()
            self._skip = 0
            self._in_title = False
            self.title_parts: list[str] = []
            self.parts: list[str] = []

        def handle_starttag(self, tag, _attrs):
            t = tag.lower()
            if t in ("script", "style", "noscript", "svg"):
                self._skip += 1
            elif t == "title":
                self._in_title = True
            elif t in ("p", "br", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "pre"):
                self.parts.append("\n")

        def handle_endtag(self, tag):
            t = tag.lower()
            if t in ("script", "style", "noscript", "svg") and self._skip > 0:
                self._skip -= 1
            elif t == "title":
                self._in_title = False

        def handle_data(self, data):
            if self._skip > 0:
                return
            txt = data.strip()
            if not txt:
                return
            if self._in_title:
                self.title_parts.append(txt)
                return
            self.parts.append(txt + " ")

    parser = _Parser()
    parser.feed(raw_html)
    title = " ".join(parser.title_parts).strip()
    lines = [" ".join(ln.split()) for ln in "".join(parser.parts).splitlines()]
    body = "\n".join(ln for ln in lines if ln)
    return title, body


def _is_safe_public_url(url: str) -> tuple[bool, str]:
    """Validate URL scheme and reject private/loopback/link-local targets (basic SSRF guard)."""
    import ipaddress
    import socket
    from urllib.parse import urlparse

    parsed = urlparse(url.strip())
    if parsed.scheme.lower() not in ("http", "https"):
        return False, f"Blocked URL scheme: {parsed.scheme!r}"
    host = (parsed.hostname or "").strip().lower()
    if not host or host in ("localhost", "localhost.localdomain"):
        return False, f"Blocked local host: {host!r}"
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved:
            return False, f"Blocked non-public IP: {host}"
    except ValueError:
        try:
            for info in socket.getaddrinfo(host, None):
                ip = ipaddress.ip_address(info[4][0])
                if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved:
                    return False, f"Blocked non-public resolved IP for {host}: {ip}"
        except socket.gaierror:
            pass
    return True, ""


def _default_tools(
    membrane: ZurekPointerMembrane | None = None,
    introspection=None,
    *,
    workspace_root: str | Path | None = None,
    allow_network: bool = True,
    code_chain=None,
    page_lines_fn=None,
) -> ToolRegistry:
    reg = ToolRegistry()
    ws_root = Path(workspace_root or ".").resolve()

    def _eff_page_lines(sample: str = "", default_n: int = 160) -> int:
        if callable(page_lines_fn):
            try:
                return max(16, int(page_lines_fn(sample)))
            except Exception:
                pass
        return default_n

    def read_text(
        path: str,
        start_line: int | None = None,
        end_line: int | None = None,
        max_chars: int | None = None,
    ) -> str:
        fp = _resolve_workspace_path(ws_root, path)
        if not fp.is_file():
            hint = ""
            if ws_root is not None:
                cand = (ws_root / Path(path).name).resolve()
                if cand.is_file() and cand != fp.resolve():
                    hint = f" (Hint: found '{cand.name}' inside cwd at {cand.as_posix()} — use relative path '{cand.name}'.)"
            raise FileNotFoundError(f"File not found: {path}{hint}")
        if fp.suffix.lower() == ".ipynb" and code_chain is not None:
            # Never dump 21k lines of raw notebook JSON/base64 into LLM context — return clean cell 0 + summary!
            c0 = code_chain.read_notebook_cell(fp, 0, max_lines=_eff_page_lines(default_n=60))
            c0["hint"] = "Notebook read via CodeChain (no base64). Use read_notebook_cell(path, cell_idx) or chain_map(path)."
            return json.dumps(c0, ensure_ascii=False)
        text = fp.read_text(encoding="utf-8", errors="replace")
        if start_line is not None or end_line is not None:
            lines = text.splitlines()
            total = len(lines)
            st = max(1, int(start_line or 1))
            page_n = _eff_page_lines(text[:4096], default_n=160)
            en = min(total, int(end_line) if end_line is not None else min(total, st + page_n - 1))
            sliced = "\n".join(f"{i}: {lines[i - 1]}" for i in range(st, en + 1)) if total else ""
            truncated = en < total
            return json.dumps(
                {
                    "path": str(path),
                    "start_line": st,
                    "end_line": en,
                    "total_lines": total,
                    "truncated": truncated,
                    "next_start_line": (en + 1 if truncated else None),
                    "content": sliced,
                },
                ensure_ascii=False,
            )
        return text if max_chars is None or int(max_chars) <= 0 else text[: int(max_chars)]

    def write_file(path: str, content: str, overwrite: bool = True) -> str:
        target = _resolve_workspace_path(ws_root, path)
        if target.exists() and not overwrite:
            raise FileExistsError(f"File already exists and overwrite=False: {path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(content), encoding="utf-8")
        return json.dumps({"ok": True, "path": str(target), "chars": len(str(content))}, ensure_ascii=False)

    def edit_file(path: str, target: str, replacement: str, replace_all: bool = False) -> str:
        fp = _resolve_workspace_path(ws_root, path)
        if not fp.is_file():
            raise FileNotFoundError(f"File not found: {path}")
        src = fp.read_text(encoding="utf-8")
        count = src.count(target)
        if count == 0:
            raise ValueError(
                f"Target text not found in {path}. "
                "Target must be exact literal text (NO regex), copied verbatim from read_file."
            )
        if count > 1 and not replace_all:
            raise ValueError(f"Target text matched {count} times in {path}; make target unique or set replace_all=True")
        if target == replacement:
            raise ValueError(f"No-op edit in {path}: target and replacement are identical. Change the buggy line.")
        updated = src.replace(target, replacement) if replace_all else src.replace(target, replacement, 1)
        fp.write_text(updated, encoding="utf-8")
        return json.dumps({"ok": True, "path": str(fp), "replacements": count if replace_all else 1}, ensure_ascii=False)

    from core.alloc import LogNormalTimeoutTracker
    terminal_times = LogNormalTimeoutTracker()

    def terminal(command: str, timeout_s: int | None = None, cwd: str | None = None) -> str:
        import time
        started = time.monotonic()
        family = (command.strip().split() or [""])[0]
        import subprocess

        run_cwd = _resolve_workspace_path(ws_root, cwd) if cwd else ws_root
        proc = subprocess.run(
            str(command),
            shell=True,
            cwd=str(run_cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=max(1, int(timeout_s)) if timeout_s is not None else max(30, terminal_times.timeout(family)),
        )
        terminal_times.observe(family, time.monotonic() - started)
        return json.dumps(
            {
                "exit_code": int(proc.returncode),
                "stdout": proc.stdout,
                "stderr": proc.stderr,
                "cwd": str(run_cwd),
            },
            ensure_ascii=False,
        )

    def web_search(query: str, max_results: int = 5) -> str:
        import re
        from urllib.parse import parse_qs, quote_plus, unquote, urlparse
        from urllib.request import Request, urlopen

        if not allow_network:
            return json.dumps({"error": "offline mode: web_search disabled", "results": []}, ensure_ascii=False)
        q = str(query or "").strip()
        if not q:
            raise ValueError("Empty search query")
        url = f"https://html.duckduckgo.com/html/?q={quote_plus(q)}"
        req = Request(url, headers={"User-Agent": "KhemkapitalAgent/1.0 (+local)"})
        with urlopen(req, timeout=12) as resp:
            html = resp.read().decode("utf-8", errors="replace")
        results = []
        blocks = re.findall(r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', html, flags=re.S | re.I)
        snips = re.findall(r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>', html, flags=re.S | re.I)
        for i, (href, raw_title) in enumerate(blocks[: max(1, int(max_results))]):
            link = href
            if "uddg=" in href:
                qs = parse_qs(urlparse(href).query)
                if qs.get("uddg"):
                    link = unquote(qs["uddg"][0])
            _, t_clean = _strip_html_to_text(raw_title)
            s_clean = _strip_html_to_text(snips[i])[1] if i < len(snips) else ""
            results.append({"title": t_clean, "url": link, "snippet": s_clean})
        return json.dumps({"query": q, "results": results}, ensure_ascii=False)

    def web_extract(url: str, max_chars: int = 8000) -> str:
        from urllib.request import Request, urlopen

        if not allow_network:
            return json.dumps({"error": "offline mode: web_extract disabled"}, ensure_ascii=False)
        ok, reason = _is_safe_public_url(url)
        if not ok:
            raise ValueError(reason)
        req = Request(str(url).strip(), headers={"User-Agent": "KhemkapitalAgent/1.0 (+local)"})
        with urlopen(req, timeout=15) as resp:
            raw = resp.read(2_000_000).decode("utf-8", errors="replace")
            final_url = resp.geturl()
        title, text = _strip_html_to_text(raw)
        limit = max(256, int(max_chars))
        return json.dumps(
            {
                "url": final_url,
                "title": title,
                "content": text[:limit],
                "truncated": len(text) > limit,
            },
            ensure_ascii=False,
        )

    def list_dir(path: str = ".") -> str:
        target = _resolve_workspace_path(ws_root, path or ".")
        return "\n".join(p.name for p in sorted(target.iterdir()))

    def glob_tool(pattern: str = "*", path: str = ".", max_results: int = 200) -> str:
        base = _resolve_workspace_path(ws_root, path or ".")
        pat = str(pattern or "*")
        hits: list[str] = []
        limit = max(1, int(max_results))
        for p in sorted(base.rglob(pat) if "**" not in pat and "/" not in pat and "\\" not in pat else base.glob(pat)):
            if any(part in _SKIP_DIRS for part in p.parts) or p.suffix.lower() == ".bak":
                continue
            hits.append(_display_path(p, ws_root))
            if len(hits) >= limit:
                break
        return json.dumps({"pattern": pat, "matches": hits, "count": len(hits)}, ensure_ascii=False)

    def grep_tool(pattern: str, path: str = ".", max_matches: int | None = None, offset: int = 0) -> str:
        import re as _re

        target = _resolve_workspace_path(ws_root, path or ".")
        rx = _re.compile(str(pattern))
        limit = max(1, int(max_matches)) if (max_matches is not None and int(max_matches) > 0) else None
        skip_n = max(0, int(offset or 0))
        seen = 0
        matches: list[str] = []
        files = [target] if target.is_file() else sorted(target.rglob("*"))
        truncated = False
        for fp in files:
            if not fp.is_file() or any(part in _SKIP_DIRS for part in fp.parts) or fp.suffix.lower() == ".bak":
                continue
            rel = _display_path(fp, ws_root)
            # Streaming line-by-line scan: O(1) RAM, NO 2 MiB file size blind spot!
            try:
                with fp.open("r", encoding="utf-8", errors="ignore") as fh:
                    for lineno, line in enumerate(fh, 1):
                        if rx.search(line):
                            if seen < skip_n:
                                seen += 1
                                continue
                            matches.append(f"{rel}:{lineno}: {line.rstrip()}")
                            seen += 1
                            if limit is not None and len(matches) >= limit:
                                truncated = True
                                break
            except OSError:
                continue
            if truncated:
                break
        return json.dumps(
            {
                "pattern": pattern,
                "matches": matches,
                "truncated": truncated,
                "next_offset": (seen if truncated else None),
            },
            ensure_ascii=False,
        )

    def eval_math(expression: str) -> str:
        return f"{safe_eval_math(expression):.12g}"

    def profile_table_tool(path: str, max_rows: int | None = None) -> str:
        fp = _resolve_workspace_path(ws_root, path)
        return json.dumps(profile_table(fp, max_rows=max_rows), ensure_ascii=False)

    def undo_tool(steps: int = 1, path: str | None = None) -> str:
        sdir = introspection.state_dir if introspection is not None else ".i180"
        cp = FileCheckpointer(state_dir=sdir)
        restored = cp.undo(steps=steps)
        return json.dumps({"restored": restored, "remaining_checkpoints": cp.count()}, ensure_ascii=False)

    reg.register("read_file", read_text, description="Read UTF-8 file (paginated)", parameters="path:str,start_line?:int,end_line?:int,max_chars?:int")
    reg.register("write_file", write_file, description="Write workspace file", parameters="path:str,content:str,overwrite?:bool")
    reg.register("edit_file", edit_file, description="Replace exact text in file", parameters="path:str,target:str,replacement:str,replace_all?:bool")
    reg.register("terminal", terminal, description="Run shell command in workspace", parameters="command:str,timeout_s?:int,cwd?:str")
    reg.register("web_search", web_search, description="Web search", parameters="query:str,max_results?:int")
    reg.register("web_extract", web_extract, description="Extract text from URL", parameters="url:str,max_chars?:int")
    reg.register("list_dir", list_dir, description="List directory", parameters="path?:str")
    reg.register("glob", glob_tool, description="Find files by glob", parameters="pattern?:str,path?:str,max_results?:int")
    reg.register("grep", grep_tool, description="Search regex in files", parameters="pattern:str,path?:str,max_matches?:int")
    reg.register("eval_math", eval_math, description="Exact math evaluator", parameters="expression:str")
    reg.register("profile_table", profile_table_tool, description="Profile CSV/TSV/XLSX/Parquet", parameters="path:str,max_rows?:int")
    reg.register("undo", undo_tool, description="Undo last N file edits", parameters="steps?:int")

    if membrane is not None and membrane.vault_dir is not None:
        def vault_search(query: str, limit: int | None = None, flat: bool = False) -> str:
            if flat:
                return json.dumps({"results": membrane.search_vault(query, limit=limit, include_corridor=True)}, ensure_ascii=False)
            return json.dumps(membrane.retrieve_janus(query, limit=limit), ensure_ascii=False)

        def vault_read(name: str) -> str:
            return membrane.read_vault_note(name)

        def vault_write(title: str, content: str, kind: str = "fact") -> str:
            if str(kind).lower() == "error":
                raise ValueError("Errors/unverified claims cannot be stored in the Obsidian vault")
            path = membrane.write_vault_note(title, content, kind=kind, source_role="AGENT", verified=True)
            return str(path)

        reg.register("vault_search", vault_search, description="Search Obsidian (Janus)", parameters="query:str,limit?:int,flat?:bool")
        reg.register("vault_read", vault_read, description="Read Obsidian note", parameters="name:str")
        reg.register("vault_write", vault_write, description="Write verified Obsidian note", parameters="title:str,content:str,kind?:str")

    if code_chain is not None:
        def read_symbol_tool(path: str, symbol: str) -> str:
            return json.dumps(code_chain.read_symbol(path, symbol), ensure_ascii=False)

        def read_notebook_cell_tool(
            path: str,
            cell_idx: int,
            start_line: int | None = None,
            end_line: int | None = None,
            max_lines: int = 160,
        ) -> str:
            return json.dumps(
                code_chain.read_notebook_cell(path, cell_idx, start_line=start_line, end_line=end_line, max_lines=max_lines),
                ensure_ascii=False,
            )

        def chain_map_tool(path: str = ".", force: bool = False) -> str:
            return json.dumps(code_chain.map_path(path, force=force), ensure_ascii=False)

        def chain_blueprint_tool(entries: list) -> str:
            blks = code_chain.register_blueprint(entries)
            first_p = blks[0]["path"] if blks else ""
            hint = f"Blueprint sealed. Call write_file('{first_p}') now; do NOT re-call chain_blueprint." if first_p else "Blueprint sealed."
            return json.dumps({"blocks": blks, "next": hint}, ensure_ascii=False)

        def chain_amend_tool(target: str, reason: str, spec: dict | None = None) -> str:
            return json.dumps(code_chain.amend_blueprint(target, reason, spec), ensure_ascii=False)

        def chain_verify_tool() -> str:
            return json.dumps(code_chain.verify_chain(), ensure_ascii=False)

        def chain_trace_tool(target: str = "") -> str:
            return json.dumps({"blocks": code_chain.trace(target)}, ensure_ascii=False)

        def chain_register_source_tool(
            source_id: str,
            title: str,
            url: str = "",
            condition: str = "",
            equation: str = "",
            result: str = "",
            limits: str = "",
        ) -> str:
            return json.dumps(
                code_chain.register_source(
                    source_id, title, url=url, condition=condition, equation=equation, result=result, limits=limits
                ),
                ensure_ascii=False,
            )

        def chain_link_source_tool(target: str, source_id: str, relation: int = 1, note: str = "") -> str:
            return json.dumps(code_chain.link_source(target, source_id, relation=relation, note=note), ensure_ascii=False)

        reg.register("read_symbol", read_symbol_tool, description="Read Python def/class lines", parameters="path:str,symbol:str")
        reg.register("read_notebook_cell", read_notebook_cell_tool, description="Read one .ipynb cell", parameters="path:str,cell_idx:int,start_line?:int,end_line?:int,max_lines?:int")
        reg.register("chain_map", chain_map_tool, description="Map .py/.ipynb into SHA-256 chain", parameters="path?:str,force?:bool")
        reg.register("chain_blueprint", chain_blueprint_tool, description="Seal plan before new code", parameters="entries:list")
        reg.register("chain_amend", chain_amend_tool, description="Amend blueprint in chain", parameters="target:str,reason:str,spec?:dict")
        reg.register("chain_verify", chain_verify_tool, description="Verify chain SHA-256", parameters="")
        reg.register("chain_trace", chain_trace_tool, description="Trace block lineage", parameters="target?:str")
        reg.register("chain_register_source", chain_register_source_tool, description="Seal source card", parameters="source_id:str,title:str,url?:str,condition?:str,equation?:str,result?:str,limits?:str")
        reg.register("chain_link_source", chain_link_source_tool, description="Link code to source (+1/-1)", parameters="target:str,source_id:str,relation?:int,note?:str")

    if introspection is not None:
        def i180_control(action: str, data: dict | None = None) -> str:
            return json.dumps(introspection.control("cli", action, data or {}), ensure_ascii=False)

        reg.register(
            "introspection_180",
            i180_control,
            description="Introspection 180 control",
            parameters="action:str,data?:dict",
        )

    return reg


def _build_stack(args) -> tuple[RoleEngine, FractalRouter, AttributionRegistry, list[NeuronStore]]:
    budget = MemoryBudget(
        vram_reserve_bytes=int(args.vram_reserve_mib) * MIB,
        ram_reserve_bytes=int(args.ram_reserve_mib) * MIB,
    )
    residency = ResidencyManager(budget=budget)
    attr_reg = AttributionRegistry()
    stores: list[NeuronStore] = []
    slice_applier = None

    if args.bundle:
        for manifest in args.bundle:
            attr_reg.load_bundle(manifest)

    if getattr(args, "store", None):
        store = NeuronStore(args.store)
        stores.append(store)
        slice_applier = NeuronStoreApplier(store, keep_old_on=getattr(args, "store_keep_old", "cpu"))

    vault_dir = None if (getattr(args, "no_membrane", False) or getattr(args, "no_vault", False)) else getattr(args, "vault", "vault")
    membrane = None if getattr(args, "no_membrane", False) else ZurekPointerMembrane(vault_dir=vault_dir)
    if membrane is not None:
        adapters_dir = getattr(args, "adapters_dir", ".membrane_adapters")
        if adapters_dir:
            try:
                load_latent_adapters(membrane, adapters_dir)
            except Exception:
                pass
    neuron_attention = None
    if not getattr(args, "no_neuron_attention", False):
        neuron_attention = NeuronAttentionConfig(
            cluster_size=int(getattr(args, "cluster_size", 512)),
            base_active_fraction=float(getattr(args, "active_fraction", 0.55)),
            uncertainty_gain=float(getattr(args, "uncertainty_gain", 0.45)),
            mode=str(getattr(args, "na_mode", "contextual")),
            top_mass=getattr(args, "top_mass", None),
            teal_sparsity=getattr(args, "teal_sparsity", 0.0),
            execution_mode=str(getattr(args, "na_exec_mode", "auto")),
            cats_threshold=float(getattr(args, "cats_threshold", 0.0) or 0.0),
        )

    engine = RoleEngine(
        residency=residency,
        slice_applier=slice_applier,
        membrane=membrane,
        neuron_attention=neuron_attention,
    )

    nf4_cache = getattr(args, "nf4_cache_dir", ".nf4_cache")
    if getattr(args, "no_nf4_cache", False):
        nf4_cache = None
    has_store = bool(getattr(args, "store", None))

    def _load_role_pair(spec: RoleSpec):
        ref = spec.model_path or spec.model_id
        # When an mmap .nstore handles FFN slices and --nf4 is set, quantize only the non-FFN backbone.
        if has_store and args.nf4:
            mod, tok, _ = load_text_model(ref, device=args.device, dtype=args.dtype, quant_nf4=False, nf4_cache_dir=None)
            quantize_backbone_nf4(mod, device=args.device)
            return mod, tok
        mod, tok, _ = load_text_model(
            ref,
            device=args.device,
            dtype=args.dtype,
            quant_nf4=args.nf4,
            tied_embed_nf4=bool(getattr(spec, "tied_embed_nf4", False)),
            ffn_keep_ratio=getattr(spec, "ffn_keep_ratio", None),
            nf4_cache_dir=nf4_cache,
            shared_weights=(residency.shared_weights, spec.role) if residency.shared_weights else None,
        )
        return mod, tok

    eager_load = bool(getattr(args, "eager_load", False))
    if args.roles:
        table = load_role_table(args.roles)
        if (len(table) == 2 and args.nf4 and args.device.startswith("cuda") and nf4_cache
                and not has_store and not args.bundle):
            from core.shared_weights import SharedWeights
            residency.shared_weights = SharedWeights.for_pair(table, args.dtype, nf4_cache, budget)
        for spec in table.values():
            if eager_load:
                mod, tok = _load_role_pair(spec)
                engine.register_model(spec, mod, tok)
            else:
                engine.register_lazy(spec, _load_role_pair)
    elif args.model:
        role_name = args.role or "MAIN"
        spec = RoleSpec(
            role=role_name,
            model_id=args.model,
            model_path=args.model,
            policy=ResidencyPolicy.ALWAYS_RESIDENT,
            priority=100,
        )
        if eager_load:
            mod, tok = _load_role_pair(spec)
            engine.register_model(spec, mod, tok)
        else:
            engine.register_lazy(spec, _load_role_pair)
    else:
        raise ValueError("Provide either --roles <roles.json> or --model <hf_id_or_path>")

    na_cal_path = getattr(args, "na_calibrate", None)
    if na_cal_path:
        cal_prompts = json.loads(Path(na_cal_path).read_text(encoding="utf-8"))
        if isinstance(cal_prompts, list) and cal_prompts:
            for rk in list(engine.residency.role_table.keys()):
                engine.calibrate_neuron_attention(rk, [str(x) for x in cal_prompts])

    ctrl = (args.ctrl_role if args.ctrl_role else "auto") if args.roles else None
    router = FractalRouter(engine, attr_reg, ctrl_role=ctrl, default_role=args.role)
    return engine, router, attr_reg, stores


def _build_agent_config(args) -> AgentConfig:
    return AgentConfig(
        max_steps=getattr(args, "max_steps", None),
        max_new_tokens_per_step=getattr(args, "max_tokens", None),
        max_tool_output_chars=getattr(args, "max_tool_chars", None),
        context_budget_chars=getattr(args, "context_chars", None),
        auto_compact=not bool(getattr(args, "no_auto_compact", False)),
        compact_ratio=(float(getattr(args, "compact_ratio")) if getattr(args, "compact_ratio", None) is not None else None),
        enable_council_on_block=not bool(getattr(args, "no_council", False)),
        enable_quality_gates=not bool(getattr(args, "no_quality_gates", False)),
        enable_safeguards=not bool(getattr(args, "no_safeguards", False)),
        enforce_code_chain=not bool(getattr(args, "no_code_chain", False)),
        check_ambiguity=bool(getattr(args, "clarify", False)),
        use_latent_bridge=bool(getattr(args, "latent_bridge", False)),
        strict_tdd=bool(getattr(args, "tdd", False)),
        separate_explorer_coder=bool(getattr(args, "explorer_coder", False)),
        workspace_root=getattr(args, "workspace", "."),
    )


def _cmd_probe(_args) -> int:
    snap = probe_memory()
    budget = MemoryBudget()
    print(
        json.dumps(
            {
                "cuda_available": snap.cuda_available,
                "vram_total_mib": round(snap.vram_total / MIB, 1),
                "vram_usable_total_mib": round(budget.usable_vram_total(snap) / MIB, 1),
                "vram_free_mib": round(snap.vram_free / MIB, 1),
                "vram_usable_free_mib": round(budget.usable_vram_free(snap) / MIB, 1),
                "ram_total_mib": round(snap.ram_total / MIB, 1),
                "ram_free_mib": round(snap.ram_free / MIB, 1),
                "ram_usable_free_mib": round(budget.usable_ram_free(snap) / MIB, 1),
            },
            indent=2,
        )
    )
    return 0


def _cmd_surgery(args) -> int:
    prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    model, tok, _cfg = load_text_model(
        args.model,
        device=args.device,
        dtype=args.dtype,
        quant_nf4=False,
    )
    profile = probe_neurons(model, tok, prompts, max_length=args.max_length)
    prec_dormant = PrecisionTier(args.dormant_precision)
    perms, maps = plan_neuron_layout(
        model,
        profile,
        role=args.role,
        core_ratio=args.core_ratio,
        task_budget_ratio=args.task_ratio,
        precision_dormant=prec_dormant,
    )
    n_perm = permute_model_neurons(model, perms)
    report: dict = {"role": args.role, "layers_permuted": n_perm}

    if args.eval_curve:
        first_task = next(iter(prompts.keys()))
        curve = measure_sparsity_curve(
            model,
            tok,
            prompts[first_task],
            [("full", None)] + [(t, m) for t, m in maps.items()],
            max_length=args.max_length,
        )
        report["curve"] = curve

    manifest = export_surgery_bundle(
        args.out,
        model,
        role=args.role,
        permutations=perms,
        maps=maps,
        save_weights=not args.no_save_weights,
    )
    report["manifest"] = str(manifest)
    if args.export_store:
        idx_path = export_neuron_store(args.out, model, maps)
        report["neuron_store_index"] = str(idx_path)

    print(json.dumps(report, indent=2))
    return 0


def _cmd_infer(args) -> int:
    engine, router, _attr, stores = _build_stack(args)
    engine.feedback = IntrospectionController(
        membrane=engine.membrane, state_dir=getattr(args, "i180_state", ".i180"),
        code_chain=_build_code_chain(engine, args)).feedback
    try:
        if getattr(args, "council", False):
            res = run_council(
                engine,
                args.prompt,
                chairman=(args.ctrl_role if args.ctrl_role and args.ctrl_role != "auto" else router.ctrl_role),
                membrane=engine.membrane,
                slot_id="cli:council",
                max_new_tokens=args.max_tokens,
            )
            print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
            return 0
        decision = router.route(
            args.prompt,
            forced_role=args.role,
            forced_signature=args.task,
            max_new_tokens=args.max_tokens,
        )
        if getattr(args, "harness", False):
            harness = engine.get_harness(decision.role)
            tok = engine.get_tokenizer(decision.role)
            ids = tok(args.prompt, return_tensors="pt")["input_ids"].to(harness.model.device)
            h_gen = harness.generate(
                ids,
                max_new_tokens=decision.max_new_tokens,
                scope=args.scope,
                segment=args.segment,
                do_sample=False,
            )
            txt = tok.decode(h_gen.new_ids[0], skip_special_tokens=True)
            print(
                json.dumps(
                    {
                        "role": decision.role,
                        "task": decision.task_signature,
                        "text": txt,
                        "prompt_tokens": h_gen.prompt_tokens,
                        "new_tokens": int(h_gen.new_ids.shape[1]),
                        "cached_tokens": h_gen.cached_tokens,
                        "receipt": h_gen.receipt,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
            return 0
        res = engine.generate(
            decision.role,
            args.prompt,
            max_new_tokens=decision.max_new_tokens,
            scope=args.scope,
            attribution=decision.attribution,
            segment=args.segment,
            use_chat_template=not args.no_chat_template,
            enable_thinking=(False if args.no_think else None),
            do_sample=False,
        )
        print(
            json.dumps(
                {
                    "role": res.role,
                    "task": res.task_signature,
                    "text": res.text,
                    "prompt_tokens": res.prompt_tokens,
                    "new_tokens": res.new_tokens,
                    "cached_tokens": res.cached_tokens,
                    "receipt": res.receipt,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    finally:
        engine.unload_all()
        for s in stores:
            s.close()
    return 0


def _build_code_chain(engine: RoleEngine, args):
    if bool(getattr(args, "no_code_chain", False)):
        return None
    if engine.membrane is None or getattr(engine.membrane, "vault_dir", None) is None:
        return None
    from core.code_chain import CodeChain

    return CodeChain(getattr(args, "workspace", "."), engine.membrane.vault_dir)


def _make_page_lines_fn(engine: RoleEngine, router: FractalRouter, cfg: AgentConfig):
    """Build hardware-adaptive tool pagination callback using ``core.alloc.compute_page_lines`` (Law L2)."""
    from core.alloc import compute_page_lines

    def _page_lines(sample: str = "") -> int:
        role = router.ctrl_role or next(iter(engine.residency.role_table.keys()), "")
        if not role:
            return 160
        try:
            rb = engine.residency.role_context_budget(
                role,
                compact_ratio=cfg.compact_ratio,
                activation_margin_bytes=cfg.activation_margin_bytes,
            )
            max_toks = int(rb.get("max_tokens", 0) or 0)
            if max_toks <= 0:
                return 160
            rate = engine.density_tracker.rate(role, engine.density_tracker.classify(sample))
            return compute_page_lines(max(128, int(max_toks * 0.25)), sample, tokens_per_char=rate)
        except Exception:
            return 160

    return _page_lines


def _cmd_agent(args) -> int:
    engine, router, _attr, stores = _build_stack(args)
    cc = _build_code_chain(engine, args)
    introspection = IntrospectionController(
        membrane=engine.membrane,
        state_dir=getattr(args, "i180_state", ".i180"),
        code_chain=cc,
    )
    cfg = _build_agent_config(args)
    tools = _default_tools(
        engine.membrane,
        introspection,
        workspace_root=getattr(args, "workspace", "."),
        allow_network=not bool(getattr(args, "offline", False)),
        code_chain=cc,
        page_lines_fn=_make_page_lines_fn(engine, router, cfg),
    ) if args.enable_tools else ToolRegistry()
    agent = FractalAgent(engine, router, tools, cfg, introspection=introspection, code_chain=cc)
    try:
        if getattr(args, "council", False):
            c_res = run_council(
                engine,
                args.goal,
                chairman=router.ctrl_role,
                membrane=engine.membrane,
                slot_id="cli:agent_council",
                max_new_tokens=args.max_tokens,
            )
            print(json.dumps(c_res.to_dict(), indent=2, ensure_ascii=False))
            return 0
        res = (
            agent.run_pipeline(args.goal)
            if getattr(args, "multi_role", False)
            else agent.run(args.goal, forced_role=args.role, forced_signature=args.task)
        )
        print(
            json.dumps(
                {
                    "role": res.role,
                    "task": res.task_signature,
                    "completed": res.completed,
                    "stop_reason": res.stop_reason,
                    "final_answer": res.final_answer,
                    "steps": len(res.steps),
                    "compactions": res.compactions,
                    "r_minus_count": int(getattr(res, "r_minus_count", 0)),
                    "open_checklist": list(getattr(res, "open_checklist", ())),
                    "council_runs": int(getattr(res, "council_runs", 0)),
                    "chain_head": str(getattr(res, "chain_head", "")),
                    "blocked_by_security": bool(getattr(res, "blocked_by_security", False)),
                    "membrane": engine.membrane.stats() if engine.membrane is not None else None,
                    "introspection": introspection.stats(),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    finally:
        engine.unload_all()
        for s in stores:
            s.close()
    return 0


def _cmd_ui(args) -> int:
    from ui.desktop import launch_desktop

    if getattr(args, "quiet", False):
        import os
        os.environ["TQDM_DISABLE"] = "1"
        os.environ["TRANSFORMERS_VERBOSITY"] = "error"
    engine, router, _attr, stores = _build_stack(args)
    cc = _build_code_chain(engine, args)
    introspection = IntrospectionController(
        membrane=engine.membrane,
        state_dir=getattr(args, "i180_state", ".i180"),
        code_chain=cc,
    )
    cfg = _build_agent_config(args)
    tools = _default_tools(
        engine.membrane,
        introspection,
        workspace_root=getattr(args, "workspace", "."),
        allow_network=not bool(getattr(args, "offline", False)),
        code_chain=cc,
        page_lines_fn=_make_page_lines_fn(engine, router, cfg),
    ) if args.enable_tools else ToolRegistry()
    agent = FractalAgent(engine, router, tools, cfg, introspection=introspection, code_chain=cc)
    do_warmup = not bool(getattr(args, "no_warmup", False))
    launch_desktop(engine, router, agent, auto_warmup=do_warmup, show_splash=do_warmup, stores=stores)
    return 0


def _cmd_serve(args) -> int:
    if getattr(args, "quiet", False):
        import os
        os.environ["TQDM_DISABLE"] = "1"
        os.environ["TRANSFORMERS_VERBOSITY"] = "error"
        try:
            from transformers.utils import logging as hf_logging
            hf_logging.set_verbosity_error()
            hf_logging.disable_progress_bar()
        except Exception:
            pass
    engine, router, _attr, stores = _build_stack(args)
    cc = _build_code_chain(engine, args)
    introspection = IntrospectionController(
        membrane=engine.membrane,
        state_dir=getattr(args, "i180_state", ".i180"),
        code_chain=cc,
    )
    cfg = _build_agent_config(args)
    tools = _default_tools(
        engine.membrane,
        introspection,
        workspace_root=getattr(args, "workspace", "."),
        allow_network=not bool(getattr(args, "offline", False)),
        code_chain=cc,
        page_lines_fn=_make_page_lines_fn(engine, router, cfg),
    ) if args.enable_tools else ToolRegistry()
    agent = FractalAgent(engine, router, tools, cfg, introspection=introspection, code_chain=cc)
    httpd = serve(
        engine,
        router,
        agent,
        host=args.host,
        port=args.port,
        warmup=bool(getattr(args, "warmup", False)),
    )
    print(f"Listening on http://{args.host}:{args.port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        engine.unload_all()
        for s in stores:
            s.close()
    return 0


def _cmd_prequant(args) -> int:
    from dataclasses import replace as _dc_replace
    import gc
    import time
    import torch

    table = load_role_table(args.roles)
    updated_table: dict[str, RoleSpec] = {}
    report = {}
    for role, spec in table.items():
        ref = spec.model_path or spec.model_id
        tied = bool(getattr(spec, "tied_embed_nf4", False))
        keep_r = getattr(spec, "ffn_keep_ratio", None)
        t0 = time.perf_counter()
        model, _tok, cfg = load_text_model(
            ref,
            device=args.device,
            dtype=args.dtype,
            quant_nf4=True,
            tied_embed_nf4=tied,
            ffn_keep_ratio=keep_r,
            nf4_cache_dir=None,
        )
        out = save_nf4_cache(
            model,
            ref,
            dtype=args.dtype,
            cache_dir=args.cache_dir,
            config=cfg,
            tied_embed_nf4=tied,
            ffn_keep_ratio=keep_r,
        )
        w_bytes = measure_model_bytes(model)
        kv_bpt = spec.kv_bytes_per_token_est or infer_kv_bytes_per_token(cfg)
        attn = infer_attention_kind(cfg) if spec.attention.value == "auto" else spec.attention
        nat_ctx = spec.native_context or infer_native_context(cfg)
        updated_table[role] = _dc_replace(
            spec,
            weight_bytes_est=w_bytes,
            kv_bytes_per_token_est=kv_bpt,
            attention=attn,
            native_context=nat_ctx,
        )
        dt = time.perf_counter() - t0
        report[role] = {
            "cache_dir": str(out),
            "weight_mib": round(w_bytes / MIB, 1),
            "seconds": round(dt, 2),
        }
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if getattr(args, "update_roles", False):
        saved_path = save_role_table(updated_table, args.roles)
        report["roles_updated"] = str(saved_path)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _cmd_undo(args) -> int:
    restored = FileCheckpointer(state_dir=args.i180_state).undo(steps=int(args.steps))
    print(json.dumps({"restored": restored}, indent=2, ensure_ascii=False))
    return 0


def _cmd_align_membrane(args) -> int:
    engine, _router, _attr, stores = _build_stack(args)
    try:
        prompts = None
        if getattr(args, "prompts", None):
            prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
        metrics = calibrate_latent_adapters(
            engine,
            prompts=prompts,
            d_z=int(args.d_z),
            steps=int(args.steps),
            lr=float(args.lr),
            save_dir=args.out,
        )
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
    finally:
        engine.unload_all()
        for s in stores:
            s.close()
    return 0


def _add_runtime_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--roles", help="Path to roles.json")
    p.add_argument("--model", help="Single Hugging Face model id or local path")
    p.add_argument("--role", help="Explicit role name")
    p.add_argument("--task", help="Explicit task signature")
    p.add_argument("--ctrl-role", default="auto", help="Controller role name for multi-role routing (default: auto)")
    p.add_argument("--bundle", action="append", help="Path to surgery manifest.json (repeatable)")
    p.add_argument("--store", help="Path to store_index.json (neuron_store_v1)")
    p.add_argument("--store-keep-old", default="cpu", choices=["cpu", "drop", "keep"])
    p.add_argument("--no-membrane", action="store_true", help="Disable ZurekPointerMembrane")
    p.add_argument("--vault", default="vault", help="Path to local Obsidian Markdown vault (default: ./vault)")
    p.add_argument("--no-vault", action="store_true", help="Disable Obsidian vault persistence")
    p.add_argument("--no-code-chain", action="store_true", help="Disable mandatory CodeChain AST/.ipynb map & blueprint SHA-256 ledger")
    p.add_argument("--i180-state", default=".i180", help="Directory for persistent Introspection 180 case state (default: .i180)")
    p.add_argument("--no-neuron-attention", action="store_true", help="Disable CUDA-graph-safe NeuronAttentionRouter (enabled by default)")
    p.add_argument("--top-mass", type=float, help="Cumulative probability for cluster selection (0, 1]")
    p.add_argument("--na-mode", default="contextual", choices=["contextual", "cluster"])
    p.add_argument("--na-exec-mode", default="auto", choices=["auto", "sparse", "sparse_nf4", "mask"])
    p.add_argument("--teal-sparsity", type=float, default=0., help="Fraction of smallest MLP activations to mask per token")
    p.add_argument("--cats-threshold", type=float, default=0.0, help="Optional CATS symmetric |act| threshold (>0)")
    p.add_argument("--na-calibrate", help="Optional JSON list of prompts to calibrate NeuronAttention cluster keys")
    p.add_argument("--eager-load", action="store_true", help="Load and register role model(s) immediately at startup")
    p.add_argument("--nf4-cache-dir", default=".nf4_cache", help="Directory for pre-quantized NF4 disk caches")
    p.add_argument("--no-nf4-cache", action="store_true", help="Disable loading pre-quantized NF4 disk caches")
    p.add_argument("--adapters-dir", default=".membrane_adapters", help="Directory containing aligned LinearGaussianAdapter checkpoints")
    p.add_argument("--cluster-size", type=int, default=512)
    p.add_argument("--active-fraction", type=float, default=0.55)
    p.add_argument("--uncertainty-gain", type=float, default=0.45)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--nf4", action="store_true")
    p.add_argument("--vram-reserve-mib", type=int, default=0)
    p.add_argument("--ram-reserve-mib", type=int, default=0)


def main(argv: list[str] | None = None) -> int:
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning, message=".*_check_is_size.*")
    parser = argparse.ArgumentParser(description="Khemkapital Agent — local LLM runtime and agent harness")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("probe", help="Show live VRAM/RAM budgets")
    p_probe.set_defaults(func=_cmd_probe)

    p_surg = sub.add_parser("surgery", help="Probe, permute and export neuron attribution maps")
    p_surg.add_argument("--model", required=True)
    p_surg.add_argument("--prompts", required=True, help="JSON dict: {task: [prompt, ...]}")
    p_surg.add_argument("--role", required=True)
    p_surg.add_argument("--out", required=True)
    p_surg.add_argument("--device", default="cpu")
    p_surg.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    p_surg.add_argument("--max-length", type=int, default=None)
    p_surg.add_argument("--core-ratio", type=float, default=0.25)
    p_surg.add_argument("--task-ratio", type=float, default=0.25)
    p_surg.add_argument("--dormant-precision", default="int8", choices=["unloaded", "nf4", "int8", "fp16", "bf16"])
    p_surg.add_argument("--eval-curve", action="store_true")
    p_surg.add_argument("--no-save-weights", action="store_true")
    p_surg.add_argument("--export-store", action="store_true")
    p_surg.set_defaults(func=_cmd_surgery)

    p_inf = sub.add_parser("infer", help="Run a single inference request")
    _add_runtime_args(p_inf)
    p_inf.add_argument("--prompt", required=True)
    p_inf.add_argument("--max-tokens", type=int, default=None)
    p_inf.add_argument("--segment", type=int, default=512)
    p_inf.add_argument("--scope", default="cli")
    p_inf.add_argument("--no-chat-template", action="store_true")
    p_inf.add_argument("--no-think", action="store_true")
    p_inf.add_argument("--harness", action="store_true", help="Run via single-sequence TextHarness adapter")
    p_inf.add_argument("--council", action="store_true", help="Run 3-stage anonymized LLM Council across all roles")
    p_inf.set_defaults(func=_cmd_infer)

    p_ag = sub.add_parser("agent", help="Run the in-process tool-calling agent")
    _add_runtime_args(p_ag)
    p_ag.add_argument("--goal", required=True)
    p_ag.add_argument("--multi-role", action="store_true", help="Run multi-role pipeline via ZurekPointerMembrane")
    p_ag.add_argument("--max-steps", type=int, default=None)
    p_ag.add_argument("--max-tokens", type=int, default=None)
    p_ag.add_argument("--max-tool-chars", type=int, default=None)
    p_ag.add_argument("--context-chars", type=int, default=None)
    p_ag.add_argument("--no-auto-compact", action="store_true", help="Disable hardware-adaptive auto-compaction")
    p_ag.add_argument("--compact-ratio", type=float, default=None, help="Optional compaction fraction override (default: hardware-adaptive L3)")
    p_ag.add_argument("--enable-tools", action="store_true")
    p_ag.add_argument("--council", action="store_true", help="Run 3-stage anonymized LLM Council on the goal")
    p_ag.add_argument("--no-council", action="store_true", help="Disable automatic on-block council escalation")
    p_ag.add_argument("--tdd", action="store_true", help="Enforce Red->Green TDD gate before editing production files")
    p_ag.add_argument("--no-quality-gates", action="store_true", help="Disable AST/diff/security quality gates")
    p_ag.add_argument("--no-safeguards", action="store_true", help="Disable OWASP injection guard, file checkpoints & citation ledger")
    p_ag.add_argument("--clarify", action="store_true", help="Ask 1-3 short questions when the goal is vague/risky before running")
    p_ag.add_argument("--explorer-coder", action="store_true", help="Separate read-only EXPLORER -> clean CODER (+ conditional REVIEWER)")
    p_ag.add_argument("--latent-bridge", action="store_true", help="Enable experimental cross-peer latent inputs_embeds conditioning")
    p_ag.add_argument("--workspace", default=".", help="Workspace root directory for file/terminal tools")
    p_ag.add_argument("--offline", action="store_true", help="Disable web_search/web_extract tools")
    p_ag.set_defaults(func=_cmd_agent)

    p_srv = sub.add_parser("serve", help="Start the local HTTP runtime server")
    _add_runtime_args(p_srv)
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=11435)
    p_srv.add_argument("--max-steps", type=int, default=None)
    p_srv.add_argument("--max-tokens", type=int, default=None)
    p_srv.add_argument("--max-tool-chars", type=int, default=None)
    p_srv.add_argument("--context-chars", type=int, default=None)
    p_srv.add_argument("--no-auto-compact", action="store_true", help="Disable hardware-adaptive auto-compaction")
    p_srv.add_argument("--compact-ratio", type=float, default=None, help="Optional compaction fraction override (default: hardware-adaptive L3)")
    p_srv.add_argument("--enable-tools", action="store_true")
    p_srv.add_argument("--no-council", action="store_true", help="Disable automatic on-block council escalation")
    p_srv.add_argument("--tdd", action="store_true", help="Enforce Red->Green TDD gate before editing production files")
    p_srv.add_argument("--no-quality-gates", action="store_true", help="Disable AST/diff/security quality gates")
    p_srv.add_argument("--no-safeguards", action="store_true", help="Disable OWASP injection guard, file checkpoints & citation ledger")
    p_srv.add_argument("--clarify", action="store_true", help="Ask 1-3 short questions when the goal is vague/risky before running")
    p_srv.add_argument("--explorer-coder", action="store_true", help="Separate read-only EXPLORER -> clean CODER (+ conditional REVIEWER)")
    p_srv.add_argument("--latent-bridge", action="store_true", help="Enable experimental cross-peer latent inputs_embeds conditioning")
    p_srv.add_argument("--workspace", default=".", help="Workspace root directory for file/terminal tools")
    p_srv.add_argument("--offline", action="store_true", help="Disable web_search/web_extract tools")
    p_srv.add_argument("--quiet", action="store_true", help="Disable HF/tqdm progress bars on stderr")
    p_srv.add_argument("--warmup", action="store_true", help="Pre-warm the LLMs sequentially in the background on startup")
    p_srv.set_defaults(func=_cmd_serve)

    p_ui = sub.add_parser("ui", help="Launch the 100%% local native Python desktop app (tkinter/ttk, zero browser)")
    _add_runtime_args(p_ui)
    p_ui.add_argument("--max-steps", type=int, default=None)
    p_ui.add_argument("--max-tokens", type=int, default=None)
    p_ui.add_argument("--max-tool-chars", type=int, default=None)
    p_ui.add_argument("--context-chars", type=int, default=None)
    p_ui.add_argument("--no-auto-compact", action="store_true", help="Disable hardware-adaptive auto-compaction")
    p_ui.add_argument("--compact-ratio", type=float, default=None, help="Optional compaction fraction override (default: hardware-adaptive L3)")
    p_ui.add_argument("--enable-tools", action="store_true", default=True)
    p_ui.add_argument("--no-council", action="store_true", help="Disable automatic on-block council escalation")
    p_ui.add_argument("--tdd", action="store_true", help="Enforce Red->Green TDD gate before editing production files")
    p_ui.add_argument("--no-quality-gates", action="store_true", help="Disable AST/diff/security quality gates")
    p_ui.add_argument("--no-safeguards", action="store_true", help="Disable OWASP injection guard, file checkpoints & citation ledger")
    p_ui.add_argument("--clarify", action="store_true", help="Ask 1-3 short questions when the goal is vague/risky before running")
    p_ui.add_argument("--explorer-coder", action="store_true", help="Separate read-only EXPLORER -> clean CODER (+ conditional REVIEWER)")
    p_ui.add_argument("--latent-bridge", action="store_true", help="Enable experimental cross-peer latent inputs_embeds conditioning")
    p_ui.add_argument("--workspace", default=".", help="Workspace root directory for file/terminal tools")
    p_ui.add_argument("--offline", action="store_true", help="Disable web_search/web_extract tools")
    p_ui.add_argument("--no-warmup", action="store_true", help="Skip the startup pre-warming splash screen")
    p_ui.add_argument("--warmup", action="store_true", help="Keep default startup pre-warming splash screen enabled")
    p_ui.add_argument("--quiet", action="store_true", help="Disable HF/tqdm progress bars on stderr")
    p_ui.set_defaults(func=_cmd_ui)

    p_pq = sub.add_parser("prequant", help="Pre-quantize all roles in roles.json to NF4 disk cache for fast startup/swaps")
    p_pq.add_argument("--roles", required=True)
    p_pq.add_argument("--device", default="cuda")
    p_pq.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    p_pq.add_argument("--cache-dir", default=".nf4_cache")
    p_pq.add_argument("--update-roles", action="store_true", help="Persist measured weight_bytes_est & kv_bytes_per_token_est back into roles.json")
    p_pq.set_defaults(func=_cmd_prequant)

    p_am = sub.add_parser("align-membrane", help="Align LinearGaussianAdapter latent bridges across all roles in roles.json")
    _add_runtime_args(p_am)
    p_am.add_argument("--prompts", help="Optional JSON list of shared anchor prompts")
    p_am.add_argument("--d-z", type=int, default=128)
    p_am.add_argument("--steps", type=int, default=200)
    p_am.add_argument("--lr", type=float, default=1e-2)
    p_am.add_argument("--out", default=".membrane_adapters")
    p_am.set_defaults(func=_cmd_align_membrane)

    p_un = sub.add_parser("undo", help="Restore the last N snapshotted file edits bit-for-bit (even outside Git)")
    p_un.add_argument("--steps", type=int, default=1)
    p_un.add_argument("--i180-state", default=".i180")
    p_un.set_defaults(func=_cmd_undo)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
