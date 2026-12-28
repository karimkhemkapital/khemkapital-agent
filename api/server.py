"""Serveur RPC HTTP local JSON sans dépendance externe pour ``RoleEngine`` et ``FractalAgent``.

Chemin:
    Client local -> ThreadingHTTPServer (GET /state, /role, /membrane, /vault, /introspection, /chain ;
        POST /infer, /agent, /warmup, /undo, /stop, /unload)
        -> RoleEngine / FractalRouter / FractalAgent / ZurekPointerMembrane / IntrospectionController / CodeChain

Contrats:
    - ``allow_tainted_actions`` est transmis localement à ``agent.run`` / ``run_pipeline`` (aucune mutation de config partagée).
    - Limite de corps JSON adaptative: max_body = max(1 MiB, free_ram // 8).
    - Expose ``feedback.summary()`` via ``/state`` et ``/introspection``, et la trace/vérification SHA-256 via ``/chain``.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

from agent.agent import FractalAgent
from agent.router import FractalRouter
from core.engine import RoleEngine
from core.introspection import list_i180_guides, read_i180_skill
from core.runtime import MemoryBudgetError


def _make_state(engine: RoleEngine, agent: FractalAgent) -> dict:
    return {
        "cancel_event": threading.Event(),
        "warmup_lock": threading.Lock(),
        "warmup": {
            "state": "idle",        # "idle" | "running" | "done" | "error"
            "current_role": None,
            "roles": [],
            "last_error": None,
            "started_at": None,
            "finished_at": None,
        },
        "engine": engine,
        "agent": agent,
    }


def _run_warmup(rt_state: dict, roles: list[str] | None = None) -> dict:
    engine: RoleEngine = rt_state["engine"]
    table = engine.residency.role_table
    if roles:
        order = [r for r in roles if r in table]
    else:
        # Warm lowest priority first so the highest-priority peer (e.g. LLM_1) ends resident in VRAM.
        order = sorted(table.keys(), key=lambda k: (table[k].priority, k))

    lock: threading.Lock = rt_state["warmup_lock"]
    if not lock.acquire(blocking=False):
        return dict(rt_state["warmup"])

    try:
        rt_state["warmup"] = {
            "state": "running",
            "current_role": None,
            "roles": [],
            "last_error": None,
            "started_at": time.time(),
            "finished_at": None,
        }
        cancel_ev: threading.Event = rt_state["cancel_event"]
        cancel_ev.clear()
        done_list: list[dict] = []
        for role_key in order:
            if cancel_ev.is_set():
                break
            rt_state["warmup"]["current_role"] = role_key
            t0 = time.perf_counter()
            res = engine.generate(
                role_key,
                "OK",
                max_new_tokens=2,
                min_new_tokens=2,
                scope=f"warmup:{role_key}",
                cancel_event=cancel_ev,
                use_chat_template=True,
                enable_thinking=False,
                do_sample=False,
            )
            dt = round(time.perf_counter() - t0, 2)
            done_list.append({
                "role": role_key,
                "elapsed_s": dt,
                "mode": res.receipt.get("mode"),
                "captured": bool(res.receipt.get("captured", False)),
            })
            rt_state["warmup"]["roles"] = list(done_list)
        rt_state["warmup"]["current_role"] = None
        rt_state["warmup"]["state"] = "done"
        rt_state["warmup"]["finished_at"] = time.time()
        return dict(rt_state["warmup"])
    except Exception as exc:
        rt_state["warmup"]["current_role"] = None
        rt_state["warmup"]["state"] = "error"
        rt_state["warmup"]["last_error"] = f"{type(exc).__name__}: {exc}"
        rt_state["warmup"]["finished_at"] = time.time()
        return dict(rt_state["warmup"])
    finally:
        lock.release()


def _make_handler(engine: RoleEngine, router: FractalRouter, agent: FractalAgent, rt_state: dict):
    class RuntimeHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_bytes(self, code: int, body: bytes, content_type: str) -> None:
            close_conn = self.headers.get("Connection", "").lower() == "close"
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            if close_conn:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(code, body, "application/json; charset=utf-8")

        def _read_json(self) -> dict:
            from core.runtime import probe_ram

            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            _rtot, rfree = probe_ram()
            max_body = max(1 * 1024 * 1024, (rfree // 8) if rfree > 0 else 64 * 1024 * 1024)
            if length > max_body:
                raise ValueError(f"JSON body too large ({length} bytes > adaptive limit {max_body} bytes)")
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            route_path = parsed.path
            qs = parse_qs(parsed.query)

            if route_path == "/state":
                payload = engine.residency.try_snapshot_state() or engine.residency.snapshot_state()
                if engine.membrane is not None:
                    payload["membrane"] = engine.membrane.stats()
                if getattr(agent, "introspection", None) is not None:
                    payload["introspection"] = agent.introspection.stats()
                if getattr(agent, "checkpointer", None) is not None:
                    payload["checkpoints"] = agent.checkpointer.count()
                if getattr(agent, "guard", None) is not None:
                    payload["tainted_reasons"] = agent.guard.tainted_reasons(agent._active_guard_key or "")
                budgets = {}
                for key in engine.residency.role_table:
                    try:
                        budgets[key] = engine.residency.role_context_budget(
                            key,
                            compact_ratio=agent.config.compact_ratio,
                            activation_margin_bytes=agent.config.activation_margin_bytes,
                        )
                    except Exception:
                        pass
                payload["compaction_budgets"] = budgets
                payload["warmup"] = dict(rt_state["warmup"])
                self._send_json(200, payload)
                return

            if route_path == "/membrane":
                if engine.membrane is None:
                    self._send_json(200, {"enabled": False, "pointers": 0, "pointers_detail": []})
                else:
                    self._send_json(200, {"enabled": True, **engine.membrane.snapshot()})
                return

            if route_path == "/vault":
                if engine.membrane is None:
                    self._send_json(200, {"enabled": False, "attracted": [], "corridor": [], "repelled": []})
                    return
                query = (qs.get("q") or [""])[0]
                limit_raw = (qs.get("limit") or [None])[0]
                limit = int(limit_raw) if (limit_raw and str(limit_raw).isdigit()) else None
                mode_q = (qs.get("mode") or ["janus"])[0]
                if mode_q == "flat":
                    flat_res = engine.membrane.search_vault(query, limit=limit, include_corridor=True)
                    self._send_json(200, {"enabled": True, "query": query, "mode": "flat", "results": flat_res})
                    return
                res = engine.membrane.retrieve_janus(query, limit=limit)
                self._send_json(200, {"enabled": True, "query": query, **res})
                return

            if route_path == "/introspection":
                guide = (qs.get("guide") or [None])[0]
                if guide:
                    try:
                        content = read_i180_skill(guide)
                        self._send_json(200, {"guide": guide, "content": content})
                    except (ValueError, FileNotFoundError) as exc:
                        self._send_json(404, {"error": str(exc)})
                    return
                stats = agent.introspection.stats() if getattr(agent, "introspection", None) is not None else {}
                self._send_json(200, {"stats": stats, "guides": list_i180_guides()})
                return

            if route_path == "/chain":
                cc = getattr(agent, "code_chain", None)
                if cc is None:
                    self._send_json(200, {"enabled": False})
                    return
                payload = {"enabled": True, "summary": cc.summary()}
                if (qs.get("verify") or ["0"])[0] in ("1", "true", "yes"):
                    payload["integrity"] = cc.verify_chain()
                target_q = (qs.get("target") or [None])[0]
                if target_q is not None:
                    payload["trace"] = cc.trace(target_q)
                self._send_json(200, payload)
                return

            if route_path == "/role":
                roles = {}
                for key, spec in engine.residency.role_table.items():
                    roles[key] = {
                        **spec.to_dict(),
                        "signatures": list(router.attributions.available_signatures(key)),
                    }
                self._send_json(200, {"roles": roles})
                return

            self._send_json(404, {"error": f"Unknown endpoint: {route_path}"})

        def do_POST(self) -> None:
            route_path = urlsplit(self.path).path
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return

            try:
                if route_path == "/stop":
                    rt_state["cancel_event"].set()
                    self._send_json(200, {"stopping": True})
                    return

                if route_path == "/warmup":
                    roles = body.get("roles")
                    if roles is not None and not isinstance(roles, list):
                        self._send_json(400, {"error": "'roles' must be a list of role names"})
                        return
                    if bool(body.get("async", False)):
                        if rt_state["warmup"].get("state") == "running":
                            self._send_json(202, {"warmup": dict(rt_state["warmup"])})
                            return
                        t = threading.Thread(target=_run_warmup, args=(rt_state, roles), daemon=True)
                        t.start()
                        time.sleep(0.05)
                        self._send_json(202, {"warmup": dict(rt_state["warmup"])})
                        return
                    result = _run_warmup(rt_state, roles)
                    self._send_json(200 if result["state"] != "error" else 500, {"warmup": result})
                    return

                if route_path == "/infer":
                    prompt = body.get("prompt")
                    if not isinstance(prompt, str) or not prompt:
                        self._send_json(400, {"error": "Missing non-empty 'prompt'"})
                        return
                    cancel_ev: threading.Event = rt_state["cancel_event"]
                    cancel_ev.clear()
                    decision = router.route(
                        prompt,
                        forced_role=body.get("role"),
                        forced_signature=body.get("task"),
                        max_new_tokens=body.get("max_new_tokens"),
                        cancel_event=cancel_ev,
                    )
                    res = engine.generate(
                        decision.role,
                        prompt,
                        max_new_tokens=decision.max_new_tokens,
                        scope=body.get("scope"),
                        attribution=decision.attribution,
                        segment=body.get("segment"),
                        cancel_event=cancel_ev,
                        use_chat_template=bool(body.get("chat_template", True)),
                        enable_thinking=body.get("enable_thinking"),
                        do_sample=bool(body.get("do_sample", False)),
                    )
                    self._send_json(
                        200,
                        {
                            "role": res.role,
                            "task": res.task_signature,
                            "route_source": decision.source,
                            "text": res.text,
                            "prompt_tokens": res.prompt_tokens,
                            "new_tokens": res.new_tokens,
                            "cached_tokens": res.cached_tokens,
                            "evict_roles": list(res.allocation_plan.evict_roles),
                            "receipt": res.receipt,
                        },
                    )
                    return

                if route_path == "/undo":
                    steps_n = max(1, int(body.get("steps", 1) or 1))
                    restored = agent.undo_last_edits(steps=steps_n)
                    rem = agent.checkpointer.count() if getattr(agent, "checkpointer", None) is not None else 0
                    self._send_json(200, {"ok": True, "restored": restored, "remaining_checkpoints": rem})
                    return

                if route_path == "/agent":
                    goal = body.get("goal") or body.get("prompt")
                    if not isinstance(goal, str) or not goal:
                        self._send_json(400, {"error": "Missing non-empty 'goal'"})
                        return
                    cancel_ev = rt_state["cancel_event"]
                    cancel_ev.clear()
                    # Thread-safe one-shot human approval passed locally (no shared config mutation!).
                    allow_tainted = body.get("allow_tainted_actions")
                    allow_opt = None if allow_tainted is None else bool(allow_tainted)
                    if bool(body.get("multi_role", False)):
                        res = agent.run_pipeline(
                            goal,
                            sub_tasks=body.get("sub_tasks"),
                            synthesize=bool(body.get("synthesize", True)),
                            cancel_event=cancel_ev,
                            allow_tainted_actions=allow_opt,
                        )
                    else:
                        res = agent.run(
                            goal,
                            forced_role=body.get("role"),
                            forced_signature=body.get("task"),
                            cancel_event=cancel_ev,
                            allow_tainted_actions=allow_opt,
                        )
                    tools_used = [s.tool_name for s in res.steps if s.tool_name]
                    self._send_json(
                        200,
                        {
                            "role": res.role,
                            "task": res.task_signature,
                            "completed": res.completed,
                            "stop_reason": res.stop_reason,
                            "final_answer": res.final_answer,
                            "role_swaps": res.role_swaps,
                            "compactions": res.compactions,
                            "tools_used": tools_used,
                            "tainted_reasons": list(res.tainted_reasons),
                            "r_minus_count": int(getattr(res, "r_minus_count", 0)),
                            "open_checklist": list(getattr(res, "open_checklist", ())),
                            "council_runs": int(getattr(res, "council_runs", 0)),
                            "chain_head": str(getattr(res, "chain_head", "")),
                            "chain_summary": (agent.code_chain.summary() if getattr(agent, "code_chain", None) is not None else None),
                            "constraints": (dict(agent._turn_ctx.constraints) if getattr(agent, "_turn_ctx", None) is not None else None),
                            "membrane": engine.membrane.stats() if engine.membrane is not None else None,
                            "introspection": agent.introspection.stats() if getattr(agent, "introspection", None) is not None else None,
                            "steps": [
                                {
                                    "step_idx": s.step_idx,
                                    "role": s.role,
                                    "task_signature": s.task_signature,
                                    "tool_name": s.tool_name,
                                    "tool_args": s.tool_args,
                                    "tool_result": s.tool_result,
                                    "raw_output": s.raw_output,
                                    "cached_tokens": s.cached_tokens,
                                    "replayed_tokens": s.replayed_tokens,
                                    "evict_roles": list(s.evict_roles),
                                    "membrane_stagnating": s.membrane_stagnating,
                                }
                                for s in res.steps
                            ],
                        },
                    )
                    return

                if route_path == "/unload":
                    role = body.get("role")
                    if role:
                        engine.unload(role)
                    else:
                        engine.unload_all()
                    self._send_json(200, engine.residency.snapshot_state())
                    return

                self._send_json(404, {"error": f"Unknown endpoint: {route_path}"})
            except KeyError as exc:
                self._send_json(404, {"error": str(exc)})
            except MemoryBudgetError as exc:
                self._send_json(507, {"error": str(exc)})
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except Exception as exc:
                self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

    return RuntimeHandler


def serve(
    engine: RoleEngine,
    router: FractalRouter,
    agent: FractalAgent,
    *,
    host: str = "127.0.0.1",
    port: int = 11435,
    warmup: bool = False,
) -> ThreadingHTTPServer:
    """Create and return the bound HTTP server (call ``.serve_forever()``)."""
    rt_state = _make_state(engine, agent)
    if warmup:
        threading.Thread(target=_run_warmup, args=(rt_state, None), daemon=True).start()
    handler = _make_handler(engine, router, agent, rt_state)
    httpd = ThreadingHTTPServer((host, int(port)), handler)
    httpd.runtime_state = rt_state
    return httpd
