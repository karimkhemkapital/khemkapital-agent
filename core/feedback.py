"""Bus de rétroaction par tour et projections durables (SQLite / CodeChain / Membrane).

Chemin:
    TurnContext._add_r() -> Feedback.publish(ctx, rec) -> _write()
        -> SQLite (.i180/memory.sqlite: feedback + feedback_pending)
        -> CodeChain.record_feedback() (vault/ledger/chain.jsonl)
        -> ZurekPointerMembrane.apply_feedback() (checks_r_plus / errors_r_minus / conflicts_sigma / runtime_feedback)
    RoleEngine.generate() [@observe_generation] / TextHarness.generate() -> Feedback.generation() -> runtime()
    CLI/API standalone run_council() [@council_scope] -> attach(TurnContext) + code_chain + introspection

Contrats:
    - Identité d'événement: scope = SHA256([session_id, mission]), event = uuid4().hex, created = time.time_ns().
    - Les 3 destinations (SQLite, CodeChain, Membrane) sont indépendantes; toute panne est journalisée
      dans ``errors[dest]`` et conservée dans ``feedback_pending`` pour reprise via ``retry_pending()``.
    - ``attach(ctx)`` ne rappelle que le dernier signal non-runtime par (role, source, target) du même ``scope``.
    - Les mesures matérielles (``source='runtime'``) restent strictement séparées des verdicts sémantiques.

Math:
    - digest(v) = SHA256(canonical_json(v, sort_keys=True))
    - growth_p90, latency_p90_s = StreamingQuantile(q=0.90) sur les observations par rôle.
    - economical(role, p): p * task_value_s > swap_cost_s + latency_p90_s (L4, task_value_s=120 s).
"""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
import time
from contextlib import closing
from contextvars import ContextVar
from functools import wraps
from uuid import uuid4

current_turn = ContextVar("khemkapital_agent_turn", default=None)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     default=str).encode()).hexdigest()


def scope():
    ctx = current_turn.get()
    return digest([ctx.session_id, ctx.mission]) if ctx else "runtime"


def council_scope(fn):
    @wraps(fn)
    def run(engine, query, **kwargs):
        bus = getattr(engine, "feedback", None)
        if kwargs.get("turn_ctx") is not None or bus is None:
            return fn(engine, query, **kwargs)
        from core.turn_state import TurnContext
        ctx = TurnContext.create(kwargs.get("scope", "council"), uuid4().hex, query)
        token = current_turn.set(None)
        try:
            bus.attach(ctx)
            kwargs.update(turn_ctx=ctx, code_chain=bus.controller.code_chain)
            if kwargs.get("introspection") is None:
                kwargs["introspection"] = bus.controller
            return fn(engine, query, **kwargs)
        finally:
            current_turn.reset(token)
    return run


def observe_generation(fn):
    @wraps(fn)
    def run(self, role, *args, **kwargs):
        bus = getattr(self, "feedback", None)
        key = getattr(role, "value", str(role))
        started = time.monotonic()
        try:
            result = fn(self, role, *args, **kwargs)
        except InterruptedError:
            raise
        except Exception as exc:
            if bus:
                bus.runtime(key, {"error": type(exc).__name__}, failed=True)
            raise
        if bus:
            bus.generation(key, result.receipt, result.allocation_plan, time.monotonic() - started)
        return result
    return run


class Feedback:
    def __init__(self, controller):
        self.controller = controller
        self.db = controller.state_dir / "memory.sqlite"
        self.lock = threading.RLock()
        self.errors = {}
        self.latest = {}
        self.counts = {}
        from core.alloc import StreamingQuantile
        from collections import defaultdict
        self.latency = defaultdict(lambda: StreamingQuantile(default_val=0))
        self.growth = defaultdict(lambda: StreamingQuantile(default_val=0))
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS feedback(
                event TEXT PRIMARY KEY, scope TEXT, role TEXT, source TEXT,
                target TEXT, polarity TEXT, payload TEXT, created REAL)""")
            db.execute("CREATE INDEX IF NOT EXISTS feedback_by_scope ON feedback(scope, created)")

            db.execute("""CREATE TABLE IF NOT EXISTS feedback_pending(
                event TEXT, destination TEXT, workspace TEXT,
                PRIMARY KEY(event, destination))""")
            rows = db.execute("""SELECT payload FROM feedback WHERE rowid IN
                (SELECT max(rowid) FROM feedback WHERE source='runtime' GROUP BY role)""")
            for row, in rows:
                data = json.loads(row)
                self.latest[data["role"]] = data["facts"]
                if controller.membrane is not None:
                    controller.membrane.apply_feedback(data, persist=False)

        self.retry_pending()

    def _destinations(self):
        out = {}
        if self.controller.code_chain is not None:
            out["chain"] = self.controller.code_chain.record_feedback
        if self.controller.membrane is not None:
            out["membrane"] = self.controller.membrane.apply_feedback
        return out

    def _workspace(self):
        return digest([str(getattr(self.controller.membrane, "vault_dir", None)),
                       str(getattr(self.controller.code_chain, "workspace_root", None))])

    def retry_pending(self):
        with self.lock, closing(sqlite3.connect(self.db)) as db:
            rows = db.execute("""SELECT p.destination, f.payload FROM feedback_pending p
                 JOIN feedback f ON f.event=p.event WHERE p.workspace=? ORDER BY f.rowid""",
                 (self._workspace(),)).fetchall()
            destinations = self._destinations()
            for name, payload in rows:
                if name in destinations:
                    self._deliver(json.loads(payload), name, destinations[name])

    def _deliver(self, data, name, action):
        def deliver():
            action(data)
            with closing(sqlite3.connect(self.db)) as db, db:
                db.execute("DELETE FROM feedback_pending WHERE event=? AND destination=?", (data["event"], name))
            self.errors.pop(name, None)
        self._attempt(name, deliver)

    def attach(self, ctx):
        ctx.feedback = self
        current_turn.set(ctx)
        mem = self.controller.membrane
        if mem is not None:
            with closing(sqlite3.connect(self.db)) as db:
                rows = db.execute("""SELECT payload FROM feedback WHERE rowid IN
                            (SELECT max(rowid) FROM feedback WHERE scope=? AND source!='runtime'
                             GROUP BY role,source,target) ORDER BY rowid""", (scope(),))
                for row, in rows:
                    mem.apply_feedback(json.loads(row), persist=False)

    def publish(self, ctx, rec):
        data = dict(rec.to_dict(), scope=digest([ctx.session_id, ctx.mission]),
                    turn=str(ctx.turn_id), event=uuid4().hex, created=time.time_ns())
        self._write(data)

    def _attempt(self, name, action):
        try:
            return action()
        except Exception as exc:
            self.errors[name] = type(exc).__name__
            logging.getLogger(__name__).exception("Feedback projection failed: %s", name)

    def _write(self, data):
        with self.lock:
            pol = data["polarity"]
            self.counts[pol] = self.counts.get(pol, 0) + 1
            destinations = self._destinations()
            def store():
                with closing(sqlite3.connect(self.db)) as db, db:
                    db.execute("INSERT INTO feedback VALUES(?,?,?,?,?,?,?,?)",
                               (*[data[k] for k in ("event","scope","role","source","target","polarity")],
                                json.dumps(data, ensure_ascii=False), time.time()))
                    db.executemany("INSERT INTO feedback_pending VALUES(?,?,?)",
                                   [(data["event"], name, self._workspace()) for name in destinations])
            self._attempt("sqlite", store)
            for name, action in destinations.items():
                self._deliver(data, name, action)

    def runtime(self, role, facts, failed=False):
        ctx = current_turn.get()
        data = dict(created=time.time_ns(), role=role, source="runtime", target="decode", scope=scope(),
                    turn=str(ctx.turn_id) if ctx else "", event=uuid4().hex,
                    polarity="R-" if failed else "R+", proof_sha=digest(facts), facts=facts,
                    symptom=str(facts.get("error") or facts.get("mode") or "generation"))
        with self.lock:
            self.latest[role] = facts
            self._write(data)

    def generation(self, role, receipt, plan=None, elapsed=None):
        facts = {k: receipt[k] for k in (
            "mode", "role_uncertainty", "captured", "replayed_tokens", "kv_growths", "resident_bytes",
            "fallback_reason", "stop_reason", "vram_detail", "neuron_attention_flops", "neuron_attention_recaptured",
            "latent_bridge_in", "latent_bridge_alpha", "loop_stopped", "logit_entropy", "logit_variance") if k in receipt}
        for k in ("kv_capacity_tokens", "weight_bytes", "kv_bytes", "evict_roles", "delta_vram_bytes"):
            if hasattr(plan, k):
                facts[k] = getattr(plan, k)
        if elapsed is not None:
            self.latency[role].observe(elapsed)
            facts["latency_p90_s"] = self.latency[role].value()
        self.growth[role].observe(receipt.get("kv_growths", 0))
        facts["growth_p90"] = self.growth[role].value()
        failed = (receipt.get("eager_fallback") or receipt.get("latent_bridge_error") or receipt.get("latent_bridge_out_error")
                  or receipt.get("stop_reason") in ("physical_context_limit", "physical_vram_limit"))
        if failed:
            facts["error"] = "fallback" if isinstance(failed, str) else receipt.get("stop_reason")
        self.runtime(role, facts, bool(failed))

    def economical(self, role, probability):
        from core.alloc import should_escalate_council_economically
        previous = self.latest.get(role, {})
        return should_escalate_council_economically(
            failure_prob=probability, swap_cost_s=0,
            inference_cost_s=previous.get("latency_p90_s", 0))

    def summary(self):
        with self.lock:
            with closing(sqlite3.connect(self.db)) as db:
                pending = dict(db.execute("SELECT destination, count(*) FROM feedback_pending WHERE workspace=? GROUP BY destination",
                                          (self._workspace(),)))
            return dict(counts=dict(self.counts), runtime=dict(self.latest), errors=dict(self.errors), pending=pending)
