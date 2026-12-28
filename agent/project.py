from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from core.feedback import digest
from core.introspection import _normalize_tool_result


def extract_module(raw, symbols=()):
    blocks = re.findall(r"(?ims)^\s*\x60{3}(?:python3?|py)?[ \t]*\r?\n(.*?)^\s*\x60{3}", raw)
    candidates = blocks or [raw]
    issues = []
    for candidate in candidates:
        text = candidate.strip() + "\n"
        try:
            tree = ast.parse(text)
            compile(tree, "<project>", "exec")
        except SyntaxError as exc:
            issues.append(str(exc))
            continue
        names = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        missing = set(symbols) - names
        if not missing:
            return text
        issues.append(f"Missing definitions {sorted(missing)}")
    raise ValueError(" | ".join(issues))


class ProjectTurn:
    def __init__(self, agent, goal, role, on_event, cancel_event=None):
        self.agent = agent
        self.root = Path(agent.config.workspace_root).resolve()
        self.event = on_event
        self.cancel_event = cancel_event
        self.sid = f"{agent.config.scope}:project"
        self.ctx, _ = agent._build_turn_context(self.sid, agent._next_turn_id(), goal)
        self.route = agent.router.route(goal, forced_role=role, cancel_event=cancel_event)
        self.ctx.active_role = self.route.role
        self.steps = []
        self.outputs = {}

    def tool(self, name, **args):
        from agent.agent import AgentStep
        i = len(self.steps)
        raw = json.dumps(dict(tool=name, args=args), ensure_ascii=False)
        obs, blocked, stalled = self.agent._execute_tool_call(
            self.sid, f"{self.ctx.turn_id}.{i}", self.route.role, name, args)
        self.steps.append(AgentStep(i, self.route.role, self.route.task_signature, raw, name, args, obs,
                                    membrane_stagnating=stalled))
        self.event(dict(tool=name, args=args, result=obs, blocked=blocked))
        if blocked or _normalize_tool_result(obs)[1] != "ok" or "[FIX_NOW]" in obs:
            raise ValueError(obs)
        return obs

    def draft(self, prompt, role=None):
        from agent.agent import AgentStep
        role = role or self.route.role
        self.ctx.active_role = role
        self.agent.introspection.before_iteration(self.sid)
        self.event(dict(role=role, prompt=prompt))
        result = self.agent.engine.generate(role, prompt, use_chat_template=True, do_sample=False,
            scope=self.sid, cancel_event=self.cancel_event,
            attribution=self.route.attribution if role == self.route.role else None,
            max_new_tokens=self.agent.config.max_new_tokens_per_step)
        self.steps.append(AgentStep(len(self.steps), role, result.task_signature, result.text,
                                    cached_tokens=result.cached_tokens,
                                    replayed_tokens=result.receipt.get("replayed_tokens",0)))
        self.event(dict(role=role, raw=result.text, receipt=result.receipt, tokens=result.new_tokens))
        return result.text

    def put(self, name, text, symbols):
        fp = self.root / name
        if self.agent.code_chain and not self.agent.code_chain.is_blueprinted(name):
            self.tool("chain_blueprint", entries=[dict(path=name, symbols=list(symbols))])
        if fp.exists():
            old = fp.read_text(encoding="utf8")
            if old != text:
                self.tool("edit_file", path=name, target=old, replacement=text)
        else:
            self.tool("write_file", path=name, content=text)
        if fp.read_text(encoding="utf8") != text:
            raise ValueError("Content mismatch after write")
        self.outputs[name] = digest(text)

    def check(self, name, passed, detail, content):
        self.agent.introspection.record_step_outcome(self.sid, role=self.route.role,
            step_id=name, strategy="project", passed=passed, detail=detail, content=content, turn_ctx=self.ctx)
        if self.agent.membrane:
            self.agent.membrane.propose(role=self.route.role, slot_id=f"project:{name}",
                kind="verification" if passed else "error", content=detail,
                variance=.01 if passed else .9, verified=passed)
        self.event(dict(check=name, passed=passed, detail=detail))

    def finish(self, detail, reason):
        roles = [s.role for s in self.steps]
        self.ctx.active_role = self.route.role
        return self.agent._finalize_turn(
            ctx=self.ctx, answer=detail, steps=self.steps, stop_reason=reason,
            role=self.route.role, task_signature=self.route.task_signature,
            role_swaps=sum(a != b for a, b in zip(roles, roles[1:])), compactions=0)

    def validate(self, module, src, suite, verifier, review_role):
        from core.introspection import parse_pytest_result
        name = f"test_{module}.py"
        self.tool("terminal", command="python " + name)
        command = "python -m unittest -v " + name
        verbose = self.tool("terminal", command=command)
        proof = parse_pytest_result("terminal", {"command": command}, verbose)
        if not proof:
            raise ValueError("No valid test run was observed")
        ok, detail = verifier(self.root)
        if not isinstance(ok, bool) or not isinstance(detail, str) or not detail.strip():
            raise ValueError("The project verifier did not supply a verdict and evidence")
        if any(digest((self.root / f).read_text(encoding="utf8")) != sha
               for f, sha in self.outputs.items()):
            raise ValueError("Files changed during validation")
        if ok:
            self.agent.evidence.record("terminal", detail)
        self.check(module, ok, detail, [src, suite, proof])
        if review_role and review_role != self.route.role:
            self.review(module, review_role, proof, ok, detail)
        contract = self.agent.introspection.active_contract(self.sid)
        self.event(dict(contract=contract))
        if ok and (not contract or contract.get("manquants")):
            raise ValueError(f"Unresolved checks {contract}")
        if not json.loads(self.tool("chain_verify")).get("ok"):
            raise ValueError("Chain verification failed")
        return self.finish(detail, "final" if ok else "verification_failed")

    def review(self, module, role, proof, passed, detail):
        from agent.agent import AgentStep
        prompt = (f"Task: {self.ctx.mission}\nReview the evidence for {module}. "
                  f"{proof['summary']}\n{detail}\nDo these results pass the requested numerical checks? Answer PASS or FAIL.")
        self.agent.introspection.before_iteration(self.sid)
        self.event(dict(role=role, prompt=prompt))
        self.ctx.active_role = role
        try:
            result = self.agent.engine.generate(role, prompt, use_chat_template=True,
                scope=self.sid + ":review", exact_choices=["PASS", "FAIL"], cancel_event=self.cancel_event)
            self.event(dict(role=role, raw=result.text, receipt=result.receipt, tokens=result.new_tokens))
            self.steps.append(AgentStep(len(self.steps),role,result.task_signature,result.text))
            if result.text == ("PASS" if passed else "FAIL"):
                self.ctx.add_r_plus("review",module,"Verdict matches numerical verification",
                                    proof_sha=digest([prompt, result.text, self.outputs]))
            else:
                self.ctx.add_sigma("review",module,"Peer verdict disagrees with numerical verification")
        finally:
            self.ctx.active_role = self.route.role

def module_parts(raw, required):
    candidate = extract_module(raw, required)
    tree = ast.parse(candidate)
    functions = {f.name:f for f in tree.body if isinstance(f, ast.FunctionDef)}
    for symbol in required:
        if symbol not in functions:
            raise ValueError(f"Expected a function {symbol}")
    return [functions[name] for name in required]


def assemble(turn, module, specifications, existing, reuse):
    tree = ast.parse(existing or "")
    old = {f.name: f for f in tree.body if isinstance(f,ast.FunctionDef)}
    pending = {}
    for spec in specifications:
        symbols = spec["names"]
        before = "\n\n".join(ast.unparse(old[s]) for s in symbols if s in old)
        prompt = ("Write numerical Python 3 code for " + module + ".py. Only math and cmath are available. "
                  "Use Python lists, tuples, loops and scalar arithmetic. No numpy, no classes. "
                  "Return a single Python code fence containing ONLY these complete top-level functions: "
                  + ", ".join(symbols) + ". No examples.\n")
        if spec.get("prompt"):
            prompt = spec["prompt"]
        if before and spec.get("prompt"):
            prompt += before
        if before and not spec.get("prompt"):
            prompt += "Fix the following implementation, keeping all arguments unchanged:\n" + before + "\n"
        if not spec.get("prompt"):
            prompt += spec["instruction"]
        if spec.get("feedback"):
            prompt += "\nPrior error to correct: " + spec["feedback"]
        key = ",".join(symbols)
        raw = reuse.get(key)
        if raw:
            turn.event(dict(reused=key, raw=raw, fingerprint=digest(raw)))
        else:
            raw = turn.draft(prompt)
        try:
            functions = module_parts(raw, symbols)
        except ValueError as exc:
            turn.check(key,False,str(exc),raw)
            raise
        for fn in functions:
            donors = {k.split(":",1)[1]:v for k,v in reuse.items() if k.startswith(fn.name+":")}
            if donors:
                from agent.repair import combine_assignments
                combine_assignments(fn, donors)
                turn.event(dict(recombined=fn.name, donors={k:digest(v) for k,v in donors.items()}))
            pending[fn.name] = fn
    body = []
    if any(spec.get("remove_stale_docstring") for spec in specifications) and ast.get_docstring(tree) is not None:
        tree.body.pop(0)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            body.append(pending.pop(node.name,node))
        else:
            body.append(node)
    body.extend(pending.values())
    tree.body = body
    used = {node.id for node in ast.walk(tree) if isinstance(node,ast.Name)}
    imported = {a.asname or a.name for node in tree.body if isinstance(node,ast.Import) for a in node.names}
    for lib in sorted((used & {"math","cmath"})-imported):
        tree.body.insert(0, ast.Import(names=[ast.alias(name=lib)]))
    src = ast.unparse(ast.fix_missing_locations(tree)) + "\n"
    compile(src, module+".py", "exec")
    return src


def build_suite(turn, module, checks, api, reuse):
    import textwrap
    prompt = (f"Create executable unit tests of {module}.py. Already imported: math, cmath, unittest, {module}. "
              f"Module API: {api}\n"
              "Return one Python code fence containing exactly two top-level functions def test_first(): and def test_second(): "
              "with plain Python assert statements. Use qualified names starting with " + module +
              ". Use comprehensions instead of long repeated lists. No classes, no examples, no mock data for outputs.\n"
              + str(checks))
    if isinstance(checks, list):
        parts = []
        for idx, description in enumerate(checks, 1):
            key = f"test_{idx}"
            prompt = (f"Write one Python function def {key}(): using plain assert. "
                      f"Already imported math and {module}. Use {module}. prefix for its functions. "
                      f"Return only that Python function in one code fence.\n{description}")
            if key in reuse:
                raw = reuse[key]
                turn.event(dict(reused=key,raw=raw,fingerprint=digest(raw)))
            else:
                raw = turn.draft(prompt)
            parts.append(ast.unparse(module_parts(raw,[key])[0]))
        reuse = dict(reuse, tests="\n\n".join(parts))
    raw = reuse.get("tests")
    if raw:
        turn.event(dict(reused="tests", raw=raw, fingerprint=digest(raw)))
    else:
        raw = turn.draft(prompt)
    src = extract_module(raw)
    tree = ast.parse(src)
    tests = [f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name.startswith("test")]
    if len({f.name for f in tests}) != len(tests):
        raise ValueError("Duplicate test name")
    if len(tests)<2 or any(not any(isinstance(n,ast.Assert) for n in ast.walk(fn)) for fn in tests):
        raise ValueError("Expected two executable independent assertion functions")
    imports = [ast.unparse(n) for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom))]
    suite = "\n".join(dict.fromkeys(["import math","import cmath","import unittest","import "+module,*imports]))
    suite += "\n\n\nclass NumericalTests(unittest.TestCase):\n"
    for f in tests:
        if any(isinstance(s, ast.ImportFrom) and s.module==module and
               len(s.names)==1 and s.names[0].name==module for s in f.body):
            f.body = [s for s in f.body if not (isinstance(s,ast.ImportFrom) and s.module==module and
                      len(s.names)==1 and s.names[0].name==module and s.names[0].asname in (None,module))]
        for node in ast.walk(f):
            if not isinstance(node, ast.Assert):
                continue
            expr=node.test
            if isinstance(expr,ast.Call) and isinstance(expr.func,ast.Name) and expr.func.id=="abs" and len(expr.args)==1:
                comparison=expr.args[0]
                if isinstance(comparison,ast.Compare) and len(comparison.ops)==1 and isinstance(comparison.ops[0],(ast.Lt,ast.LtE)):
                    expr.args[0]=comparison.left
                    comparison.left=expr
                    node.test=comparison
            if isinstance(node.test,ast.Compare) and ast.dump(node.test.left)==ast.dump(node.test.comparators[0]):
                raise ValueError("A comparison with itself cannot verify a result")
        f.args.args = [ast.arg(arg="self")]
        suite += textwrap.indent(ast.unparse(f),"    ") + "\n\n"
    suite += '\nif __name__ == "__main__":\n    unittest.main()\n'
    compile(suite,"test_"+module+".py","exec")
    return suite


def solve(turn, module, specifications, checks, validate, reuse=None, repair=None,
          review_role=None, prompts=None, preflight=None):
    if not re.fullmatch(r"[a-zA-Z_]\w*", module):
        raise ValueError("Expected a Python module name")
    name = module+".py"
    test = "test_"+name
    fp = turn.root/name
    old = ""
    for path in (fp, turn.root / test):
        if path.is_symlink() or path.resolve().parent != turn.root:
            raise ValueError(f"Invalid project path {path.name}")
    if fp.exists():
        turn.tool("chain_map", path=name)
        turn.tool("read_file",path=name)
        old = fp.read_text(encoding="utf8")
        turn.event(dict(original=old))
    else:
        turn.tool("list_dir",path=".")
    test_path = turn.root / test
    previous_tests = None
    if test_path.exists():
        turn.tool("chain_map", path=test)
        turn.tool("read_file", path=test)
        previous_tests = test_path.read_text(encoding="utf8")
    reuse = dict(reuse or {})
    for key, prompt in (prompts or {}).items():
        if key in reuse:
            raise ValueError("Duplicate fragment " + key)
        reuse[key] = turn.draft(prompt)
    src = assemble(turn,module,specifications,old,reuse or {})
    symbols = [s for spec in specifications for s in spec["names"]]
    if repair:
        from agent.repair import repair_numeric
        function, assignment, probe = repair
        if not probe(src):
            src = repair_numeric(src,function,probe,assignment)
            turn.event(dict(repaired=function,assignment=assignment,fingerprint=digest(src)))
    api = ", ".join(f.name+"("+ast.unparse(f.args)+")" for f in ast.parse(src).body if isinstance(f,ast.FunctionDef))
    suite = build_suite(turn,module,checks,api,reuse or {})
    if previous_tests is not None and previous_tests != suite:
        raise ValueError(f"Existing test suite {test} differs from the proposed suite")
    if preflight:
        preflight(src, suite)
    if (fp.read_text(encoding="utf8") if fp.exists() else "") != old or (
            test_path.read_text(encoding="utf8") if test_path.exists() else None) != previous_tests:
        raise ValueError("Workspace changed during generation")
    turn.put(name, src, symbols)
    turn.put(test, suite, [])
    turn.tool("read_file",path=name)
    turn.tool("read_file",path=test)
    return turn.validate(module, src, suite, validate, review_role)

