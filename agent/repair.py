"""Local repair candidates for pure numeric functions, validated by a caller-supplied probe."""
import ast


def variations(tree, function, assignment=None):
    fn = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==function)
    for stmt in ast.walk(fn):
        if not isinstance(stmt,(ast.Assign,ast.AugAssign,ast.Return,ast.For)):
            continue
        target = stmt.targets[0] if isinstance(stmt,ast.Assign) else getattr(stmt,"target",None)
        if assignment and (not target or ast.unparse(target)!=assignment):
            continue
        expr = stmt.iter if isinstance(stmt,ast.For) else stmt.value
        for node in ast.walk(expr):
            if isinstance(node,ast.BinOp) and isinstance(node.op,(ast.Sub,ast.Add)):
                old = node.op
                node.op = ast.Add() if isinstance(old,ast.Sub) else ast.Sub()
                yield ast.unparse(tree)+"\n"
                node.op = old
        if isinstance(stmt,ast.Assign) and isinstance(target,ast.Subscript):
            old = stmt
            for op in (ast.Add(),ast.Sub()):
                new = ast.AugAssign(target=target,op=op,value=expr)
                new=ast.copy_location(new,stmt)
                for parent in ast.walk(fn):
                    body = getattr(parent,"body",None)
                    if isinstance(body,list) and old in body:
                        idx=body.index(old)
                        body[idx]=new
                        yield ast.unparse(tree)+"\n"
                        body[idx]=old


def repair_numeric(module_text, function, probe, assignment=None):
    tree = ast.parse(module_text)
    if not any(isinstance(n,ast.FunctionDef) and n.name==function for n in tree.body):
        raise ValueError("Unknown function for repair")
    for candidate in variations(tree,function,assignment):
        if probe(candidate):
            return candidate
    raise ValueError("No tested arithmetic edit satisfied the probe")


def combine_assignments(function, donors):
    """Use an earlier model draft to replace a named expression or factor a repeated literal."""
    for key, raw in donors.items():
        from agent.project import extract_module
        tree = ast.parse(extract_module(raw))
        name, _, literal = key.partition("=")
        choices = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id == name]
        if len(choices) != 1:
            raise ValueError(f"Ambiguous donor for {name}")
        donor = choices[0]
        if literal:
            value = ast.literal_eval(literal)
            if type(value) not in (int, float):
                raise ValueError("Expected a scalar")
            class Factor(ast.NodeTransformer):
                def visit_Constant(self, node):
                    if type(node.value) == type(value) and node.value == value:
                        return ast.copy_location(ast.Name(id=name, ctx=ast.Load()), node)
                    return node
            function.body = [Factor().visit(stmt) for stmt in function.body]
            function.body.insert(0, donor)
        else:
            targets = [node for node in function.body if isinstance(node,ast.Assign)
                       and len(node.targets) == 1 and isinstance(node.targets[0],ast.Name)
                       and node.targets[0].id == name]
            if len(targets) != 1:
                raise ValueError(f"Expected one assignment to {name}")
            targets[0].value = donor.value
    return function
