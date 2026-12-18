"""In-memory boundaries around native decode-loop iterations, without disk edits.

Only callback insertion is performed. The original algorithm/decorators remain;
regression against the original function is required before measurements.
"""
import ast
import hashlib
import inspect
import textwrap


def instrument_cycles(function, callback):
    original = inspect.unwrap(function)
    if original.__closure__:
        raise ValueError('Closure functions are not supported')
    source = textwrap.dedent(inspect.getsource(original))
    tree = ast.parse(source)
    definitions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if len(definitions) != 1:
        raise ValueError('Expected exactly one function definition')
    definition = definitions[0]
    if definition.name != original.__name__:
        raise ValueError('Function name mismatch')
    loops = [n for n in ast.walk(definition) if isinstance(n, ast.While)
             and isinstance(n.test, ast.Compare)
             and isinstance(n.test.left, ast.Name) and n.test.left.id == 'start'
             and len(n.test.ops) == 1 and isinstance(n.test.ops[0], ast.Lt)
             and len(n.test.comparators) == 1 and isinstance(n.test.comparators[0], ast.Name)
             and n.test.comparators[0].id == 'max_length']
    if len(loops) != 1:
        raise ValueError('Expected one native while start < max_length loop')
    namespace = dict(original.__globals__)
    missing=object();prior_binding=namespace.get(definition.name,missing)
    hook_name = '_sllm_native_cycle_callback'
    if hook_name in namespace:
        raise ValueError('Reserved callback name already defined')
    namespace[hook_name] = callback
    loop = loops[0]
    def event(name):
        return ast.Expr(value=ast.Call(func=ast.Name(id=hook_name, ctx=ast.Load()),
            args=[ast.Constant(value=name), ast.Call(func=ast.Name(id='locals', ctx=ast.Load()),
                                                    args=[], keywords=[])], keywords=[]))
    loop.body = [event('begin'), ast.Try(body=loop.body, handlers=[], orelse=[],
                                        finalbody=[event('end')])]
    ast.fix_missing_locations(tree)
    compiled = compile(tree, inspect.getsourcefile(original)+'<cycle-hooks>', 'exec')
    exec(compiled, namespace)
    result = namespace[definition.name]
    # exec installs function -> globals -> function. That unreachable cycle
    # also retains callback-captured native KV after a request is destroyed.
    # Restore the original global binding; no generated self-cycle is needed.
    if prior_binding is missing:namespace.pop(definition.name)
    else:namespace[definition.name]=prior_binding
    result.__sllm_cycle_provenance__ = dict(
        source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        transformed_ast_sha256=hashlib.sha256(ast.dump(tree).encode()).hexdigest(),
        source_file=inspect.getsourcefile(original),
        change='callback at native loop entry and finally-exit only; no GPU synchronization')
    return result
