import ast


# IMPLEMENTS: Step 1
def _walk_ast_hierarchy(node: ast.AST, parent: str | None = None):
    """Yield (ast_node, parent_qualified_name, qualified_name) for all functions and classes."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            qualified = f"{parent}.{child.name}" if parent else child.name
            yield child, parent, qualified
            yield from _walk_ast_hierarchy(child, parent=qualified)
        else:
            yield from _walk_ast_hierarchy(child, parent=parent)


# IMPLEMENTS: Step 2
def _node_start_line(node: ast.AST) -> int:
    """Include decorators in start_line so line numbers match tree-sitter's span."""
    decorators = getattr(node, "decorator_list", [])
    if decorators:
        return min(d.lineno for d in decorators)
    return node.lineno


# IMPLEMENTS: Step 3
def fill_python_ast_gaps(
    source_bytes: bytes,
    rel_path: str,
    ts_components: list[dict],
    top_level_only: bool = False,
) -> list[dict]:
    """
    Compare Python's native AST against tree-sitter components for a .py file.
    Return only the components that tree-sitter missed.
    """
    try:
        source_text = source_bytes.decode("utf-8")
        module = ast.parse(source_text, filename=rel_path)
    except (UnicodeDecodeError, SyntaxError, ValueError):
        return []

    lines = source_text.splitlines(keepends=True)

    # Index what tree-sitter already captured by (name, body/def line or decorated start line)
    captured_keys = set()
    captured_spans = set()
    for comp in ts_components:
        captured_keys.add((comp["name"], comp["start_line"]))
        captured_spans.add((comp["name"], comp["start_line"], comp["end_line"]))

    recovered = []

    for node, parent, qualified in _walk_ast_hierarchy(module):
        if top_level_only and parent is not None:
            continue

        def_line = node.lineno
        full_start = _node_start_line(node)
        end_line = getattr(node, "end_lineno", def_line) or def_line

        # Skip if tree-sitter already found this exact function/class (with or without decorator offset)
        if (
            (node.name, def_line) in captured_keys
            or (node.name, full_start) in captured_keys
            or (node.name, full_start, end_line) in captured_spans
        ):
            continue

        node_type = "class_definition" if isinstance(node, ast.ClassDef) else "function_definition"
        raw_code = "".join(lines[full_start - 1 : end_line])

        recovered.append({
            "name": node.name,
            "qualified_name": qualified,
            "parent": parent,
            "type": node_type,
            "language": "python",
            "file_path": rel_path,
            "start_line": full_start,
            "end_line": end_line,
            "raw_code": raw_code,
            "extractor": "python_ast_fallback",
        })

    return recovered
