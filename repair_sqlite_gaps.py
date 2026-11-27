import ast
import hashlib
import sqlite3
import sys
from pathlib import Path


# IMPLEMENTS: Step 1
def _walk_ast_hierarchy(node: ast.AST, file_path: str, parent_qual: str | None = None, parent_id: str | None = None):
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            node_type = "class_definition" if isinstance(child, ast.ClassDef) else "function_definition"
            qualified = f"{parent_qual}.{child.name}" if parent_qual else child.name
            comp_id = f"{file_path}::{node_type}::{qualified}"
            yield child, node_type, qualified, comp_id, parent_id
            yield from _walk_ast_hierarchy(child, file_path, parent_qual=qualified, parent_id=comp_id)
        else:
            yield from _walk_ast_hierarchy(child, file_path, parent_qual=parent_qual, parent_id=parent_id)


# IMPLEMENTS: Step 2
def _line_byte_offsets(source_bytes: bytes) -> list[int]:
    offsets = [0]
    pos = 0
    for line in source_bytes.splitlines(keepends=True):
        pos += len(line)
        offsets.append(pos)
    return offsets


# IMPLEMENTS: Step 3
def repair_database(db_path: str, repo_root: str) -> None:
    root = Path(repo_root).resolve()
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    rows = cur.execute(
        """
        SELECT file_path FROM files
        WHERE parsed_as = 'python'
          AND (error_range_count > 0 OR crosscheck_json LIKE '%tree_sitter_lower%')
        """
    ).fetchall()

    total_files_checked = len(rows)
    total_recovered = 0

    for (rel_path,) in rows:
        full_path = root / rel_path
        if not full_path.is_file():
            continue

        source_bytes = full_path.read_bytes()
        try:
            source_text = source_bytes.decode("utf-8")
            module = ast.parse(source_text, filename=rel_path)
        except (UnicodeDecodeError, SyntaxError, ValueError):
            continue

        existing = cur.execute(
            "SELECT id, name, start_line, end_line FROM components WHERE file_path = ?",
            (rel_path,),
        ).fetchall()

        existing_ids = {r[0] for r in existing}
        existing_spans = {(r[1], r[2]) for r in existing}
        line_offsets = _line_byte_offsets(source_bytes)

        inserted_in_file = 0

        for node, node_type, qualified, comp_id, parent_id in _walk_ast_hierarchy(module, rel_path):
            decorators = getattr(node, "decorator_list", [])
            full_start = min(d.lineno for d in decorators) if decorators else node.lineno
            end_line = getattr(node, "end_lineno", node.lineno) or node.lineno

            if comp_id in existing_ids or (node.name, node.lineno) in existing_spans or (node.name, full_start) in existing_spans:
                continue

            # Handle duplicate names in the same scope cleanly
            final_id = comp_id
            suffix = 2
            while final_id in existing_ids:
                final_id = f"{comp_id}#{suffix}"
                suffix += 1

            start_byte = line_offsets[full_start - 1]
            end_byte = line_offsets[min(end_line, len(line_offsets) - 1)]
            raw_slice = source_bytes[start_byte:end_byte]
            raw_code = raw_slice.decode("utf-8", errors="replace")
            digest = hashlib.sha256(raw_slice).hexdigest()
            parent_link = "lexical" if parent_id else None

            cur.execute(
                """
                INSERT INTO components (
                    id, name, qualified_name, scope, parent_id, parent_link,
                    type, language, file_path, start_line, end_line,
                    start_byte, end_byte, sha256, tainted, raw_code
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'python', ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    final_id, node.name, qualified, None, parent_id, parent_link,
                    node_type, rel_path, full_start, end_line,
                    start_byte, end_byte, digest, raw_code,
                ),
            )
            existing_ids.add(final_id)
            inserted_in_file += 1
            total_recovered += 1

        if inserted_in_file > 0:
            cur.execute(
                "UPDATE files SET component_count = component_count + ? WHERE file_path = ?",
                (inserted_in_file, rel_path),
            )

    conn.commit()
    conn.close()
    print(f"[AST Gap-Filler] Checked {total_files_checked} flagged Python files | Recovered {total_recovered} missing components.")


# IMPLEMENTS: Step 4
def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: python repair_sqlite_gaps.py <sqlite_db_path> <repo_root_path>")
        sys.exit(1)
    repair_database(sys.argv[1], sys.argv[2])


if __name__ == "__main__":
    main()
