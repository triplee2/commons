"""Stage 1: deterministic, large-scale structural inventory of a source repository.

Walks a repository, parses every Python, C, C++, Rust and Shell file with
tree-sitter across multiple CPU cores, and records every function, class,
struct, enum, union, trait, impl, module and namespace with exact byte and line
anchors, content hashes and stable IDs.

Designed for repositories ranging from single modules to 100,000+ file monorepos:
  * Parallel multi-core parsing & hashing with deterministic output ordering.
  * Batched Universal Ctags cross-checking (with automatic bisection fallback
    if a single file errors) instead of spawning one subprocess per file.
  * Streaming SQLite output (.sqlite / .db) with constant memory footprint and
    indexed tables, plus optional JSON output (.json) and --omit-raw-code.
  * Honest coverage guarantees: every in-scope file gets an explicit status
    (parsed, partial, failed, skipped); syntax errors taint overlapping
    components (including zero-width MISSING boundary tokens); out-of-scope
    files and directories are counted explicitly.
  * Parallel, bounded-memory verify_inventory() proves on-disk files, hashes,
    byte slices, line offsets, parent links and counts still match disk.
"""
import argparse
import ast
from bisect import bisect_left
import concurrent.futures
import hashlib
import json
import os
import platform
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import warnings
from importlib import metadata
from pathlib import Path

from tree_sitter_language_pack import get_parser

SCHEMA_VERSION = "2.1"
DEFAULT_MAX_BYTES = 5_000_000
BINARY_SNIFF_BYTES = 8192
SHEBANG_SNIFF_BYTES = 256
MAX_REPORTED_ERROR_RANGES = 100
SUBPROCESS_TIMEOUT_SECONDS = 30
DEFAULT_WORKERS = min(os.cpu_count() or 1, 16)
DEFAULT_CTAGS_BATCH_SIZE = 256
WORKER_CHUNK_SIZE = 32
SQLITE_MAGIC = b"SQLite format 3\x00"
SQLITE_EXTENSIONS = {".sqlite", ".sqlite3", ".db"}

LANGUAGES = ("bash", "c", "cpp", "python", "rust")

EXTENSION_MAP = {
    ".py": "python",
    ".pyi": "python",
    ".c": "c",
    ".h": "c",  # re-parsed as C++ when it does not parse as C
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".c++": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".hxx": "cpp",
    ".rs": "rust",
    ".sh": "bash",
    ".bash": "bash",
}

# Conventionally ".C" is C++ while ".c" is C, so this one is case sensitive.
CASE_SENSITIVE_EXTENSIONS = {".C": "cpp"}

SHELL_INTERPRETERS = {"sh", "bash", "dash", "ash", "ksh"}

TARGET_NODES = {
    "python": {"function_definition", "class_definition"},
    "c": {"function_definition", "struct_specifier", "enum_specifier", "union_specifier"},
    "cpp": {
        "function_definition",
        "struct_specifier",
        "class_specifier",
        "enum_specifier",
        "union_specifier",
        "namespace_definition",
    },
    "rust": {
        "function_item",
        "function_signature_item",
        "struct_item",
        "enum_item",
        "union_item",
        "trait_item",
        "impl_item",
        "mod_item",
        "type_item",
        "associated_type",
        "macro_definition",
    },
    "bash": {"function_definition"},
}

# These only count as definitions when they have a body. Without one they are
# forward declarations or plain type references ("struct foo *p;", "mod x;").
NEEDS_BODY_NODES = {
    "struct_specifier",
    "class_specifier",
    "enum_specifier",
    "union_specifier",
    "mod_item",
}

# In top-level-only mode these are still descended into, because they are
# namespaces rather than chunks of code: skipping them would hide everything
# inside.
TRANSPARENT_NODES = {"namespace_definition", "mod_item"}

# Node types that can own an out-of-line C++ member definition like Foo::bar.
SCOPE_OWNER_NODES = {"class_specifier", "struct_specifier", "namespace_definition"}

IGNORED_DIRS = frozenset({
    ".git",
    "venv",
    ".venv",
    "node_modules",
    "build",
    "dist",
    "target",
    "__pycache__",
})

# Independent cross-check tables. Each group is (name, ctags kinds, our node types).
# Rust unions and "mod" are left out of the Rust comparison on purpose: ctags
# does not report unions, and counts "mod x;" declarations that have no body.
CROSSCHECK_GROUPS = {
    "c": [
        ("functions", {"function"}, {"function_definition"}),
        ("types", {"struct", "union", "enum"}, {"struct_specifier", "union_specifier", "enum_specifier"}),
    ],
    "cpp": [
        ("functions", {"function"}, {"function_definition"}),
        (
            "types",
            {"class", "struct", "union", "enum"},
            {"class_specifier", "struct_specifier", "union_specifier", "enum_specifier"},
        ),
        ("namespaces", {"namespace"}, {"namespace_definition"}),
    ],
    "rust": [
        ("functions", {"function", "method"}, {"function_item", "function_signature_item"}),
        (
            "types",
            {"struct", "enum", "interface", "implementation", "typedef", "macro"},
            {"struct_item", "enum_item", "trait_item", "impl_item", "type_item", "associated_type", "macro_definition"},
        ),
    ],
    "bash": [("functions", {"function"}, {"function_definition"})],
}

CTAGS_LANGUAGE_NAMES = {"c": "C", "cpp": "C++", "rust": "Rust", "bash": "Sh"}

_PARSER_CACHE = {}


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_valid_utf8(data: bytes) -> bool:
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def node_text(node, source_bytes: bytes) -> str:
    return source_bytes[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def read_component_source(root_dir: str | Path, component: dict, verify_hash: bool = True) -> str:
    """Slice a component's source directly from disk using its byte anchors.
    Useful in Stage 2 when inventories are generated with --omit-raw-code."""
    path = Path(root_dir).resolve() / component["file_path"]
    start = component["start_byte"]
    end = component["end_byte"]
    with open(path, "rb") as handle:
        handle.seek(start)
        raw = handle.read(end - start)
    if verify_hash and sha256_hex(raw) != component["sha256"]:
        raise ValueError(f"{component['id']}: disk bytes do not match recorded sha256")
    return raw.decode("utf-8", errors="replace")


def classify_by_extension(filename: str):
    suffix = Path(filename).suffix
    if suffix in CASE_SENSITIVE_EXTENSIONS:
        return CASE_SENSITIVE_EXTENSIONS[suffix]
    return EXTENSION_MAP.get(suffix.lower())


def language_from_shebang(head: bytes):
    if not head.startswith(b"#!"):
        return None
    first_line = head.split(b"\n", 1)[0][2:].decode("utf-8", errors="replace").strip()
    parts = first_line.split()
    if not parts:
        return None
    interpreter = os.path.basename(parts[0])
    if interpreter == "env":
        candidates = [p for p in parts[1:] if not p.startswith("-") and "=" not in p]
        if not candidates:
            return None
        interpreter = os.path.basename(candidates[0])
    if interpreter in SHELL_INTERPRETERS:
        return "bash"
    if re.fullmatch(r"python[0-9.]*", interpreter):
        return "python"
    return None


def resolve_ignored_dirs(extra_ignored: list[str] | None = None, include_dirs: list[str] | None = None) -> set[str]:
    result = set(IGNORED_DIRS)
    if extra_ignored:
        result.update(extra_ignored)
    if include_dirs:
        result.difference_update(include_dirs)
    return result


def discover_files(root_dir: str, ignored_dirs: set[str] | frozenset[str] = IGNORED_DIRS) -> tuple[list[dict], dict]:
    """Return (candidates, out_of_scope). Candidates are files we will profile;
    out_of_scope counts everything deliberately not looked at."""
    root_path = Path(root_dir).resolve()
    candidates = []
    ignored_found = []
    symlinked_dirs = []
    unmapped_extensions = {}
    unclassified_errors = []

    for dirpath, dirnames, filenames in os.walk(root_path, followlinks=False):
        current = Path(dirpath)
        kept = []
        for dirname in sorted(dirnames):
            full = current / dirname
            rel = full.relative_to(root_path).as_posix()
            if dirname in ignored_dirs:
                ignored_found.append(rel)
            elif full.is_symlink():
                symlinked_dirs.append(rel)
            else:
                kept.append(dirname)
        dirnames[:] = kept

        for filename in sorted(filenames):
            full = current / filename
            rel = full.relative_to(root_path).as_posix()
            language = classify_by_extension(filename)
            detected_by = "extension"
            if language is None and Path(filename).suffix == "" and not full.is_symlink():
                try:
                    with open(full, "rb") as handle:
                        head = handle.read(SHEBANG_SNIFF_BYTES)
                except OSError as exc:
                    unclassified_errors.append({"file_path": rel, "error": f"{type(exc).__name__}: {exc}"})
                    continue
                language = language_from_shebang(head)
                detected_by = "shebang"
            if language is None:
                key = Path(filename).suffix.lower() or "<none>"
                unmapped_extensions[key] = unmapped_extensions.get(key, 0) + 1
                continue
            candidates.append({"file_path": rel, "abs": str(full), "language": language, "detected_by": detected_by})

    out_of_scope = {
        "ignored_dirs": sorted(ignored_found),
        "symlinked_dirs_not_followed": sorted(symlinked_dirs),
        "unmapped_extensions": dict(sorted(unmapped_extensions.items())),
        "unreadable_unclassified": unclassified_errors,
    }
    return candidates, out_of_scope


def parse_source(source_bytes: bytes, language: str):
    parser = _PARSER_CACHE.get(language)
    if parser is None:
        parser = get_parser(language)
        _PARSER_CACHE[language] = parser
    return parser.parse(source_bytes)


def error_region_count(tree) -> int:
    if not tree.root_node.has_error:
        return 0
    return len(collect_error_ranges(tree.root_node))


def parse_with_fallback(source_bytes: bytes, language: str, suffix: str):
    """Parse with the mapped language. A .h file is ambiguous (C or C++), so
    when the C parse has errors it is also parsed as C++ and whichever grammar
    produces fewer error regions wins (ties keep C)."""
    tree = parse_source(source_bytes, language)
    if suffix.lower() == ".h" and language == "c" and tree.root_node.has_error:
        cpp_tree = parse_source(source_bytes, "cpp")
        if error_region_count(cpp_tree) < error_region_count(tree):
            return cpp_tree, "cpp"
    return tree, language


def collect_error_ranges(root_node) -> list[dict]:
    """Outermost ERROR and MISSING regions of a (possibly partial) tree."""
    ranges = []
    stack = [root_node]
    while stack:
        node = stack.pop()
        if node.type == "ERROR" or node.is_missing:
            ranges.append({
                "kind": "MISSING" if node.is_missing else "ERROR",
                "start_line": node.start_point[0] + 1,
                "end_line": node.end_point[0] + 1,
                "start_byte": node.start_byte,
                "end_byte": node.end_byte,
            })
            continue
        for child in node.children:
            if child.has_error:
                stack.append(child)
    ranges.sort(key=lambda r: (r["start_byte"], r["end_byte"]))
    return ranges


def extract_node_name(node, source_bytes: bytes) -> str:
    name_node = node.child_by_field_name("name")
    if name_node is not None:
        return node_text(name_node, source_bytes)

    if node.type == "impl_item":
        type_node = node.child_by_field_name("type")
        trait_node = node.child_by_field_name("trait")
        if type_node is not None and trait_node is not None:
            return f"{node_text(trait_node, source_bytes)} for {node_text(type_node, source_bytes)}"
        if type_node is not None:
            return node_text(type_node, source_bytes)

    declarator = node.child_by_field_name("declarator")
    while declarator is not None:
        inner = declarator.child_by_field_name("declarator")
        if inner is None and declarator.type == "parenthesized_declarator":
            named = [child for child in declarator.children if child.is_named]
            inner = named[0] if named else None
        if inner is None:
            text = node_text(declarator, source_bytes).strip()
            if declarator.type not in ("operator_name", "qualified_identifier", "destructor_name"):
                if "operator" not in text:
                    text = text.split("(")[0].strip()
            return text or "<anonymous>"
        declarator = inner

    parent = node.parent
    if parent is not None and parent.type == "type_definition":
        alias = parent.child_by_field_name("declarator")
        if alias is not None:
            return node_text(alias, source_bytes)

    return "<anonymous>"


def is_component_node(node, allowed: set) -> bool:
    if node.type not in allowed:
        return False
    if node.type in NEEDS_BODY_NODES and node.child_by_field_name("body") is None:
        return False
    return True


def anchor_node(node):
    """Python decorators belong to the definition, so anchor on the decorated node."""
    parent = node.parent
    if parent is not None and parent.type == "decorated_definition":
        return parent
    return node


def resolve_scope_parents(components: list[dict]) -> None:
    """Link out-of-line C++ members (Foo::bar or ns::Foo::bar) to a class,
    struct or namespace in the same file when a single owner matches."""
    owners = [c for c in components if c["type"] in SCOPE_OWNER_NODES]
    if not owners:
        return
    owner_qualified = [(o, o["qualified_name"].replace(".", "::")) for o in owners]
    for comp in components:
        if comp["parent_id"] is not None or comp["scope"] is None:
            continue
        scope = comp["scope"]
        if "::" in scope:
            suffix = f"::{scope}"
            matches = [
                o for o, qn in owner_qualified
                if o["id"] != comp["id"] and (qn == scope or qn.endswith(suffix))
            ]
        else:
            matches = [o for o in owners if o["name"] == scope and o["id"] != comp["id"]]
        if len(matches) == 1:
            comp["parent_id"] = matches[0]["id"]
            comp["parent_link"] = "qualified-name-same-file"


def extract_components(
    tree,
    source_bytes: bytes,
    language: str,
    rel_path: str,
    top_level_only: bool = False,
    omit_raw_code: bool = False,
) -> list[dict]:
    """Collect every definition in document order. Nested definitions carry the
    ID of their lexical parent. With top_level_only, bodies of matched nodes are
    not searched, so nothing overlaps (namespaces and modules stay transparent)."""
    allowed = TARGET_NODES[language]
    components = []
    id_counts = {}
    stack = [(tree.root_node, None)]

    while stack:
        node, parent_index = stack.pop()
        child_parent_index = parent_index
        descend = True

        if is_component_node(node, allowed):
            anchor = anchor_node(node)
            name = extract_node_name(node, source_bytes)
            parent = components[parent_index] if parent_index is not None else None
            qualified = f"{parent['qualified_name']}.{name}" if parent else name

            base_id = f"{rel_path}::{node.type}::{qualified}"
            seen = id_counts.get(base_id, 0)
            id_counts[base_id] = seen + 1
            component_id = base_id if seen == 0 else f"{base_id}#{seen + 1}"

            scope = None
            if language == "cpp" and node.type == "function_definition" and "::" in name:
                scope = name.rsplit("::", 1)[0]

            raw = source_bytes[anchor.start_byte:anchor.end_byte]
            components.append({
                "id": component_id,
                "name": name,
                "qualified_name": qualified,
                "scope": scope,
                "parent_id": parent["id"] if parent else None,
                "parent_link": "lexical" if parent else None,
                "type": node.type,
                "language": language,
                "file_path": rel_path,
                "start_line": anchor.start_point[0] + 1,
                "end_line": anchor.end_point[0] + 1,
                "start_byte": anchor.start_byte,
                "end_byte": anchor.end_byte,
                "sha256": sha256_hex(raw),
                "tainted": False,
                "raw_code": None if omit_raw_code else raw.decode("utf-8", errors="replace"),
            })
            child_parent_index = len(components) - 1
            if top_level_only and node.type not in TRANSPARENT_NODES:
                descend = False

        if descend:
            for child in reversed(node.children):
                stack.append((child, child_parent_index))

    resolve_scope_parents(components)
    return components


def mark_tainted(components: list[dict], error_ranges: list[dict]) -> None:
    """Mark components overlapping any ERROR or MISSING region as tainted.
    Zero-width MISSING nodes sitting on a component boundary count as overlapping."""
    if not components or not error_ranges:
        return
    # Outermost error regions are non-overlapping and sorted by (start_byte, end_byte).
    err_ends = [r["end_byte"] for r in error_ranges]
    n_err = len(error_ranges)
    for comp in components:
        cs = comp["start_byte"]
        ce = comp["end_byte"]
        idx = bisect_left(err_ends, cs)
        tainted = False
        while idx < n_err:
            region = error_ranges[idx]
            rs = region["start_byte"]
            re_ = region["end_byte"]
            if rs > ce:
                break
            if rs == re_:
                if cs <= rs <= ce:
                    tainted = True
                    break
            elif cs < re_ and rs < ce:
                tainted = True
                break
            idx += 1
        comp["tainted"] = tainted


def detect_ctags() -> dict:
    path = shutil.which("ctags") or shutil.which("universal-ctags")
    if path is None:
        return {"available": False, "path": None, "version": None, "reason": "ctags not found on PATH"}
    try:
        result = subprocess.run(
            [path, "--version"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=SUBPROCESS_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "path": path, "version": None, "reason": f"{type(exc).__name__}: {exc}"}
    first_line = result.stdout.strip().splitlines()[0] if result.stdout.strip() else ""
    if "Universal Ctags" not in first_line:
        return {
            "available": False,
            "path": path,
            "version": first_line or None,
            "reason": "installed ctags is not Universal Ctags (JSON output needed)",
        }
    return {"available": True, "path": path, "version": first_line, "reason": None}


def _normalize_ctags_path(raw_path: str) -> str:
    norm = raw_path.replace("\\", "/")
    if norm.startswith("./"):
        norm = norm[2:]
    return norm


def ctags_single_file_counts(ctags_info: dict, root_path: Path, rel_path: str, language: str):
    """Run Universal Ctags on one file. Returns (kind_counts, error)."""
    command = [
        ctags_info["path"],
        "--output-format=json",
        "--fields=+n",
        "--sort=no",
        f"--language-force={CTAGS_LANGUAGE_NAMES[language]}",
        "-o",
        "-",
        "--",
        rel_path,
    ]
    try:
        result = subprocess.run(
            command,
            cwd=str(root_path),
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=SUBPROCESS_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if result.returncode != 0:
        return None, f"ctags exited {result.returncode}: {result.stderr.strip()}"
    counts = {}
    for line in result.stdout.splitlines():
        if not line:
            continue
        try:
            tag = json.loads(line)
        except json.JSONDecodeError as exc:
            return None, f"unreadable ctags output: {exc}"
        if tag.get("_type") == "tag":
            kind = tag.get("kind", "")
            counts[kind] = counts.get(kind, 0) + 1
    return counts, None


def ctags_batch_kind_counts(
    ctags_info: dict,
    root_path: Path,
    rel_paths: list[str],
    language: str,
) -> dict[str, tuple[dict | None, str | None]]:
    """Run Universal Ctags over a batch of same-language files via stdin (-L -).
    If a batch fails or times out, bisects down to isolate individual bad files."""
    if not rel_paths:
        return {}

    results: dict[str, tuple[dict | None, str | None]] = {}
    batchable = []
    for rel in rel_paths:
        if "\n" in rel or "\r" in rel:
            results[rel] = ctags_single_file_counts(ctags_info, root_path, rel, language)
        else:
            batchable.append(rel)

    if not batchable:
        return results

    if len(batchable) == 1:
        rel = batchable[0]
        results[rel] = ctags_single_file_counts(ctags_info, root_path, rel, language)
        return results

    command = [
        ctags_info["path"],
        "--output-format=json",
        "--fields=+n",
        "--sort=no",
        f"--language-force={CTAGS_LANGUAGE_NAMES[language]}",
        "-L",
        "-",
        "-o",
        "-",
    ]
    timeout = min(max(SUBPROCESS_TIMEOUT_SECONDS, len(batchable) * 2), 180)
    try:
        proc = subprocess.run(
            command,
            cwd=str(root_path),
            input="\n".join(batchable) + "\n",
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired):
        mid = len(batchable) // 2
        results.update(ctags_batch_kind_counts(ctags_info, root_path, batchable[:mid], language))
        results.update(ctags_batch_kind_counts(ctags_info, root_path, batchable[mid:], language))
        return results

    if proc.returncode != 0:
        mid = len(batchable) // 2
        results.update(ctags_batch_kind_counts(ctags_info, root_path, batchable[:mid], language))
        results.update(ctags_batch_kind_counts(ctags_info, root_path, batchable[mid:], language))
        return results

    per_file: dict[str, dict[str, int]] = {rel: {} for rel in batchable}
    for line in proc.stdout.splitlines():
        if not line:
            continue
        try:
            tag = json.loads(line)
        except json.JSONDecodeError:
            mid = len(batchable) // 2
            results.update(ctags_batch_kind_counts(ctags_info, root_path, batchable[:mid], language))
            results.update(ctags_batch_kind_counts(ctags_info, root_path, batchable[mid:], language))
            return results
        if tag.get("_type") == "tag":
            raw_p = tag.get("path", "")
            norm_p = _normalize_ctags_path(raw_p)
            bucket = per_file.get(norm_p)
            if bucket is None:
                bucket = per_file.get(raw_p)
            if bucket is not None:
                kind = tag.get("kind", "")
                bucket[kind] = bucket.get(kind, 0) + 1

    for rel in batchable:
        results[rel] = (per_file[rel], None)
    return results


def build_group_result(name: str, reference: int, found: int) -> dict:
    """direction tells you how to read a disagreement: "tree_sitter_lower" means
    the reference tool saw more than we extracted (a possible miss, investigate);
    "tree_sitter_higher" usually means the reference tool under-reports."""
    direction = None
    if found < reference:
        direction = "tree_sitter_lower"
    elif found > reference:
        direction = "tree_sitter_higher"
    return {
        "group": name,
        "reference": reference,
        "tree_sitter": found,
        "match": reference == found,
        "direction": direction,
    }


def _count_python_ast(module: ast.AST, top_level_only: bool) -> tuple[int, int]:
    """Iterative Python AST definition counter matching extract_components semantics."""
    functions = 0
    classes = 0
    stack = [module]
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions += 1
            if top_level_only:
                continue
        elif isinstance(node, ast.ClassDef):
            classes += 1
            if top_level_only:
                continue
        stack.extend(ast.iter_child_nodes(node))
    return functions, classes


def crosscheck_python_bytes(source_bytes: bytes, type_counts: dict[str, int], top_level_only: bool) -> dict:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            module = ast.parse(source_bytes)
    except (SyntaxError, ValueError, RecursionError) as exc:
        return {"method": "ast", "status": "error", "detail": f"{type(exc).__name__}: {exc}", "groups": []}
    functions, classes = _count_python_ast(module, top_level_only)
    groups = [
        build_group_result("functions", functions, type_counts.get("function_definition", 0)),
        build_group_result("classes", classes, type_counts.get("class_definition", 0)),
    ]
    status = "match" if all(g["match"] for g in groups) else "mismatch"
    return {"method": "ast", "status": status, "detail": None, "groups": groups}


def build_ctags_crosscheck_result(
    language: str,
    type_counts: dict[str, int],
    ctags_counts: dict[str, int] | None,
    error: str | None,
) -> dict:
    if error is not None:
        return {"method": "ctags", "status": "error", "detail": error, "groups": []}
    counts = ctags_counts or {}
    groups = []
    for name, kinds, node_types in CROSSCHECK_GROUPS[language]:
        reference = sum(counts.get(kind, 0) for kind in kinds)
        found = sum(type_counts.get(nt, 0) for nt in node_types)
        groups.append(build_group_result(name, reference, found))
    status = "match" if all(g["match"] for g in groups) else "mismatch"
    return {"method": "ctags", "status": status, "detail": None, "groups": groups}


def new_file_record(candidate: dict) -> dict:
    return {
        "file_path": candidate["file_path"],
        "language": candidate["language"],
        "parsed_as": None,
        "detected_by": candidate["detected_by"],
        "status": None,
        "reason": None,
        "size_bytes": None,
        "sha256": None,
        "non_utf8": False,
        "error_range_count": 0,
        "error_ranges": [],
        "component_count": 0,
        "crosscheck": None,
    }


def _process_file_core(
    candidate: dict,
    top_level_only: bool,
    max_bytes: int,
    crosscheck: bool,
    omit_raw_code: bool,
) -> tuple[dict, list[dict], dict[str, int]]:
    """Parse one candidate file and run Python AST cross-check if applicable.
    Non-Python ctags cross-checks are deferred so they can be batched."""
    record = new_file_record(candidate)
    path = Path(candidate["abs"])

    if path.is_symlink():
        record["status"] = "skipped"
        record["reason"] = "symlink not followed"
        return record, [], {}

    try:
        size = path.stat().st_size
        record["size_bytes"] = size
        if size > max_bytes:
            record["status"] = "skipped"
            record["reason"] = f"larger than max-bytes ({max_bytes})"
            return record, [], {}
        source_bytes = path.read_bytes()
    except OSError as exc:
        record["status"] = "failed"
        record["reason"] = f"{type(exc).__name__}: {exc}"
        return record, [], {}

    record["sha256"] = sha256_hex(source_bytes)
    record["non_utf8"] = not is_valid_utf8(source_bytes)
    if b"\x00" in source_bytes[:BINARY_SNIFF_BYTES]:
        record["status"] = "skipped"
        record["reason"] = "binary content (NUL byte)"
        return record, [], {}

    try:
        tree, used_language = parse_with_fallback(source_bytes, candidate["language"], path.suffix)
        error_ranges = collect_error_ranges(tree.root_node) if tree.root_node.has_error else []
        components = extract_components(
            tree,
            source_bytes,
            used_language,
            candidate["file_path"],
            top_level_only=top_level_only,
            omit_raw_code=omit_raw_code,
        )
        mark_tainted(components, error_ranges)
    except Exception as exc:  # any parser or extraction failure is recorded, never fatal
        record["status"] = "failed"
        record["reason"] = f"{type(exc).__name__}: {exc}"
        return record, [], {}

    type_counts: dict[str, int] = {}
    for comp in components:
        ctype = comp["type"]
        type_counts[ctype] = type_counts.get(ctype, 0) + 1

    record["parsed_as"] = used_language
    record["status"] = "partial" if error_ranges else "parsed"
    if error_ranges:
        record["reason"] = f"{len(error_ranges)} syntax error region(s); components overlapping them are tainted"
    record["error_range_count"] = len(error_ranges)
    record["error_ranges"] = error_ranges[:MAX_REPORTED_ERROR_RANGES]
    record["component_count"] = len(components)

    if crosscheck and used_language == "python":
        record["crosscheck"] = crosscheck_python_bytes(source_bytes, type_counts, top_level_only)

    return record, components, type_counts


def _worker_process_chunk(task: tuple) -> list[tuple[dict, list[dict], dict[str, int]]]:
    chunk, top_level_only, max_bytes, crosscheck, omit_raw_code = task
    return [
        _process_file_core(cand, top_level_only, max_bytes, crosscheck, omit_raw_code)
        for cand in chunk
    ]


def git_info(root_path: Path) -> dict:
    try:
        head = subprocess.run(
            ["git", "-C", str(root_path), "rev-parse", "HEAD"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=SUBPROCESS_TIMEOUT_SECONDS,
        )
        if head.returncode != 0:
            return {"commit": None, "dirty": None, "reason": head.stderr.strip() or "not a git repository"}
        status = subprocess.run(
            ["git", "-C", str(root_path), "status", "--porcelain", "--", "."],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=SUBPROCESS_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"commit": None, "dirty": None, "reason": f"{type(exc).__name__}: {exc}"}
    dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    return {"commit": head.stdout.strip(), "dirty": dirty, "reason": None}


def package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "unknown"


def build_meta(
    root_path: Path,
    top_level_only: bool,
    max_bytes: int,
    omit_raw_code: bool,
    ignored_dirs: set[str] | frozenset[str],
    ctags_info: dict,
) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "root_name": root_path.name,
        "git": git_info(root_path),
        "tool_versions": {
            "python": platform.python_version(),
            "tree-sitter": package_version("tree-sitter"),
            "tree-sitter-language-pack": package_version("tree-sitter-language-pack"),
            "ctags": ctags_info["version"],
        },
        "config": {
            "top_level_only": top_level_only,
            "max_bytes": max_bytes,
            "omit_raw_code": omit_raw_code,
            "ignored_dirs": sorted(ignored_dirs),
        },
    }


class _MemorySink:
    """In-memory sink for JSON inventories."""

    def __init__(self) -> None:
        self.files: list[dict] = []
        self.files_by_path: dict[str, dict] = {}
        self.components: list[dict] = []

    def write_file(self, record: dict, components: list[dict]) -> None:
        self.files.append(record)
        self.files_by_path[record["file_path"]] = record
        self.components.extend(components)

    def update_crosschecks(self, updates: list[tuple[str, dict]]) -> None:
        for file_path, check in updates:
            self.files_by_path[file_path]["crosscheck"] = check

    def finalize(self, meta: dict, coverage_report: dict) -> dict:
        return {
            "meta": meta,
            "coverage_report": coverage_report,
            "files": self.files,
            "components": self.components,
        }

    def abort(self) -> None:
        pass


class _SQLiteSink:
    """Streaming, bounded-memory, atomic SQLite sink for large repositories."""

    def __init__(self, output_path: Path) -> None:
        self.output_path = output_path.resolve()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=self.output_path.parent,
            prefix=self.output_path.name + ".",
            suffix=".tmp",
        )
        os.close(fd)
        self.tmp_path = Path(tmp_name)
        self.conn = sqlite3.connect(str(self.tmp_path))
        self.conn.execute("PRAGMA journal_mode = OFF")
        self.conn.execute("PRAGMA synchronous = OFF")
        self.conn.execute("PRAGMA temp_store = MEMORY")
        self.conn.execute("PRAGMA cache_size = -65536")
        self._create_schema()
        self._pending_files: list[tuple] = []
        self._pending_components: list[tuple] = []

    def _create_schema(self) -> None:
        self.conn.executescript("""
            CREATE TABLE meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE files (
                file_path TEXT PRIMARY KEY,
                language TEXT NOT NULL,
                parsed_as TEXT,
                detected_by TEXT NOT NULL,
                status TEXT NOT NULL,
                reason TEXT,
                size_bytes INTEGER,
                sha256 TEXT,
                non_utf8 INTEGER NOT NULL,
                error_range_count INTEGER NOT NULL,
                error_ranges_json TEXT NOT NULL,
                component_count INTEGER NOT NULL,
                crosscheck_json TEXT
            );
            CREATE TABLE components (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                id TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                qualified_name TEXT NOT NULL,
                scope TEXT,
                parent_id TEXT,
                parent_link TEXT,
                type TEXT NOT NULL,
                language TEXT NOT NULL,
                file_path TEXT NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                start_byte INTEGER NOT NULL,
                end_byte INTEGER NOT NULL,
                sha256 TEXT NOT NULL,
                tainted INTEGER NOT NULL,
                raw_code TEXT
            );
        """)

    def write_file(self, record: dict, components: list[dict]) -> None:
        self._pending_files.append((
            record["file_path"],
            record["language"],
            record["parsed_as"],
            record["detected_by"],
            record["status"],
            record["reason"],
            record["size_bytes"],
            record["sha256"],
            1 if record["non_utf8"] else 0,
            record["error_range_count"],
            json.dumps(record["error_ranges"], separators=(",", ":")),
            record["component_count"],
            None if record["crosscheck"] is None else json.dumps(record["crosscheck"], separators=(",", ":")),
        ))
        for c in components:
            self._pending_components.append((
                c["id"],
                c["name"],
                c["qualified_name"],
                c["scope"],
                c["parent_id"],
                c["parent_link"],
                c["type"],
                c["language"],
                c["file_path"],
                c["start_line"],
                c["end_line"],
                c["start_byte"],
                c["end_byte"],
                c["sha256"],
                1 if c["tainted"] else 0,
                c["raw_code"],
            ))
        if len(self._pending_files) >= 256 or len(self._pending_components) >= 4096:
            self.flush()

    def flush(self) -> None:
        if not self._pending_files and not self._pending_components:
            return
        with self.conn:
            if self._pending_files:
                self.conn.executemany(
                    "INSERT INTO files VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    self._pending_files,
                )
                self._pending_files.clear()
            if self._pending_components:
                self.conn.executemany(
                    """INSERT INTO components (
                        id, name, qualified_name, scope, parent_id, parent_link,
                        type, language, file_path, start_line, end_line,
                        start_byte, end_byte, sha256, tainted, raw_code
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    self._pending_components,
                )
                self._pending_components.clear()

    def update_crosschecks(self, updates: list[tuple[str, dict]]) -> None:
        self.flush()
        if not updates:
            return
        with self.conn:
            self.conn.executemany(
                "UPDATE files SET crosscheck_json = ? WHERE file_path = ?",
                [(json.dumps(check, separators=(",", ":")), fp) for fp, check in updates],
            )

    def finalize(self, meta: dict, coverage_report: dict) -> dict:
        self.flush()
        with self.conn:
            self.conn.executemany(
                "INSERT INTO meta (key, value) VALUES (?, ?)",
                [
                    ("meta", json.dumps(meta, separators=(",", ":"))),
                    ("coverage_report", json.dumps(coverage_report, separators=(",", ":"))),
                ],
            )
            self.conn.executescript("""
                CREATE INDEX idx_files_status ON files(status);
                CREATE INDEX idx_components_file_path ON components(file_path);
                CREATE INDEX idx_components_sha256 ON components(sha256);
                CREATE INDEX idx_components_parent_id ON components(parent_id);
                CREATE INDEX idx_components_name ON components(name);
                CREATE INDEX idx_components_lang_type ON components(language, type);
                CREATE INDEX idx_components_tainted ON components(tainted) WHERE tainted = 1;
            """)
        self.conn.execute("PRAGMA journal_mode = DELETE")
        self.conn.close()
        with open(self.tmp_path, "r+b") as handle:
            os.fsync(handle.fileno())
        os.replace(self.tmp_path, self.output_path)
        return {"meta": meta, "coverage_report": coverage_report}

    def abort(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass
        if self.tmp_path.exists():
            try:
                os.unlink(self.tmp_path)
            except OSError:
                pass


def _record_crosscheck_stats(summary: dict, file_path: str, check: dict) -> None:
    summary["files_checked"] += 1
    summary[check["status"]] += 1
    if check["status"] == "mismatch":
        summary["mismatched_files"].append(file_path)
        if any(g["direction"] == "tree_sitter_lower" for g in check["groups"]):
            summary["possible_misses"].append(file_path)


def _run_batched_ctags(
    ctags_info: dict,
    root_path: Path,
    pending_ctags: list[tuple[str, str, dict[str, int]]],
    top_level_only: bool,
    workers: int,
    batch_size: int,
    progress: bool,
) -> list[tuple[str, dict]]:
    """Run Universal Ctags in parallel batches grouped by language.
    Returns list of (file_path, crosscheck_dict) in original order."""
    if not pending_ctags:
        return []

    if top_level_only:
        reason = "ctags cross-check skipped in --top-level-only mode (ctags counts nested definitions)"
        return [
            (fp, {"method": "ctags", "status": "unavailable", "detail": reason, "groups": []})
            for fp, _, _ in pending_ctags
        ]

    if not ctags_info["available"]:
        reason = ctags_info["reason"]
        return [
            (fp, {"method": "ctags", "status": "unavailable", "detail": reason, "groups": []})
            for fp, _, _ in pending_ctags
        ]

    by_lang: dict[str, list[str]] = {}
    for fp, lang, _ in pending_ctags:
        by_lang.setdefault(lang, []).append(fp)

    batches: list[tuple[str, list[str]]] = []
    for lang, paths in by_lang.items():
        for i in range(0, len(paths), batch_size):
            batches.append((lang, paths[i:i + batch_size]))

    raw_results: dict[str, tuple[dict | None, str | None]] = {}
    done_files = 0
    total_files = len(pending_ctags)

    if workers <= 1 or len(batches) == 1:
        for lang, batch_paths in batches:
            raw_results.update(ctags_batch_kind_counts(ctags_info, root_path, batch_paths, lang))
            done_files += len(batch_paths)
            if progress:
                print(f"\r[ctags] {done_files}/{total_files} files", end="", file=sys.stderr, flush=True)
    else:
        max_threads = min(workers, len(batches))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_threads) as pool:
            future_map = {
                pool.submit(ctags_batch_kind_counts, ctags_info, root_path, batch_paths, lang): len(batch_paths)
                for lang, batch_paths in batches
            }
            for future in concurrent.futures.as_completed(future_map):
                raw_results.update(future.result())
                done_files += future_map[future]
                if progress:
                    print(f"\r[ctags] {done_files}/{total_files} files", end="", file=sys.stderr, flush=True)

    if progress:
        print("", file=sys.stderr)

    updates = []
    for fp, lang, type_counts in pending_ctags:
        counts, error = raw_results[fp]
        updates.append((fp, build_ctags_crosscheck_result(lang, type_counts, counts, error)))
    return updates


def _execute_pipeline(
    root_dir: str,
    sink,
    top_level_only: bool = False,
    max_bytes: int = DEFAULT_MAX_BYTES,
    crosscheck: bool = True,
    omit_raw_code: bool = False,
    ignored_dirs: set[str] | frozenset[str] = IGNORED_DIRS,
    workers: int = DEFAULT_WORKERS,
    ctags_batch_size: int = DEFAULT_CTAGS_BATCH_SIZE,
    progress: bool = False,
) -> dict:
    root_path = Path(root_dir).resolve()
    if not root_path.is_dir():
        raise NotADirectoryError(f"target is not an existing directory: {root_dir}")

    try:
        candidates, out_of_scope = discover_files(str(root_path), ignored_dirs=ignored_dirs)
        if crosscheck and not top_level_only:
            ctags_info = detect_ctags()
        elif crosscheck and top_level_only:
            ctags_info = {
                "available": False,
                "path": None,
                "version": None,
                "reason": "skipped in --top-level-only mode (ctags counts nested definitions)",
            }
        else:
            ctags_info = {
                "available": False,
                "path": None,
                "version": None,
                "reason": "cross-check disabled",
            }

        files_by_status = {"parsed": 0, "partial": 0, "failed": 0, "skipped": 0}
        components_by_language = {lang: 0 for lang in LANGUAGES}
        components_total = 0
        components_tainted = 0
        problem_files = []
        pending_ctags: list[tuple[str, str, dict[str, int]]] = []
        total_candidates = len(candidates)
        processed_files = 0

        crosscheck_summary = {
            "enabled": crosscheck,
            "ctags_available": ctags_info["available"],
            "ctags_reason": ctags_info["reason"],
            "files_checked": 0,
            "match": 0,
            "mismatch": 0,
            "error": 0,
            "unavailable": 0,
            "mismatched_files": [],
            "possible_misses": [],
        }

        def ingest_chunk(results: list[tuple[dict, list[dict], dict[str, int]]]) -> None:
            nonlocal components_total, components_tainted, processed_files
            for record, components, type_counts in results:
                sink.write_file(record, components)
                processed_files += 1
                files_by_status[record["status"]] += 1
                if record["status"] != "parsed":
                    problem_files.append({
                        "file_path": record["file_path"],
                        "status": record["status"],
                        "reason": record["reason"],
                    })
                for comp in components:
                    components_total += 1
                    components_by_language[comp["language"]] += 1
                    if comp["tainted"]:
                        components_tainted += 1
                if crosscheck and record["status"] in ("parsed", "partial"):
                    if record["parsed_as"] == "python":
                        _record_crosscheck_stats(crosscheck_summary, record["file_path"], record["crosscheck"])
                    else:
                        pending_ctags.append((record["file_path"], record["parsed_as"], type_counts))
            if progress and total_candidates:
                print(f"\r[parse] {processed_files}/{total_candidates} files", end="", file=sys.stderr, flush=True)

        chunks = [
            (candidates[i:i + WORKER_CHUNK_SIZE], top_level_only, max_bytes, crosscheck, omit_raw_code)
            for i in range(0, total_candidates, WORKER_CHUNK_SIZE)
        ]

        if workers <= 1 or len(chunks) <= 1:
            for task in chunks:
                ingest_chunk(_worker_process_chunk(task))
        else:
            max_procs = min(workers, len(chunks))
            with concurrent.futures.ProcessPoolExecutor(max_workers=max_procs) as pool:
                # executor.map yields chunks strictly in deterministic input order
                for chunk_results in pool.map(_worker_process_chunk, chunks):
                    ingest_chunk(chunk_results)

        if progress and total_candidates:
            print("", file=sys.stderr)

        if crosscheck and pending_ctags:
            ctags_updates = _run_batched_ctags(
                ctags_info=ctags_info,
                root_path=root_path,
                pending_ctags=pending_ctags,
                top_level_only=top_level_only,
                workers=workers,
                batch_size=ctags_batch_size,
                progress=progress,
            )
            sink.update_crosschecks(ctags_updates)
            for fp, check in ctags_updates:
                _record_crosscheck_stats(crosscheck_summary, fp, check)

        if processed_files != total_candidates or processed_files != sum(files_by_status.values()):
            raise RuntimeError("file accounting broken: a discovered file has no record")

        meta = build_meta(root_path, top_level_only, max_bytes, omit_raw_code, ignored_dirs, ctags_info)
        coverage_report = {
            "total_files_in_scope": processed_files,
            "files_by_status": files_by_status,
            "problem_files": problem_files,
            "components_total": components_total,
            "components_by_language": components_by_language,
            "components_tainted": components_tainted,
            "out_of_scope": out_of_scope,
            "crosscheck": crosscheck_summary,
        }
        return sink.finalize(meta, coverage_report)
    except BaseException:
        sink.abort()
        raise


def build_inventory(
    root_dir: str,
    top_level_only: bool = False,
    max_bytes: int = DEFAULT_MAX_BYTES,
    crosscheck: bool = True,
    omit_raw_code: bool = False,
    ignored_dirs: set[str] | frozenset[str] = IGNORED_DIRS,
    workers: int = DEFAULT_WORKERS,
    ctags_batch_size: int = DEFAULT_CTAGS_BATCH_SIZE,
    progress: bool = False,
) -> dict:
    """Build an in-memory inventory dict (suitable for JSON output or small/medium repos)."""
    sink = _MemorySink()
    return _execute_pipeline(
        root_dir=root_dir,
        sink=sink,
        top_level_only=top_level_only,
        max_bytes=max_bytes,
        crosscheck=crosscheck,
        omit_raw_code=omit_raw_code,
        ignored_dirs=ignored_dirs,
        workers=workers,
        ctags_batch_size=ctags_batch_size,
        progress=progress,
    )


def build_inventory_sqlite(
    root_dir: str,
    output_path: str | Path,
    top_level_only: bool = False,
    max_bytes: int = DEFAULT_MAX_BYTES,
    crosscheck: bool = True,
    omit_raw_code: bool = False,
    ignored_dirs: set[str] | frozenset[str] = IGNORED_DIRS,
    workers: int = DEFAULT_WORKERS,
    ctags_batch_size: int = DEFAULT_CTAGS_BATCH_SIZE,
    progress: bool = False,
) -> dict:
    """Stream an inventory directly into an indexed SQLite database (bounded RAM)."""
    sink = _SQLiteSink(Path(output_path))
    return _execute_pipeline(
        root_dir=root_dir,
        sink=sink,
        top_level_only=top_level_only,
        max_bytes=max_bytes,
        crosscheck=crosscheck,
        omit_raw_code=omit_raw_code,
        ignored_dirs=ignored_dirs,
        workers=workers,
        ctags_batch_size=ctags_batch_size,
        progress=progress,
    )


def is_sqlite_file(path: Path) -> bool:
    try:
        with open(path, "rb") as handle:
            return handle.read(len(SQLITE_MAGIC)) == SQLITE_MAGIC
    except OSError:
        return False


def _verify_single_file_disk(
    root_path: Path,
    file_path: str,
    recorded_sha256: str | None,
    recorded_count: int,
    comps: list[dict],
    omit_raw_code: bool,
) -> list[str]:
    problems = []
    if recorded_count != len(comps):
        problems.append(f"{file_path}: component_count {recorded_count} != {len(comps)} listed")
    if recorded_sha256 is None:
        return problems
    try:
        data = (root_path / file_path).read_bytes()
    except OSError as exc:
        problems.append(f"{file_path}: cannot re-read ({exc})")
        return problems
    if sha256_hex(data) != recorded_sha256:
        problems.append(f"{file_path}: file changed since extraction (hash differs)")
        return problems
    data_len = len(data)
    for comp in comps:
        sb = comp["start_byte"]
        eb = comp["end_byte"]
        if not (0 <= sb <= eb <= data_len):
            problems.append(f"{comp['id']}: byte range [{sb}, {eb}] out of bounds (file len {data_len})")
            continue
        piece = data[sb:eb]
        if sha256_hex(piece) != comp["sha256"]:
            problems.append(f"{comp['id']}: byte range hash differs")
        if data.count(b"\n", 0, sb) + 1 != comp["start_line"]:
            problems.append(f"{comp['id']}: start_line does not match byte offset")
        if data.count(b"\n", 0, eb) + 1 != comp["end_line"]:
            problems.append(f"{comp['id']}: end_line does not match byte offset")
        if comp["raw_code"] is not None:
            if piece.decode("utf-8", errors="replace") != comp["raw_code"]:
                problems.append(f"{comp['id']}: raw_code differs from source")
        elif not omit_raw_code:
            problems.append(f"{comp['id']}: raw_code is null even though omit_raw_code is false")
    return problems


def _verify_dict_inventory(inventory: dict, root_path: Path, workers: int) -> list[str]:
    problems = []
    config = inventory.get("meta", {}).get("config", {})
    ignored_dirs = set(config.get("ignored_dirs", IGNORED_DIRS))
    omit_raw_code = bool(config.get("omit_raw_code", False))

    candidates, _ = discover_files(str(root_path), ignored_dirs=ignored_dirs)
    on_disk = {c["file_path"] for c in candidates}
    recorded = {f["file_path"] for f in inventory["files"]}
    for missing in sorted(recorded - on_disk):
        problems.append(f"file in inventory but not in scope on disk now: {missing}")
    for added in sorted(on_disk - recorded):
        problems.append(f"file in scope on disk but not in inventory: {added}")

    components_by_file: dict[str, list[dict]] = {}
    for comp in inventory["components"]:
        components_by_file.setdefault(comp["file_path"], []).append(comp)

    ids = [c["id"] for c in inventory["components"]]
    id_set = set(ids)
    if len(ids) != len(id_set):
        problems.append("duplicate component IDs")
    for comp in inventory["components"]:
        if comp["parent_id"] is not None and comp["parent_id"] not in id_set:
            problems.append(f"{comp['id']}: parent_id {comp['parent_id']} does not exist")
        if comp["file_path"] not in recorded:
            problems.append(f"{comp['id']}: file_path not in files list")

    tasks = [
        (
            root_path,
            rec["file_path"],
            rec["sha256"],
            rec["component_count"],
            components_by_file.get(rec["file_path"], []),
            omit_raw_code,
        )
        for rec in inventory["files"]
    ]
    if workers <= 1 or len(tasks) <= 16:
        for t in tasks:
            problems.extend(_verify_single_file_disk(*t))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for file_problems in pool.map(lambda args: _verify_single_file_disk(*args), tasks):
                problems.extend(file_problems)

    report = inventory["coverage_report"]
    if sum(report["files_by_status"].values()) != len(inventory["files"]):
        problems.append("files_by_status does not add up to the files list")
    if sum(report["components_by_language"].values()) != len(inventory["components"]):
        problems.append("components_by_language does not add up to the components list")
    return problems


def _verify_sqlite_inventory(db_path: Path, root_path: Path, workers: int) -> list[str]:
    """Bounded-memory SQLite verification using SQL integrity checks + batched disk verification."""
    problems = []
    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        meta_rows = dict(conn.execute("SELECT key, value FROM meta").fetchall())
        meta = json.loads(meta_rows["meta"])
        report = json.loads(meta_rows["coverage_report"])
        config = meta.get("config", {})
        ignored_dirs = set(config.get("ignored_dirs", IGNORED_DIRS))
        omit_raw_code = bool(config.get("omit_raw_code", False))

        candidates, _ = discover_files(str(root_path), ignored_dirs=ignored_dirs)
        on_disk = {c["file_path"] for c in candidates}
        recorded = {row[0] for row in conn.execute("SELECT file_path FROM files")}
        for missing in sorted(recorded - on_disk):
            problems.append(f"file in inventory but not in scope on disk now: {missing}")
        for added in sorted(on_disk - recorded):
            problems.append(f"file in scope on disk but not in inventory: {added}")

        for comp_id, parent_id in conn.execute(
            """SELECT c.id, c.parent_id FROM components c
               LEFT JOIN components p ON c.parent_id = p.id
               WHERE c.parent_id IS NOT NULL AND p.id IS NULL"""
        ):
            problems.append(f"{comp_id}: parent_id {parent_id} does not exist")

        for (comp_id,) in conn.execute(
            """SELECT c.id FROM components c
               LEFT JOIN files f ON c.file_path = f.file_path
               WHERE f.file_path IS NULL"""
        ):
            problems.append(f"{comp_id}: file_path not in files list")

        file_total = conn.execute("SELECT COUNT(*) FROM files").fetchone()[0]
        comp_total = conn.execute("SELECT COUNT(*) FROM components").fetchone()[0]
        if sum(report["files_by_status"].values()) != file_total:
            problems.append("files_by_status does not add up to the files table")
        if sum(report["components_by_language"].values()) != comp_total:
            problems.append("components_by_language does not add up to the components table")

        # Stream files in bounded batches so RAM stays flat even on 100k+ file DBs.
        file_cursor = conn.execute(
            "SELECT file_path, sha256, component_count FROM files ORDER BY file_path"
        )
        comp_stmt = """
            SELECT id, start_byte, end_byte, start_line, end_line, sha256, raw_code
            FROM components WHERE file_path = ? ORDER BY seq
        """
        batch_limit = 256
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
        try:
            while True:
                file_batch = file_cursor.fetchmany(batch_limit)
                if not file_batch:
                    break
                tasks = []
                for fp, fsha, fcnt in file_batch:
                    comps = [
                        {
                            "id": r[0],
                            "start_byte": r[1],
                            "end_byte": r[2],
                            "start_line": r[3],
                            "end_line": r[4],
                            "sha256": r[5],
                            "raw_code": r[6],
                        }
                        for r in conn.execute(comp_stmt, (fp,))
                    ]
                    tasks.append((root_path, fp, fsha, fcnt, comps, omit_raw_code))
                if pool is None:
                    for t in tasks:
                        problems.extend(_verify_single_file_disk(*t))
                else:
                    for file_problems in pool.map(lambda args: _verify_single_file_disk(*args), tasks):
                        problems.extend(file_problems)
        finally:
            if pool is not None:
                pool.shutdown(wait=True)
    finally:
        conn.close()
    return problems


def verify_inventory(
    inventory_or_path: dict | str | Path,
    root_dir: str,
    workers: int = DEFAULT_WORKERS,
) -> list[str]:
    """Re-read the disk and return a list of problems (empty list = consistent).
    Accepts an in-memory inventory dict, a JSON file path, or a SQLite DB path."""
    root_path = Path(root_dir).resolve()
    if isinstance(inventory_or_path, dict):
        return _verify_dict_inventory(inventory_or_path, root_path, workers)
    inv_path = Path(inventory_or_path)
    if is_sqlite_file(inv_path):
        return _verify_sqlite_inventory(inv_path, root_path, workers)
    data = json.loads(inv_path.read_text(encoding="utf-8"))
    return _verify_dict_inventory(data, root_path, workers)


def write_json_atomic(data: dict, output_path: Path) -> None:
    """Write via a temp file in the same directory, then rename, so a crash
    cannot leave a half-written inventory."""
    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=output_path.parent, prefix=output_path.name + ".", suffix=".tmp", delete=False
    )
    try:
        with handle:
            json.dump(data, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(handle.name, output_path)
    except BaseException:
        os.unlink(handle.name)
        raise


def print_summary(summary_doc: dict, elapsed_seconds: float | None = None) -> None:
    report = summary_doc["coverage_report"]
    status = report["files_by_status"]
    timing = f" in {elapsed_seconds:.2f}s" if elapsed_seconds is not None else ""
    print(f"[Step 1-4] Files in scope: {report['total_files_in_scope']}{timing} | "
          f"parsed {status['parsed']} | partial {status['partial']} | "
          f"failed {status['failed']} | skipped {status['skipped']}")
    print(f"[Step 3]   Components: {report['components_total']} "
          f"({report['components_tainted']} tainted) by language: {report['components_by_language']}")
    scope = report["out_of_scope"]
    print(f"[Scope]    Ignored dirs: {len(scope['ignored_dirs'])} | "
          f"unmapped file types: {sum(scope['unmapped_extensions'].values())} files "
          f"across {len(scope['unmapped_extensions'])} extensions")
    check = report["crosscheck"]
    if not check["enabled"]:
        print("[Step 6]   Cross-check: disabled")
    else:
        ctags_note = "ctags ran (batched)" if check["ctags_available"] else f"ctags NOT used ({check['ctags_reason']})"
        print(f"[Step 6]   Cross-check: {check['match']} match | {check['mismatch']} mismatch | "
              f"{check['error']} error | {check['unavailable']} unavailable | {ctags_note}")
    for problem in report["problem_files"][:10]:
        print(f"           {problem['status']}: {problem['file_path']} - {problem['reason']}")
    for path in check["possible_misses"][:10]:
        print(f"           POSSIBLE MISS (reference tool saw more): {path}")
    only_higher = len(check["mismatched_files"]) - len(check["possible_misses"])
    if only_higher:
        print(f"           {only_higher} file(s) where tree-sitter found MORE than the reference tool")


def _resolve_output_format(output_path: Path, explicit_format: str) -> str:
    if explicit_format != "auto":
        return explicit_format
    if output_path.suffix.lower() in SQLITE_EXTENSIONS:
        return "sqlite"
    return "json"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a verified, large-scale function/class inventory of a repository."
    )
    parser.add_argument("target", help="path to the target repository")
    parser.add_argument(
        "-o", "--output", default="inventory.sqlite",
        help="output path (.sqlite/.db for streaming SQLite, .json for JSON; default: inventory.sqlite)",
    )
    parser.add_argument(
        "--format", choices=("auto", "sqlite", "json"), default="auto",
        help="output format (default: auto-detected from output extension)",
    )
    parser.add_argument(
        "--workers", type=int, default=DEFAULT_WORKERS,
        help=f"parallel worker count (default: {DEFAULT_WORKERS}; use 1 for single-process)",
    )
    parser.add_argument(
        "--ctags-batch-size", type=int, default=DEFAULT_CTAGS_BATCH_SIZE,
        help=f"files per Universal Ctags batch (default: {DEFAULT_CTAGS_BATCH_SIZE})",
    )
    parser.add_argument(
        "--top-level-only", action="store_true",
        help="do not emit nested items (e.g. methods inside a class) separately",
    )
    parser.add_argument(
        "--omit-raw-code", action="store_true",
        help="store NULL for raw_code to minimize disk/RAM usage (byte anchors and sha256 still verified)",
    )
    parser.add_argument(
        "--max-bytes", type=int, default=DEFAULT_MAX_BYTES,
        help="skip files larger than this many bytes",
    )
    parser.add_argument(
        "--ignore-dir", action="append", default=[], metavar="NAME",
        help="additional directory name to ignore (repeatable)",
    )
    parser.add_argument(
        "--include-dir", action="append", default=[], metavar="NAME",
        help="remove a directory name from the default ignore list (repeatable)",
    )
    parser.add_argument("--no-crosscheck", action="store_true", help="skip the independent ast/ctags count")
    parser.add_argument("--no-verify", action="store_true", help="skip automatic post-build disk verification")
    parser.add_argument("--progress", action="store_true", help="show live progress on stderr")
    parser.add_argument(
        "--strict", action="store_true",
        help="exit non-zero if any file is partial/failed or any cross-check disagrees",
    )
    parser.add_argument(
        "--verify", metavar="INVENTORY_PATH",
        help="do not extract; re-verify an existing SQLite or JSON inventory against the files on disk",
    )
    args = parser.parse_args()

    target = Path(args.target)
    if not target.is_dir():
        sys.exit(f"error: target is not an existing directory: {args.target}")
    if args.workers < 1:
        sys.exit("error: --workers must be >= 1")
    if args.ctags_batch_size < 1:
        sys.exit("error: --ctags-batch-size must be >= 1")

    if args.verify:
        if not Path(args.verify).is_file():
            sys.exit(f"error: inventory file not found: {args.verify}")
        t0 = time.monotonic()
        problems = verify_inventory(args.verify, args.target, workers=args.workers)
        elapsed = time.monotonic() - t0
        for problem in problems[:50]:
            print(f"VERIFY FAILED: {problem}")
        if len(problems) > 50:
            print(f"... and {len(problems) - 50} more problem(s)")
        print(f"[Step 7]   Verification ({elapsed:.2f}s): {'clean' if not problems else str(len(problems)) + ' problem(s)'}")
        sys.exit(0 if not problems else 2)

    output_path = Path(args.output)
    fmt = _resolve_output_format(output_path, args.format)
    ignored_dirs = resolve_ignored_dirs(args.ignore_dir, args.include_dir)
    show_progress = args.progress or sys.stderr.isatty()

    t0 = time.monotonic()
    if fmt == "sqlite":
        summary_doc = build_inventory_sqlite(
            args.target,
            output_path=output_path,
            top_level_only=args.top_level_only,
            max_bytes=args.max_bytes,
            crosscheck=not args.no_crosscheck,
            omit_raw_code=args.omit_raw_code,
            ignored_dirs=ignored_dirs,
            workers=args.workers,
            ctags_batch_size=args.ctags_batch_size,
            progress=show_progress,
        )
        elapsed = time.monotonic() - t0
        problems = [] if args.no_verify else verify_inventory(output_path, args.target, workers=args.workers)
    else:
        inventory = build_inventory(
            args.target,
            top_level_only=args.top_level_only,
            max_bytes=args.max_bytes,
            crosscheck=not args.no_crosscheck,
            omit_raw_code=args.omit_raw_code,
            ignored_dirs=ignored_dirs,
            workers=args.workers,
            ctags_batch_size=args.ctags_batch_size,
            progress=show_progress,
        )
        elapsed = time.monotonic() - t0
        problems = [] if args.no_verify else verify_inventory(inventory, args.target, workers=args.workers)
        write_json_atomic(inventory, output_path)
        summary_doc = inventory

    print_summary(summary_doc, elapsed_seconds=elapsed)
    if args.no_verify:
        print("[Step 7]   Verification against disk: skipped (--no-verify)")
    else:
        for problem in problems[:50]:
            print(f"VERIFY FAILED: {problem}")
        if len(problems) > 50:
            print(f"... and {len(problems) - 50} more problem(s)")
        print(f"[Step 7]   Verification against disk: {'clean' if not problems else str(len(problems)) + ' problem(s)'}")
    print(f"[Step 5]   Saved {fmt.upper()} inventory to {output_path.resolve()}")

    if problems:
        sys.exit(2)
    if args.strict:
        report = summary_doc["coverage_report"]
        status = report["files_by_status"]
        check = report["crosscheck"]
        if status["partial"] or status["failed"] or check["possible_misses"] or check["error"]:
            sys.exit(3)


if __name__ == "__main__":
    main()