import argparse
import json
import os
import re
import sqlite3
import time
import urllib.error
import urllib.request
from tree_sitter_language_pack import get_parser

CALL_NODES = {"call", "call_expression", "command"}
BRANCH_NODES = {
    "if_statement",
    "if_expression",
    "match_statement",
    "match_expression",
    "switch_statement",
    "case_statement",
}
LOOP_NODES = {
    "for_statement",
    "while_statement",
    "for_expression",
    "while_expression",
    "loop_expression",
}
RETURN_NODES = {"return_statement", "return_expression", "yield"}

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
DEFAULT_OPENROUTER_API_KEY = (
    __import__("os").environ.get("OPENROUTER_API_KEY", "")
)


# IMPLEMENTS: Step 1
def extract_static_facts(raw_code: str, language: str, base_start_line: int) -> dict:
    source_bytes = raw_code.encode("utf-8", errors="replace")
    parser = get_parser(language)
    tree = parser.parse(source_bytes)

    calls = set()
    branch_lines = []
    loop_lines = []
    return_lines = []

    stack = [tree.root_node]
    while stack:
        node = stack.pop()
        row_offset = node.start_point[0]
        line_no = base_start_line + row_offset

        if node.type in CALL_NODES:
            fn_node = node.child_by_field_name("function") or node.child_by_field_name("name")
            if fn_node is None and len(node.children) > 0:
                fn_node = node.children[0]
            if fn_node is not None:
                call_txt = (
                    source_bytes[fn_node.start_byte : fn_node.end_byte]
                    .decode("utf-8", errors="replace")
                    .strip()
                )
                if call_txt and len(call_txt) <= 80:
                    calls.add(call_txt)
        elif node.type in BRANCH_NODES:
            branch_lines.append(line_no)
        elif node.type in LOOP_NODES:
            loop_lines.append(line_no)
        elif node.type in RETURN_NODES:
            return_lines.append(line_no)

        for child in reversed(node.children):
            stack.append(child)

    numbered_lines = "\n".join(
        f"L{base_start_line + idx}: {line}"
        for idx, line in enumerate(raw_code.splitlines())
    )

    return {
        "calls": sorted(calls),
        "branch_lines": sorted(set(branch_lines)),
        "loop_lines": sorted(set(loop_lines)),
        "return_lines": sorted(set(return_lines)),
        "numbered_code": numbered_lines,
    }


# IMPLEMENTS: Step 2
def init_profile_tables(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS component_profiles (
            component_id TEXT PRIMARY KEY,
            sha256 TEXT NOT NULL,
            file_path TEXT NOT NULL,
            qualified_name TEXT NOT NULL,
            what_it_is TEXT NOT NULL,
            system_role TEXT NOT NULL,
            inputs_json TEXT NOT NULL,
            outputs_json TEXT NOT NULL,
            behavior_steps_json TEXT NOT NULL,
            static_calls_json TEXT NOT NULL,
            side_effects TEXT NOT NULL,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            created_at INTEGER NOT NULL
        );
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_profiles_sha256 ON component_profiles(sha256);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_profiles_file ON component_profiles(file_path);")
    conn.commit()


def _extract_json_object(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end <= start:
            raise
        parsed = json.loads(cleaned[start : end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("LLM response JSON must be an object")
    return parsed


# IMPLEMENTS: Step 3
def call_openrouter_json(prompt: str, model: str, api_key: str) -> dict:
    payload = {
        "model": model,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "system",
                "content": "Return strictly valid JSON matching the requested schema.",
            },
            {"role": "user", "content": prompt},
        ],
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    req = urllib.request.Request(
        OPENROUTER_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read().decode("utf-8"))

    choices = body.get("choices") or []
    if not choices:
        raise ValueError(f"OpenRouter returned no choices: {body}")

    message = choices[0].get("message") or {}
    text = message.get("content")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("OpenRouter returned empty message content")

    return _extract_json_object(text)


# IMPLEMENTS: Step 4
def validate_card(card: dict, comp_start: int, comp_end: int) -> dict:
    for key in ("what_it_is", "system_role", "side_effects"):
        val = card.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Missing or empty string field: {key}")

    inputs = card.get("inputs")
    outputs = card.get("outputs")
    steps = card.get("behavior_steps")

    if not isinstance(inputs, list) or not isinstance(outputs, list):
        raise ValueError("'inputs' and 'outputs' must be JSON lists")
    if not isinstance(steps, list) or len(steps) == 0:
        raise ValueError("'behavior_steps' must be a non-empty list")

    validated_steps = []
    for idx, step in enumerate(steps):
        if not isinstance(step, dict):
            raise ValueError(f"Step {idx} is not an object")
        action = str(step.get("step", "")).strip()
        try:
            s_line = int(step.get("start_line"))
            e_line = int(step.get("end_line"))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Step {idx} has non-integer line bounds") from exc

        if not action:
            raise ValueError(f"Step {idx} has empty description")
        if s_line < comp_start or e_line > comp_end or s_line > e_line:
            raise ValueError(
                f"Hallucinated line citation {s_line}-{e_line} outside valid range {comp_start}-{comp_end}"
            )
        validated_steps.append({"step": action, "start_line": s_line, "end_line": e_line})

    return {
        "what_it_is": card["what_it_is"].strip(),
        "system_role": card["system_role"].strip(),
        "inputs": [str(x) for x in inputs],
        "outputs": [str(x) for x in outputs],
        "behavior_steps": validated_steps,
        "side_effects": card["side_effects"].strip(),
    }


def build_prompt(row: tuple, facts: dict) -> str:
    comp_id, _, qual_name, comp_type, lang, file_path, s_line, e_line, _, _ = row
    return f"""Analyze this exact source code component and return ONLY a JSON object. Do NOT invent capabilities not shown in the numbered lines.

COMPONENT METADATA:
- ID: {comp_id}
- Qualified Name: {qual_name} ({comp_type} in {lang})
- File: {file_path} (Valid line range: {s_line} to {e_line})

DETERMINISTIC STATIC FACTS (extracted via tree-sitter):
- Outgoing calls detected: {facts['calls']}
- Branch lines: {facts['branch_lines']}
- Loop lines: {facts['loop_lines']}
- Return/yield lines: {facts['return_lines']}

NUMBERED SOURCE CODE:
{facts['numbered_code']}

REQUIRED JSON SCHEMA:
{{
  "what_it_is": "One crisp plain-English sentence stating what this construct is.",
  "system_role": "One plain-English sentence explaining what job it gives its system.",
  "inputs": ["Plain-English description of each input argument or read state"],
  "outputs": ["Plain-English description of return values or produced outputs"],
  "behavior_steps": [
    {{
      "step": "Plain-English explanation of this exact behavior step",
      "start_line": {s_line},
      "end_line": {e_line}
    }}
  ],
  "side_effects": "State 'pure' if no external mutation, otherwise describe file I/O, network/LLM calls, or state mutations."
}}

STRICT RULES:
1. Every behavior_steps entry MUST have integer start_line and end_line strictly between {s_line} and {e_line}.
2. Base behavior strictly on the numbered lines and static calls above."""


# IMPLEMENTS: Step 5
def main() -> None:
    ap = argparse.ArgumentParser(
        description="Stage 2: OpenRouter Component Profiler (NVIDIA Nemotron 3 Ultra free)"
    )
    ap.add_argument("db_path", help="Path to Stage 1 SQLite inventory")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="OpenRouter model ID")
    ap.add_argument(
        "--api-key",
        default="",
        help="OpenRouter API key (defaults to OPENROUTER_API_KEY env var or built-in key)",
    )
    ap.add_argument("--path-prefix", default="", help="Only profile files starting with this prefix")
    ap.add_argument("--limit", type=int, default=25, help="Max components to profile (0 for all)")
    ap.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Pause in seconds between API calls to avoid rate limits",
    )
    args = ap.parse_args()

    api_key = (
        args.api_key.strip()
        or os.environ.get("OPENROUTER_API_KEY", "").strip()
        or DEFAULT_OPENROUTER_API_KEY
    )
    if not api_key:
        raise SystemExit("Error: OpenRouter API key is required.")

    conn = sqlite3.connect(args.db_path)
    try:
        init_profile_tables(conn)
        cur = conn.cursor()

        if args.path_prefix:
            query = """
            SELECT c.id, c.name, c.qualified_name, c.type, c.language,
                   c.file_path, c.start_line, c.end_line, c.sha256, c.raw_code
            FROM components c
            LEFT JOIN component_profiles p ON c.id = p.component_id
            WHERE p.component_id IS NULL
              AND c.raw_code IS NOT NULL
              AND substr(c.file_path, 1, length(?)) = ?
            ORDER BY c.file_path, c.start_line
            """
            pending = cur.execute(query, (args.path_prefix, args.path_prefix)).fetchall()
        else:
            query = """
            SELECT c.id, c.name, c.qualified_name, c.type, c.language,
                   c.file_path, c.start_line, c.end_line, c.sha256, c.raw_code
            FROM components c
            LEFT JOIN component_profiles p ON c.id = p.component_id
            WHERE p.component_id IS NULL
              AND c.raw_code IS NOT NULL
            ORDER BY c.file_path, c.start_line
            """
            pending = cur.execute(query).fetchall()

        if args.limit > 0:
            pending = pending[: args.limit]

        total = len(pending)
        print(f"[Stage 2] Provider: openrouter ({args.model}) | Pending selected: {total}")

        completed = 0
        reused_hash = 0
        failed = 0

        for idx, row in enumerate(pending, start=1):
            comp_id, _, qual_name, _, lang, file_path, s_line, e_line, sha256, raw_code = row

            cached = cur.execute(
                """
                SELECT what_it_is, system_role, inputs_json, outputs_json,
                       behavior_steps_json, static_calls_json, side_effects, provider, model
                FROM component_profiles WHERE sha256 = ? LIMIT 1
                """,
                (sha256,),
            ).fetchone()

            if cached is not None:
                cur.execute(
                    """
                    INSERT INTO component_profiles (
                        component_id, sha256, file_path, qualified_name, what_it_is, system_role,
                        inputs_json, outputs_json, behavior_steps_json, static_calls_json,
                        side_effects, provider, model, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (comp_id, sha256, file_path, qual_name, *cached, int(time.time())),
                )
                conn.commit()
                reused_hash += 1
                completed += 1
                print(f"[{idx}/{total}] CACHED (sha256 match): {file_path} :: {qual_name}")
                continue

            try:
                facts = extract_static_facts(raw_code, lang, s_line)
            except Exception as exc:
                failed += 1
                print(
                    f"[{idx}/{total}] REJECTED (tree-sitter parse failed: {exc}): {file_path} :: {qual_name}"
                )
                continue

            prompt = build_prompt(row, facts)
            last_err = ""
            validation_err = ""
            success = False

            for attempt in range(1, 4):
                try:
                    retry_note = (
                        f"\n\nPREVIOUS ATTEMPT FAILED VALIDATION: {validation_err}"
                        if validation_err
                        else ""
                    )
                    raw_card = call_openrouter_json(prompt + retry_note, args.model, api_key)
                    clean_card = validate_card(raw_card, s_line, e_line)
                    cur.execute(
                        """
                        INSERT INTO component_profiles (
                            component_id, sha256, file_path, qualified_name, what_it_is, system_role,
                            inputs_json, outputs_json, behavior_steps_json, static_calls_json,
                            side_effects, provider, model, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            comp_id,
                            sha256,
                            file_path,
                            qual_name,
                            clean_card["what_it_is"],
                            clean_card["system_role"],
                            json.dumps(clean_card["inputs"]),
                            json.dumps(clean_card["outputs"]),
                            json.dumps(clean_card["behavior_steps"]),
                            json.dumps(facts["calls"]),
                            clean_card["side_effects"],
                            "openrouter",
                            args.model,
                            int(time.time()),
                        ),
                    )
                    conn.commit()
                    completed += 1
                    success = True
                    print(
                        f"[{idx}/{total}] PROFILED via openrouter: {file_path} :: {qual_name} (L{s_line}-{e_line})"
                    )
                    if args.delay > 0:
                        time.sleep(args.delay)
                    break
                except urllib.error.HTTPError as exc:
                    err_body = exc.read().decode("utf-8", errors="replace")[:200]
                    last_err = f"HTTP {exc.code}: {err_body}"
                    wait_sec = 6.0 * attempt if exc.code == 429 else 2.0
                    time.sleep(wait_sec)
                except (urllib.error.URLError, TimeoutError) as exc:
                    last_err = f"Network error: {exc}"
                    time.sleep(2.0)
                except (ValueError, KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
                    validation_err = str(exc)
                    last_err = f"Validation/JSON error: {exc}"
                    time.sleep(1.5)

            if not success:
                failed += 1
                print(f"[{idx}/{total}] REJECTED ({last_err}): {file_path} :: {qual_name}")

        print(f"[Receipt] Completed: {completed} (Hash-reused: {reused_hash}) | Rejected: {failed}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()

