"""
Driver script template. Rendered at runtime with concrete code + test cases.
The driver runs setup_code, then each test in a try/except, appending results.
A sentinel line separates test output from any incidental stdout.
"""

DRIVER_TEMPLATE = '''\
import sys
import json
import traceback

{setup_code}

{candidate_code}

_results = []
_SENTINEL = "===VERIFIER_RESULTS==="

{test_blocks}

print(_SENTINEL)
print(json.dumps(_results))
'''

ASSERT_BLOCK = '''\
try:
    {snippet}
    _results.append({{"name": {name!r}, "status": "pass", "error": None}})
except Exception as _e:
    _results.append({{"name": {name!r}, "status": "fail",
                      "error_type": type(_e).__name__,
                      "error_message": str(_e)[:400]}})
'''

# {indented_snippet} is at column 0; _indent(snippet, 8) provides the body indentation.
FUNCTION_CHECK_BLOCK = '''\
try:
    def _check(candidate):
{indented_snippet}
    _check({entry_point})
    _results.append({{"name": {name!r}, "status": "pass", "error": None}})
except Exception as _e:
    _results.append({{"name": {name!r}, "status": "fail",
                      "error_type": type(_e).__name__,
                      "error_message": str(_e)[:400]}})
'''

SMOKE_BLOCK = '''\
try:
    {snippet}
    _results.append({{"name": {name!r}, "status": "pass", "error": None}})
except Exception as _e:
    _results.append({{"name": {name!r}, "status": "fail",
                      "error_type": type(_e).__name__,
                      "error_message": str(_e)[:400]}})
'''


def build_driver(
    candidate_code: str,
    setup_code: str,
    test_cases: list[dict],
    entry_point: str,
) -> str:
    """Render a complete driver script for the given test cases."""
    blocks = []
    for tc in test_cases:
        kind = tc["kind"]
        name = tc["name"]
        snippet = tc["driver_snippet"]

        if kind == "assert":
            blocks.append(ASSERT_BLOCK.format(name=name, snippet=snippet))
        elif kind == "function_check":
            indented = _indent(snippet, 8)
            blocks.append(
                FUNCTION_CHECK_BLOCK.format(
                    name=name,
                    indented_snippet=indented,
                    entry_point=entry_point,
                )
            )
        elif kind == "smoke":
            blocks.append(SMOKE_BLOCK.format(name=name, snippet=snippet))
        else:
            raise ValueError(f"Unknown test kind: {kind!r}")

    return DRIVER_TEMPLATE.format(
        setup_code=setup_code or "",
        candidate_code=candidate_code,
        test_blocks="\n".join(blocks),
    )


def _indent(text: str, spaces: int) -> str:
    pad = " " * spaces
    return "\n".join(pad + line if line.strip() else line for line in text.splitlines())
