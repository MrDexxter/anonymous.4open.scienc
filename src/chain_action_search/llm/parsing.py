from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class ParsedOutput:
    strategy_name: str
    strategy_summary: str
    code: str
    parse_ok: bool   # False if salvaged via regex


_SECTION_RE = re.compile(
    r"###\s*STRATEGY_NAME\s*\n(.*?)\n"
    r"###\s*STRATEGY_SUMMARY\s*\n(.*?)\n"
    r"###\s*CODE\s*\n```python\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)

_FENCE_RE = re.compile(r"```python\n(.*?)```", re.DOTALL)

_STRATEGY_NAME_FALLBACK = "unknown"
_STRATEGY_SUMMARY_FALLBACK = ""


def parse_output(text: str) -> ParsedOutput:
    """Parse fenced-section SLM output. Returns parse_ok=False on salvage."""
    m = _SECTION_RE.search(text)
    if m:
        return ParsedOutput(
            strategy_name=m.group(1).strip(),
            strategy_summary=m.group(2).strip(),
            code=m.group(3).strip(),
            parse_ok=True,
        )

    # Salvage: pull first ```python ... ``` block
    fm = _FENCE_RE.search(text)
    if fm:
        return ParsedOutput(
            strategy_name=_STRATEGY_NAME_FALLBACK,
            strategy_summary=_STRATEGY_SUMMARY_FALLBACK,
            code=fm.group(1).strip(),
            parse_ok=False,
        )

    # Total failure — empty code, verifier will auto-fail
    return ParsedOutput(
        strategy_name=_STRATEGY_NAME_FALLBACK,
        strategy_summary=_STRATEGY_SUMMARY_FALLBACK,
        code="",
        parse_ok=False,
    )


def is_none_signal(text: str) -> bool:
    """True iff the SLM replied it has no new idea (bare 'None' response)."""
    return text.strip().rstrip(".!").lower() == "none"


def build_reprompt_messages(original_messages: list[dict], bad_output: str) -> list[dict]:
    """Construct messages for a salvage re-prompt on parse failure."""
    return original_messages + [
        {"role": "assistant", "content": bad_output},
        {
            "role": "user",
            "content": (
                "Your response did not follow the required format. "
                "Reply ONLY in the required format:\n\n"
                "### STRATEGY_NAME\n<name>\n"
                "### STRATEGY_SUMMARY\n<one-line summary>\n"
                "### CODE\n```python\n<your solution>\n```"
            ),
        },
    ]
