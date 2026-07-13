from __future__ import annotations

import pytest

from chain_action_search.llm.parsing import build_reprompt_messages, parse_output


GOOD_OUTPUT = """\
### STRATEGY_NAME
two-pointer
### STRATEGY_SUMMARY
Walk left and right pointers toward center.
### CODE
```python
def foo(a, b):
    return a + b
```"""


def test_parse_full_format():
    p = parse_output(GOOD_OUTPUT)
    assert p.parse_ok is True
    assert p.strategy_name == "two-pointer"
    assert p.strategy_summary == "Walk left and right pointers toward center."
    assert "def foo" in p.code


def test_parse_salvage_fenced_block():
    bad = "Here is my solution:\n```python\ndef bar(): return 1\n```\nDone."
    p = parse_output(bad)
    assert p.parse_ok is False
    assert "def bar" in p.code
    assert p.strategy_name == "unknown"


def test_parse_total_failure():
    p = parse_output("I don't know how to solve this.")
    assert p.parse_ok is False
    assert p.code == ""


def test_parse_case_insensitive_headers():
    text = "### strategy_name\ngreedy\n### strategy_summary\nFast.\n### CODE\n```python\ndef f(): pass\n```"
    p = parse_output(text)
    assert p.parse_ok is True
    assert p.strategy_name == "greedy"


def test_reprompt_messages_structure():
    msgs = [{"role": "user", "content": "solve this"}]
    bad_output = "garbage output"
    new_msgs = build_reprompt_messages(msgs, bad_output)
    assert len(new_msgs) == 3
    assert new_msgs[1]["role"] == "assistant"
    assert new_msgs[2]["role"] == "user"
    assert "required format" in new_msgs[2]["content"].lower()
