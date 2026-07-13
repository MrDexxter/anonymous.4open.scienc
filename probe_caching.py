"""Probe: does Nscale (a) expose available models, and (b) report/discount cached
prompt tokens on a repeated identical prefix? Answers the #1 open question in
analysis.md (prompt-caching is currently unmeasured).

Run: uv run python probe_caching.py
"""
from __future__ import annotations

import os

import openai
from chain_action_search.config import load_config

cfg = load_config("configs/experiments/pipeline.yaml")
client = openai.OpenAI(api_key=cfg.api_key, base_url=cfg.base_url, timeout=120.0)

print("=" * 70)
print("MODELS AVAILABLE ON NSCALE ENDPOINT")
print("=" * 70)
try:
    models = client.models.list()
    for m in sorted(m.id for m in models.data):
        print(f"  {m}")
except Exception as e:
    print(f"  models.list() failed: {type(e).__name__}: {e}")

# A long, stable prefix (>1024 tokens) so prompt caching can engage if supported.
big_prefix = (
    "You are an expert Python programmer. Here is a long, fixed reference passage "
    "that will be re-sent verbatim to test prompt caching.\n"
) + ("The quick brown fox jumps over the lazy dog. " * 300)

SLM = cfg.explorer.model
BIG = cfg.selector.model


def probe(model: str, tag: str) -> None:
    print("\n" + "=" * 70)
    print(f"CACHING PROBE — {tag}  ({model})")
    print("=" * 70)
    for i in (1, 2):
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": big_prefix},
                {"role": "user", "content": "Reply with the single word: ok"},
            ],
            temperature=0.0,
            max_tokens=4,
        )
        u = resp.usage
        details = getattr(u, "prompt_tokens_details", None)
        cached = None
        if details is not None:
            cached = getattr(details, "cached_tokens", None)
            if cached is None and isinstance(details, dict):
                cached = details.get("cached_tokens")
        print(
            f"  call {i}: prompt_tokens={u.prompt_tokens} "
            f"completion_tokens={u.completion_tokens} "
            f"prompt_tokens_details={details!r} cached_tokens={cached}"
        )


probe(SLM, "explorer SLM")
probe(BIG, "big model")
print("\nInterpretation: if call-2 cached_tokens > 0, Nscale exposes prompt caching; "
      "if prompt_tokens_details is None on both, it does not report cached tokens at all.")
