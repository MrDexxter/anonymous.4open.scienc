"""Writer-scaling experiment driver: replay the generated-test router for every
test-writer scale (asserts already cached in runs/gentests/ by pregen_gentests.py).

For each writer: runs gentest_router.py --testgen-model <m> (local sandbox replay,
no API calls when the cache is complete), logs to reports/gentest_router_<tag>.log,
and preserves the per-writer summary JSON so writers never clobber each other.

Run: uv run python run_writer_scaling.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

WRITERS = [
    ("Qwen/Qwen2.5-Coder-3B-Instruct", "3b"),
    ("Qwen/Qwen2.5-Coder-7B-Instruct", "7b"),
    ("Qwen/Qwen2.5-Coder-32B-Instruct", "32b"),
    ("openai/gpt-oss-20b", "oss20b"),
    ("openai/gpt-oss-120b", "oss120b"),
]

SUMMARY = Path("reports/gentest_router_summary.json")


def main() -> None:
    # preserve the original (3B) summary before the loop overwrites it
    legacy = Path("reports/gentest_router_3b_summary.json")
    if SUMMARY.exists() and not legacy.exists():
        shutil.copy(SUMMARY, legacy)

    for model, tag in WRITERS:
        log = Path(f"reports/gentest_router_{tag}.log")
        print(f"=== writer: {model} ===", flush=True)
        with open(log, "w") as fh:
            rc = subprocess.run(
                [sys.executable, "gentest_router.py", "--testgen-model", model],
                stdout=fh,
                stderr=subprocess.STDOUT,
            ).returncode
        if rc != 0:
            print(f"FAILED rc={rc}, see {log}", flush=True)
            continue
        shutil.copy(SUMMARY, f"reports/gentest_router_{tag}_summary.json")
        text = log.read_text()
        print(text[-2600:], flush=True)


if __name__ == "__main__":
    main()
