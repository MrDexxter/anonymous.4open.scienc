"""Driver: lift the keep-or-fix result (THESIS §8.2) from single-seed to 3-seed.

Preserves the existing seed-1337 summary, then runs patchmode_replay.py for seeds
1338/1339 (live big-model synthesis calls on logged candidates) and stores per-seed
summaries + logs.

Run: uv run python run_patchmode_seeds.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

SUMMARY = Path("reports/patchmode_summary.json")


def main() -> None:
    legacy = Path("reports/patchmode_1337_summary.json")
    if SUMMARY.exists() and not legacy.exists():
        shutil.copy(SUMMARY, legacy)

    for seed in (1338, 1339):
        log = Path(f"reports/patchmode_{seed}.log")
        print(f"=== keep-or-fix replay, seed {seed} ===", flush=True)
        with open(log, "w") as fh:
            rc = subprocess.run(
                [sys.executable, "patchmode_replay.py", "--seed", str(seed)],
                stdout=fh,
                stderr=subprocess.STDOUT,
            ).returncode
        if rc != 0:
            print(f"FAILED rc={rc}, see {log}", flush=True)
            continue
        shutil.copy(SUMMARY, f"reports/patchmode_{seed}_summary.json")
        print(log.read_text()[-1800:], flush=True)


if __name__ == "__main__":
    main()
