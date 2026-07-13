from __future__ import annotations

import json
from pathlib import Path

from chain_action_search.types import RunManifest, manifest_to_dict


def write_manifest(run_dir: str | Path, manifest: RunManifest) -> None:
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "manifest.json"
    path.write_text(json.dumps(manifest_to_dict(manifest), indent=2, ensure_ascii=False))


def read_manifest(run_dir: str | Path) -> dict:
    path = Path(run_dir) / "manifest.json"
    return json.loads(path.read_text())
