from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import datasets as hf_datasets


def save_snapshot(
    dataset_name: str,
    split: str,
    snapshot_dir: str | Path,
    config_name: Optional[str] = None,
    revision: Optional[str] = None,
) -> str:
    """Download from HF and save to disk. Returns the HF commit hash."""
    snapshot_dir = Path(snapshot_dir)
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    kwargs: dict = {"split": split}
    if config_name:
        kwargs["name"] = config_name
    if revision:
        kwargs["revision"] = revision

    ds = hf_datasets.load_dataset(dataset_name, **kwargs, trust_remote_code=True)

    # Resolve commit hash via dataset info
    commit_hash: Optional[str] = None
    try:
        info = ds.info
        if hasattr(info, "version") and info.version:
            commit_hash = str(info.version)
    except Exception:
        pass

    data_path = snapshot_dir / "data"
    ds.save_to_disk(str(data_path))

    revision_file = snapshot_dir / "_revision.json"
    revision_file.write_text(
        json.dumps({"dataset": dataset_name, "split": split, "commit_hash": commit_hash})
    )

    return commit_hash or ""


def load_snapshot(snapshot_dir: str | Path) -> tuple[hf_datasets.Dataset, Optional[str]]:
    """Load from local disk. Returns (dataset, commit_hash)."""
    snapshot_dir = Path(snapshot_dir)
    data_path = snapshot_dir / "data"
    if not data_path.exists():
        raise FileNotFoundError(
            f"Snapshot not found at {data_path}. "
            "Run `cas snapshot-datasets` first."
        )
    ds = hf_datasets.load_from_disk(str(data_path))
    revision_file = snapshot_dir / "_revision.json"
    commit_hash = None
    if revision_file.exists():
        meta = json.loads(revision_file.read_text())
        commit_hash = meta.get("commit_hash")
    return ds, commit_hash


def snapshot_exists(snapshot_dir: str | Path) -> bool:
    return (Path(snapshot_dir) / "data").exists()
