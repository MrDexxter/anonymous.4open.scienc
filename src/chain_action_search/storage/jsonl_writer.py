from __future__ import annotations

import json
import threading
from pathlib import Path

from chain_action_search.types import ProblemRecord, record_to_dict


class JSONLWriter:
    """Thread-safe JSONL writer. One ProblemRecord per line."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._fh = self._path.open("a", encoding="utf-8")

    def write(self, record: ProblemRecord) -> None:
        line = json.dumps(record_to_dict(record), ensure_ascii=False)
        with self._lock:
            self._fh.write(line + "\n")
            self._fh.flush()

    def close(self) -> None:
        with self._lock:
            self._fh.close()

    def __enter__(self) -> "JSONLWriter":
        return self

    def __exit__(self, *_) -> None:
        self.close()


def read_jsonl(path: str | Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
