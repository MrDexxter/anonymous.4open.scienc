from __future__ import annotations

import abc
from typing import Iterator

from chain_action_search.types import BenchmarkProblem


class BenchmarkAdapter(abc.ABC):
    """Normalize a HuggingFace dataset split into BenchmarkProblem instances."""

    @property
    @abc.abstractmethod
    def name(self) -> str: ...

    @abc.abstractmethod
    def load(self, snapshot_dir: str, revision: str | None = None) -> None:
        """Load dataset from local snapshot (or HF if snapshot missing)."""
        ...

    @abc.abstractmethod
    def __len__(self) -> int: ...

    @abc.abstractmethod
    def __iter__(self) -> Iterator[BenchmarkProblem]: ...

    @abc.abstractmethod
    def get_by_id(self, task_id: str) -> BenchmarkProblem: ...

    @abc.abstractmethod
    def revision(self) -> str | None:
        """Return HF commit hash of loaded snapshot."""
        ...
