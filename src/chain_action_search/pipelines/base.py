from __future__ import annotations

import abc
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import ClassVar, Optional

from chain_action_search.types import BenchmarkProblem, ProblemRecord


class Pipeline(abc.ABC):
    name: ClassVar[str]

    @abc.abstractmethod
    def run(self, problem: BenchmarkProblem, problem_index: int = 0) -> ProblemRecord: ...

    def run_all(
        self,
        problems: list[BenchmarkProblem],
        *,
        max_workers: int = 4,
        skip_task_ids: list[str] | None = None,
        on_result: Optional[callable] = None,
    ) -> list[ProblemRecord]:
        """Run pipeline on all problems with a thread pool.

        on_result: called with each ProblemRecord as it completes (for streaming writes).
        """
        skip = set(skip_task_ids or [])
        to_run = [(i, p) for i, p in enumerate(problems) if p.task_id not in skip]

        records: list[Optional[ProblemRecord]] = [None] * len(to_run)
        lock = threading.Lock()

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_to_idx = {
                pool.submit(self.run, prob, i): slot_idx
                for slot_idx, (i, prob) in enumerate(to_run)
            }
            for future in as_completed(future_to_idx):
                slot_idx = future_to_idx[future]
                record = future.result()
                records[slot_idx] = record
                if on_result:
                    on_result(record)

        return [r for r in records if r is not None]
