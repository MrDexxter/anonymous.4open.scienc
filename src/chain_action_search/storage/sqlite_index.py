from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Optional

from chain_action_search.storage.schema import DDL
from chain_action_search.types import ProblemRecord, RunManifest


class SQLiteIndex:
    """Denormalized SQLite index for cross-run queries. Thread-safe."""

    def __init__(self, db_path: str | Path) -> None:
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn"):
            self._local.conn = sqlite3.connect(str(self._path))
            self._local.conn.row_factory = sqlite3.Row
        return self._local.conn

    def _init_db(self) -> None:
        conn = self._conn()
        conn.executescript(DDL)
        self._migrate(conn)
        conn.commit()

    def _migrate(self, conn: sqlite3.Connection) -> None:
        existing = {row[1] for row in conn.execute("PRAGMA table_info(problems)").fetchall()}
        for col, typedef in [
            ("slm_gave_up", "INT"),
            ("slm_gave_up_at", "INT"),
        ]:
            if col not in existing:
                conn.execute(f"ALTER TABLE problems ADD COLUMN {col} {typedef}")

    def upsert_run(self, manifest: RunManifest, skipped_count: int = 0) -> None:
        conn = self._conn()
        conn.execute(
            """
            INSERT OR REPLACE INTO runs
              (run_id, pipeline, benchmark, seed_base, explorer_model, selector_model,
               started_at, git_sha, problem_count, skipped_count, config_json)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                manifest.run_id,
                manifest.pipeline,
                manifest.benchmark,
                manifest.seed_base,
                manifest.explorer_model,
                manifest.selector_model,
                manifest.started_at,
                manifest.git_sha,
                manifest.problem_count,
                skipped_count,
                json.dumps(manifest.config_snapshot),
            ),
        )
        conn.commit()

    def upsert_problem(self, record: ProblemRecord) -> None:
        conn = self._conn()
        vr = record.final_verifier_hidden
        reprompted_count = sum(1 for c in record.attempts if c.reprompted)
        sel_usage = record.selector_usage

        conn.execute(
            """
            INSERT OR REPLACE INTO problems
              (run_id, task_id, benchmark, passed_hidden, total_hidden, status,
               first_pass_index, first_hidden_pass_index,
               prompt_tokens, completion_tokens,
               selector_prompt_tokens, selector_completion_tokens,
               cost_usd, selector_chose_verbatim, selector_failed,
               reprompted_attempts, num_selected, num_passing,
               slm_gave_up, slm_gave_up_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                record.run_id,
                record.task_id,
                record.benchmark,
                vr.passed,
                vr.total,
                vr.status,
                record.first_pass_index,
                record.first_hidden_pass_index,
                record.total_prompt_tokens,
                record.total_completion_tokens,
                sel_usage.prompt_tokens if sel_usage else None,
                sel_usage.completion_tokens if sel_usage else None,
                record.total_cost_usd,
                int(record.selector_chose_verbatim) if record.selector_chose_verbatim is not None else None,
                int(record.selector_failed) if record.selector_failed is not None else None,
                reprompted_count,
                record.num_selected,
                record.num_passing,
                int(record.slm_gave_up),
                record.slm_gave_up_at,
            ),
        )
        conn.commit()

    def get_run_ids(self, pipeline: Optional[str] = None, benchmark: Optional[str] = None) -> list[str]:
        conn = self._conn()
        query = "SELECT run_id FROM runs WHERE 1=1"
        params: list = []
        if pipeline:
            query += " AND pipeline = ?"
            params.append(pipeline)
        if benchmark:
            query += " AND benchmark = ?"
            params.append(benchmark)
        rows = conn.execute(query, params).fetchall()
        return [r["run_id"] for r in rows]

    def get_problems_for_run(self, run_id: str) -> list[dict]:
        conn = self._conn()
        rows = conn.execute(
            "SELECT * FROM problems WHERE run_id = ?", (run_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        if hasattr(self._local, "conn"):
            self._local.conn.close()
            del self._local.conn
