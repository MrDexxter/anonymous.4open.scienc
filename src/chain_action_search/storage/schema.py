DDL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id        TEXT PRIMARY KEY,
    pipeline      TEXT,
    benchmark     TEXT,
    seed_base     INT,
    explorer_model TEXT,
    selector_model TEXT,
    started_at    TEXT,
    git_sha       TEXT,
    problem_count INT,
    skipped_count INT,
    config_json   TEXT
);

CREATE TABLE IF NOT EXISTS problems (
    run_id                   TEXT,
    task_id                  TEXT,
    benchmark                TEXT,
    passed_hidden            INT,
    total_hidden             INT,
    status                   TEXT,
    first_pass_index         INT,
    first_hidden_pass_index  INT,
    prompt_tokens            INT,
    completion_tokens        INT,
    selector_prompt_tokens   INT,
    selector_completion_tokens INT,
    cost_usd                 REAL,
    selector_chose_verbatim  INT,
    selector_failed          INT,
    reprompted_attempts      INT,
    num_selected             INT,
    num_passing              INT,
    slm_gave_up              INT,
    slm_gave_up_at           INT,
    PRIMARY KEY(run_id, task_id)
);

CREATE INDEX IF NOT EXISTS idx_problems_run ON problems(run_id);
"""
