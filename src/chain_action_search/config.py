from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any, Optional

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict


def _load_dotenv(project_root: Path) -> None:
    """Load .env from project root, falling back to .env.example if absent."""
    env_file = project_root / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=False)
    else:
        example = project_root / ".env.example"
        if example.exists():
            load_dotenv(example, override=False)


class RunConfig(BaseModel):
    output_dir: str = "./runs"
    sqlite_path: str = "./runs/index.sqlite"
    problems_in_parallel: int = 4
    seed_bases: list[int] = [1337, 1338, 1339]


class LLMConfig(BaseModel):
    base_url_env: str = "NSCALE_BASE_URL"
    api_key_env: str = "NSCALE_API_KEY"
    timeout_s: float = 120.0


class ExplorerConfig(BaseModel):
    model: str
    temperature: float = 0.8
    max_tokens: int = 2048
    max_attempts: int = 8


class SelectorConfig(BaseModel):
    model: str
    temperature: float = 0.2
    max_tokens: int = 4096
    max_candidates: int = 8
    best_failing_count: int = 2
    mode: str = "synthesize"  # "synthesize" | "vote" | "keep_or_fix"
    fix_max_tokens: int = 1536  # output cap for the keep_or_fix FIX branch


class SLMOnlySynthesizerConfig(BaseModel):
    model: str
    temperature: float = 0.2
    max_tokens: int = 2048


class BaselineModelConfig(BaseModel):
    model: str
    temperature: float = 0.2
    max_tokens: int = 4096


class PromptsConfig(BaseModel):
    feedback_max_chars_per_test: int = 400
    feedback_total_token_cap: int = 1500
    reprompt_on_parse_fail: bool = True


class SandboxConfig(BaseModel):
    wall_timeout_s: float = 8.0
    cpu_timeout_s: float = 6.0
    memory_mb: int = 512
    memory_enforcement: str = "psutil_watchdog"
    psutil_poll_ms: int = 250
    psutil_include_children: bool = False


class BenchmarkCfg(BaseModel):
    dataset: str
    revision: Optional[str] = None
    split: str = "test"
    snapshot_dir: str
    skip_task_ids: list[str] = []
    config: Optional[str] = None  # e.g. "sanitized" for MBPP


class BenchmarksConfig(BaseModel):
    humaneval: BenchmarkCfg
    mbpp: BenchmarkCfg


class ModelPricing(BaseModel):
    input_per_1m: float
    output_per_1m: float


class Config(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    pipeline: Optional[str] = None  # "baseline" | "pipeline" | "slm_only"
    run: RunConfig = RunConfig()
    llm: LLMConfig = LLMConfig()
    explorer: ExplorerConfig
    selector: SelectorConfig
    slm_only_synthesizer: SLMOnlySynthesizerConfig
    baseline: BaselineModelConfig
    strategies: list[str]
    prompts: PromptsConfig = PromptsConfig()
    sandbox: SandboxConfig = SandboxConfig()
    benchmarks: BenchmarksConfig
    pricing_file: str = "configs/pricing.yaml"
    pricing_strict: bool = True

    # Resolved after construction — not in YAML
    api_key: str = ""
    base_url: str = ""
    pricing: dict[str, ModelPricing] = {}


# ── Loader ─────────────────────────────────────────────────────────────────────

def _deep_merge(base: dict, override: dict) -> dict:
    result = dict(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def _load_yaml(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def load_config(config_path: str | Path, project_root: str | Path | None = None) -> Config:
    if project_root is None:
        project_root = Path.cwd()
    project_root = Path(project_root)
    _load_dotenv(project_root)

    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = project_root / config_path

    raw = _load_yaml(config_path)

    if "_base" in raw:
        base_path = project_root / raw.pop("_base")
        base_raw = _load_yaml(base_path)
        base_raw.pop("_base", None)
        raw = _deep_merge(base_raw, raw)

    cfg = Config(**raw)

    api_key = os.environ.get(cfg.llm.api_key_env, "")
    base_url = os.environ.get(cfg.llm.base_url_env, "")
    if not api_key:
        warnings.warn(f"Env var {cfg.llm.api_key_env} is not set", stacklevel=2)
    if not base_url:
        warnings.warn(f"Env var {cfg.llm.base_url_env} is not set", stacklevel=2)

    pricing = _load_pricing(project_root / cfg.pricing_file, cfg.pricing_strict)

    return cfg.model_copy(update={"api_key": api_key, "base_url": base_url, "pricing": pricing})


def _load_pricing(pricing_path: Path, strict: bool) -> dict[str, ModelPricing]:
    if not pricing_path.exists():
        if strict:
            warnings.warn(f"Pricing file not found: {pricing_path}", stacklevel=3)
        return {}
    raw = _load_yaml(pricing_path)
    return {name: ModelPricing(**vals) for name, vals in raw.get("models", {}).items()}


# ── Cost computation ────────────────────────────────────────────────────────────

def compute_cost(
    prompt_tokens: int,
    completion_tokens: int,
    model: str,
    pricing: dict[str, ModelPricing],
    strict: bool = True,
) -> Optional[float]:
    if model not in pricing:
        if strict:
            warnings.warn(
                f"No pricing entry for model '{model}' — cost_usd will be None",
                stacklevel=2,
            )
        return None
    p = pricing[model]
    return (prompt_tokens * p.input_per_1m + completion_tokens * p.output_per_1m) / 1_000_000


def get_planned_models(cfg: Config) -> list[str]:
    pipeline = cfg.pipeline
    if pipeline == "baseline":
        return [cfg.baseline.model]
    if pipeline in ("pipeline", "big_model_loop"):
        # big_model_loop uses the big model in BOTH slots; explorer.model carries it.
        return list({cfg.explorer.model, cfg.selector.model})
    if pipeline == "slm_only":
        return list({cfg.explorer.model, cfg.slm_only_synthesizer.model})
    return list({cfg.baseline.model, cfg.explorer.model, cfg.selector.model, cfg.slm_only_synthesizer.model})


def validate_pricing(cfg: Config) -> list[str]:
    """Return model IDs missing from pricing. Empty list means all priced."""
    return [m for m in get_planned_models(cfg) if m not in cfg.pricing]


def redact_config(cfg: Config) -> dict:
    d = cfg.model_dump()
    d["api_key"] = "REDACTED" if d.get("api_key") else ""
    return d
