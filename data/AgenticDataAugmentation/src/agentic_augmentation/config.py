"""Typed configuration model, precedence loader, fingerprinting, and secret redaction."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ENV_TO_CONFIG_KEY: dict[str, str] = {
    "OPENAI_API_KEY": "api_key",
    "OPENAI_BASE_URL": "base_url",
    "HF_TOKEN": "hf_token",
}


class AugmentationConfig(BaseModel):
    """Canonical configuration for the RedSage-Conv augmentation pipeline."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    # Dataset ingestion
    dataset: str | None = None
    dataset_config: str = "default"
    split: str = "train"
    text_column: str | None = None
    id_column: str | None = None
    title_column: str | None = None
    type_column: str | None = None
    source_column: str | None = None
    offset: int = Field(default=0, ge=0)
    limit: int | None = Field(default=None, gt=0)

    # Teacher LLM endpoint
    base_url: str = "http://localhost:8000/v1"
    model: str | None = None
    api_key: str | None = Field(default=None, repr=False)
    temperature: float = Field(default=0.5, ge=0.0, le=2.0)
    planner_max_tokens: int = Field(default=8192, gt=0)
    augmenter_max_tokens: int = Field(default=16384, gt=0)
    max_model_len: int = Field(default=65536, gt=0)
    timeout: float = Field(default=240.0, gt=0.0)
    extra_body: dict[str, Any] | None = None
    skip_preflight: bool = False

    # Tokenization & Markdown chunking
    max_chunk_tokens: int = Field(default=32768, gt=0)
    min_chunk_tokens: int = Field(default=200, ge=0)
    tokenizer: str | None = None
    max_plans_per_chunk: int | None = Field(default=None, gt=0)

    # Concurrency & fault handling
    max_retries: int = Field(default=3, ge=0)
    transport_retries: int = Field(default=3, ge=0)
    max_concurrency: int = Field(default=16, ge=1)
    consecutive_error_limit: int = Field(default=20, ge=1)

    # Run directory & execution modes
    output_dir: Path
    resume: bool = False
    retry_failed: bool = False
    export_only: bool = False
    overwrite: bool = False
    force_resume: bool = False
    dry_run: bool = False

    # Export & Hugging Face Hub push
    export_format: Literal["parquet", "jsonl", "both"] = "parquet"
    push_to_hub: bool = False
    hub_repo: str | None = None
    hub_config_name: str = "default"
    hub_private: bool = False
    hf_token: str | None = Field(default=None, repr=False)

    @field_validator("extra_body", mode="before")
    @classmethod
    def _parse_extra_body(cls, value: Any) -> dict[str, Any] | None:
        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return None
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"extra_body must be valid JSON object: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError("extra_body JSON must decode to a dictionary/object.")
            return parsed
        if isinstance(value, Mapping):
            return dict(value)
        raise ValueError("extra_body must be a JSON object string or mapping.")

    @field_validator("base_url", "dataset_config", "split", "hub_config_name")
    @classmethod
    def _require_non_empty_str(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field must be a non-empty string.")
        return stripped

    @field_validator(
        "dataset",
        "text_column",
        "id_column",
        "title_column",
        "type_column",
        "source_column",
        "model",
        "tokenizer",
        "hub_repo",
    )
    @classmethod
    def _normalize_optional_str(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @model_validator(mode="after")
    def _validate_cross_field_rules(self) -> AugmentationConfig:
        if self.retry_failed:
            self.resume = True

        # Mutual-exclusion rules for run modes
        if self.overwrite and (
            self.resume or self.retry_failed or self.export_only or self.dry_run
        ):
            raise ValueError(
                "--overwrite cannot be combined with --resume, --retry-failed, "
                "--export-only, or --dry-run."
            )
        if self.export_only and (self.dry_run or self.resume or self.retry_failed):
            raise ValueError(
                "--export-only cannot be combined with --dry-run, --resume, or --retry-failed."
            )
        if self.force_resume and not self.resume:
            raise ValueError("--force-resume requires --resume or --retry-failed.")

        if self.min_chunk_tokens > self.max_chunk_tokens:
            raise ValueError("min_chunk_tokens cannot exceed max_chunk_tokens.")

        if not self.export_only and not self.dataset:
            raise ValueError("dataset is required unless --export-only is set.")

        if not self.dry_run and not self.export_only and not self.model:
            raise ValueError("model is required unless --dry-run or --export-only is set.")

        if self.push_to_hub:
            if not self.hub_repo:
                raise ValueError("hub_repo is required when push_to_hub is enabled.")
            if self.dataset and self.hub_repo == self.dataset:
                raise ValueError(
                    "hub_repo must differ from input dataset to avoid overwriting source data."
                )
            if self.export_format == "jsonl":
                raise ValueError(
                    "push_to_hub requires Parquet output (export_format='parquet' or 'both')."
                )

        return self


def load_config(
    cli_overrides: Mapping[str, Any] | None = None,
    yaml_path: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> AugmentationConfig:
    """Resolve configuration with precedence: CLI > env > YAML > defaults."""
    merged: dict[str, Any] = {}

    if yaml_path is not None:
        path = Path(yaml_path)
        if not path.is_file():
            raise FileNotFoundError(f"Config YAML file not found: {path}")
        raw_yaml = yaml.safe_load(path.read_text(encoding="utf-8"))
        if raw_yaml is not None:
            if not isinstance(raw_yaml, Mapping):
                raise ValueError(f"Config YAML root must be a mapping: {path}")
            merged.update(raw_yaml)

    env_map = os.environ if env is None else env
    for env_var, config_key in ENV_TO_CONFIG_KEY.items():
        env_val = env_map.get(env_var)
        if env_val is not None and env_val.strip():
            merged[config_key] = env_val.strip()

    if cli_overrides:
        for key, value in cli_overrides.items():
            if value is not None:
                merged[key] = value

    return AugmentationConfig.model_validate(merged)


def compute_config_fingerprint(cfg: AugmentationConfig, prompt_version: str) -> str:
    """Compute a deterministic SHA-256 fingerprint over run-shaping configuration fields."""
    payload = {
        "dataset": cfg.dataset,
        "dataset_config": cfg.dataset_config,
        "split": cfg.split,
        "offset": cfg.offset,
        "limit": cfg.limit,
        "text_column": cfg.text_column,
        "id_column": cfg.id_column,
        "title_column": cfg.title_column,
        "type_column": cfg.type_column,
        "source_column": cfg.source_column,
        "model": cfg.model,
        "max_model_len": cfg.max_model_len,
        "max_chunk_tokens": cfg.max_chunk_tokens,
        "min_chunk_tokens": cfg.min_chunk_tokens,
        "planner_max_tokens": cfg.planner_max_tokens,
        "augmenter_max_tokens": cfg.augmenter_max_tokens,
        "temperature": cfg.temperature,
        "extra_body": cfg.extra_body,
        "max_plans_per_chunk": cfg.max_plans_per_chunk,
        "tokenizer": cfg.tokenizer,
        "prompt_version": prompt_version,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def redact_config(cfg: AugmentationConfig) -> dict[str, Any]:
    """Return a JSON-serializable config dictionary with secrets redacted."""
    data = cfg.model_dump(mode="json")
    for secret_key in ("api_key", "hf_token"):
        if data.get(secret_key):
            data[secret_key] = "***REDACTED***"
    return data
