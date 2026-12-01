"""Unit tests for configuration loading, validation, fingerprinting, and redaction."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from agentic_augmentation.config import (
    AugmentationConfig,
    compute_config_fingerprint,
    load_config,
    redact_config,
)


def test_precedence_cli_over_env_over_yaml_over_defaults(tmp_path: Path) -> None:
    yaml_path = tmp_path / "cfg.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                "dataset: yaml-dataset",
                "model: yaml-model",
                "base_url: http://yaml-host:8000/v1",
                "api_key: yaml-key",
                "hf_token: yaml-hf",
                "temperature: 0.7",
                "output_dir: yaml-out",
            ]
        ),
        encoding="utf-8",
    )

    env = {
        "OPENAI_API_KEY": "env-key",
        "OPENAI_BASE_URL": "http://env-host:8000/v1",
        "HF_TOKEN": "env-hf",
    }
    cli_overrides = {
        "model": "cli-model",
        "api_key": "cli-key",
        "temperature": None,  # Omitted CLI flag must not override YAML
        "output_dir": tmp_path / "cli-out",
    }

    cfg = load_config(cli_overrides=cli_overrides, yaml_path=yaml_path, env=env)

    assert cfg.dataset == "yaml-dataset"
    assert cfg.model == "cli-model"
    assert cfg.api_key == "cli-key"
    assert cfg.base_url == "http://env-host:8000/v1"
    assert cfg.hf_token == "env-hf"
    assert cfg.temperature == 0.7
    assert cfg.output_dir == tmp_path / "cli-out"
    assert cfg.max_concurrency == 16  # Code default
    assert cfg.planner_max_tokens == 8192
    assert cfg.augmenter_max_tokens == 16384


def test_extra_forbid_rejects_unknown_keys(tmp_path: Path) -> None:
    yaml_path = tmp_path / "bad.yaml"
    yaml_path.write_text(
        "dataset: x\nmodel: m\noutput_dir: out\nunknown_legacy_key: 123\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_config(yaml_path=yaml_path, env={})


def test_extra_body_parsing_and_validation(tmp_path: Path) -> None:
    cfg = AugmentationConfig(
        dataset="local.jsonl",
        model="qwen3",
        output_dir=tmp_path / "out",
        extra_body='{"chat_template_kwargs": {"enable_thinking": false}}',
    )
    assert cfg.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}

    with pytest.raises(ValidationError):
        AugmentationConfig(
            dataset="local.jsonl",
            model="qwen3",
            output_dir=tmp_path / "out",
            extra_body='["not-an-object"]',
        )


def test_secret_redaction_and_repr_safety(tmp_path: Path) -> None:
    cfg = AugmentationConfig(
        dataset="local.jsonl",
        model="teacher",
        output_dir=tmp_path / "out",
        api_key="super-secret-openai-key",
        hf_token="hf_secret_token",
    )
    assert "super-secret-openai-key" not in repr(cfg)
    assert "hf_secret_token" not in repr(cfg)

    redacted = redact_config(cfg)
    assert redacted["api_key"] == "***REDACTED***"
    assert redacted["hf_token"] == "***REDACTED***"
    assert redacted["output_dir"] == str(tmp_path / "out")


def test_hub_push_and_model_exemptions(tmp_path: Path) -> None:
    # dry_run and export_only allow model=None; export_only allows dataset=None
    dry = AugmentationConfig(dataset="local.jsonl", dry_run=True, output_dir=tmp_path / "out")
    assert dry.model is None

    exp = AugmentationConfig(export_only=True, output_dir=tmp_path / "out")
    assert exp.dataset is None and exp.model is None

    # Non-dry, non-export requires model
    with pytest.raises(ValidationError):
        AugmentationConfig(dataset="local.jsonl", output_dir=tmp_path / "out")

    # hub_repo == dataset rejected
    with pytest.raises(ValidationError):
        AugmentationConfig(
            dataset="org/seed",
            model="m",
            output_dir=tmp_path / "out",
            push_to_hub=True,
            hub_repo="org/seed",
        )

    # push_to_hub rejected with export_format='jsonl'
    with pytest.raises(ValidationError):
        AugmentationConfig(
            dataset="org/seed",
            model="m",
            output_dir=tmp_path / "out",
            export_format="jsonl",
            push_to_hub=True,
            hub_repo="org/conv",
        )


def test_mode_flag_mutual_exclusions_and_implications(tmp_path: Path) -> None:
    cfg = AugmentationConfig(
        dataset="local.jsonl",
        model="m",
        output_dir=tmp_path / "out",
        retry_failed=True,
    )
    assert cfg.resume is True

    with pytest.raises(ValidationError):
        AugmentationConfig(
            dataset="local.jsonl",
            model="m",
            output_dir=tmp_path / "out",
            overwrite=True,
            resume=True,
        )

    with pytest.raises(ValidationError):
        AugmentationConfig(
            dataset="local.jsonl",
            model="m",
            output_dir=tmp_path / "out",
            export_only=True,
            dry_run=True,
        )

    with pytest.raises(ValidationError):
        AugmentationConfig(
            dataset="local.jsonl",
            model="m",
            output_dir=tmp_path / "out",
            force_resume=True,
        )


def test_config_fingerprint_determinism_and_sensitivity(tmp_path: Path) -> None:
    cfg1 = AugmentationConfig(
        dataset="d.jsonl",
        model="m1",
        output_dir=tmp_path / "out1",
        api_key="k1",
        max_concurrency=4,
    )
    cfg2 = AugmentationConfig(
        dataset="d.jsonl",
        model="m1",
        output_dir=tmp_path / "out2",
        api_key="k2",
        max_concurrency=32,
    )
    cfg3 = AugmentationConfig(
        dataset="d.jsonl",
        model="m2",
        output_dir=tmp_path / "out1",
    )

    fp1 = compute_config_fingerprint(cfg1, "redsage-conv-v1")
    fp2 = compute_config_fingerprint(cfg2, "redsage-conv-v1")
    fp3 = compute_config_fingerprint(cfg3, "redsage-conv-v1")

    assert fp1 == fp2  # api_key, output_dir, max_concurrency do not alter fingerprint
    assert fp1 != fp3  # model changes fingerprint
    assert fp1 != compute_config_fingerprint(cfg1, "redsage-conv-v2")

    # temperature and extra_body must affect the resume fingerprint, independent of key order
    cfg_temp = cfg1.model_copy(update={"temperature": 0.2})
    assert fp1 != compute_config_fingerprint(cfg_temp, "redsage-conv-v1")

    cfg_eb1 = cfg1.model_copy(update={"extra_body": {"b": 2, "a": {"y": 1, "x": 0}}})
    cfg_eb2 = cfg1.model_copy(update={"extra_body": {"a": {"x": 0, "y": 1}, "b": 2}})
    fp_eb1 = compute_config_fingerprint(cfg_eb1, "redsage-conv-v1")
    fp_eb2 = compute_config_fingerprint(cfg_eb2, "redsage-conv-v1")
    assert fp_eb1 == fp_eb2
    assert fp1 != fp_eb1


def test_validation_error_hides_credentials(tmp_path: Path) -> None:
    secret_api = "sk-super-secret-api-value"
    secret_hf = "hf_super_secret_token_value"
    with pytest.raises(ValidationError) as exc_info:
        load_config(
            cli_overrides={"dataset": "local.jsonl", "output_dir": tmp_path / "out"},
            env={"OPENAI_API_KEY": secret_api, "HF_TOKEN": secret_hf},
        )
    err_text = str(exc_info.value)
    assert secret_api not in err_text
    assert secret_hf not in err_text
