"""Mocked end-to-end tests for ConversationPipeline and CLI."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pyarrow.parquet as pq
import pytest

from agentic_augmentation.cli import build_parser, main
from agentic_augmentation.config import AugmentationConfig
from agentic_augmentation.llm import (
    ContextOverflowError,
    EmptyResponseError,
    LLMResponse,
    NonRetryableLLMError,
    RetryableTransportError,
)
from agentic_augmentation.pipeline import ConversationPipeline
from agentic_augmentation.storage import REDSAGE_CONV_SCHEMA

_VALID_PLANNER_JSON = json.dumps(
    {
        "skill_sets": [
            {
                "name": "Network Discovery",
                "augmentation_types": [
                    {"type": "PlanOne", "description": "First plan."},
                    {"type": "PlanTwo", "description": "Second plan."},
                ],
            }
        ]
    }
)


def _valid_dialogue(title: str) -> str:
    return (
        "<|start|>\n"
        f"<|title|>: {title}\n"
        "<|system|>: You are a helpful cybersecurity assistant.\n"
        "<|user|>: Explain this security concept.\n"
        "<|assistant|>: Here is a detailed explanation with **NIST** guidance.\n"
        "<|end|>"
    )


class _ScriptedLLM:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    async def preflight_check(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def complete(
        self,
        messages: Sequence[Mapping[str, str]],
        max_tokens: int,
        temperature: float,
        extra_body: Mapping[str, Any] | None = None,
    ) -> LLMResponse:
        call = {
            "messages": list(messages),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "extra_body": extra_body,
        }
        self.calls.append(call)
        return self._handler(call)


async def test_pipeline_e2e_partial_failure_isolation_resume_and_retry_failed(
    sample_seed_jsonl: Path,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "run_out"
    attempt_state = {"fail_plan_two": True, "fail_stage1_second_seed": True}

    def scripted_handler(call: dict[str, Any]) -> LLMResponse:
        sys_msg = call["messages"][0]["content"]
        user_msg = call["messages"][1]["content"]
        if "Augmentation Type Planner Agent" in sys_msg:
            # First run fails Stage 1 on second seed (seed_ssrf_mitigations) with retryable truncation
            if attempt_state["fail_stage1_second_seed"] and "SSRF" in user_msg:
                return LLMResponse(
                    content="{truncated",
                    finish_reason="length",
                    prompt_tokens=50,
                    completion_tokens=40,
                    latency_ms=5.0,
                )
            return LLMResponse(
                content=_VALID_PLANNER_JSON,
                finish_reason="stop",
                prompt_tokens=60,
                completion_tokens=30,
                latency_ms=5.0,
            )

        # Stage 2 Augmenter: fail PlanTwo on first run, succeed PlanOne
        if "PlanTwo" in user_msg and attempt_state["fail_plan_two"]:
            return LLMResponse(
                content="<|start|>\n<|title|>: Broken\n<|user|>: missing system\n<|end|>",
                finish_reason="stop",
                prompt_tokens=70,
                completion_tokens=20,
                latency_ms=5.0,
            )
        return LLMResponse(
            content=_valid_dialogue("Grounded Security Dialogue"),
            finish_reason="stop",
            prompt_tokens=80,
            completion_tokens=100,
            latency_ms=6.0,
        )

    cfg1 = AugmentationConfig(
        dataset=str(sample_seed_jsonl),
        model="mock-teacher",
        output_dir=out_dir,
        max_retries=1,
        max_concurrency=2,
    )
    llm1 = _ScriptedLLM(scripted_handler)
    code1 = await ConversationPipeline(cfg1, llm_client=llm1).run()
    assert code1 == 2  # Partial failure exit code

    summary1 = json.loads((out_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary1["status"] == "completed"
    assert summary1["stage1_plans_succeeded"] == 1
    assert summary1["stage1_plans_failed"] == 1
    assert summary1["stage2_plans_succeeded"] == 1  # PlanOne succeeded despite PlanTwo failing!
    assert summary1["stage2_plans_failed"] == 1
    assert summary1["conversations_exported"] == 1

    # Resume WITHOUT --retry-failed should skip failed items and make 0 LLM calls
    llm_resume_only = _ScriptedLLM(scripted_handler)
    cfg_resume = AugmentationConfig(
        dataset=str(sample_seed_jsonl),
        model="mock-teacher",
        output_dir=out_dir,
        resume=True,
    )
    code_resume = await ConversationPipeline(cfg_resume, llm_client=llm_resume_only).run()
    assert code_resume == 2
    assert len(llm_resume_only.calls) == 0

    # --retry-failed with failures fixed re-runs failed Stage 1 + feeds Stage 2 + retries failed PlanTwo
    attempt_state["fail_plan_two"] = False
    attempt_state["fail_stage1_second_seed"] = False
    llm_retry = _ScriptedLLM(scripted_handler)
    cfg_retry = AugmentationConfig(
        dataset=str(sample_seed_jsonl),
        model="mock-teacher",
        output_dir=out_dir,
        retry_failed=True,
    )
    code_retry = await ConversationPipeline(cfg_retry, llm_client=llm_retry).run()
    assert code_retry == 0

    summary2 = json.loads((out_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary2["stage1_plans_succeeded"] == 2
    assert summary2["stage1_plans_failed"] == 0
    assert summary2["stage2_plans_succeeded"] == 4
    assert summary2["stage2_plans_failed"] == 0
    assert summary2["conversations_exported"] == 4

    exported_table = pq.read_table(out_dir / "export" / "redsage_conv-00000.parquet")
    assert exported_table.schema.equals(REDSAGE_CONV_SCHEMA)
    assert exported_table.num_rows == 4


async def test_pipeline_circuit_breaker_abort(
    sample_seed_jsonl: Path,
    tmp_path: Path,
) -> None:
    def failing_handler(_call: dict[str, Any]) -> LLMResponse:
        raise RetryableTransportError("connection lost", http_status=503)

    cfg = AugmentationConfig(
        dataset=str(sample_seed_jsonl),
        model="mock-teacher",
        output_dir=tmp_path / "abort_out",
        consecutive_error_limit=2,
        max_concurrency=1,
    )
    code = await ConversationPipeline(cfg, llm_client=_ScriptedLLM(failing_handler)).run()
    assert code == 1
    summary = json.loads((cfg.output_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "aborted"


def test_cli_dry_run_no_disk_no_network_and_export_only(
    sample_seed_jsonl: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # --help smoke test
    parser = build_parser()
    assert "--dataset" in parser.format_help()

    dry_out = tmp_path / "never_created"
    with patch("agentic_augmentation.pipeline.AsyncLLMClient") as mock_llm_cls:
        rc = main(
            [
                "--dataset",
                str(sample_seed_jsonl),
                "--output-dir",
                str(dry_out),
                "--dry-run",
            ]
        )
    assert rc == 0
    mock_llm_cls.assert_not_called()
    assert not dry_out.exists()
    captured = capsys.readouterr().out
    assert "RedSage-Conv Dry Run" in captured
    assert "Total chunks:" in captured

    # Subsequent real run in dry_out succeeds; test --export-only without --model
    def ok_handler(call: dict[str, Any]) -> LLMResponse:
        if "Augmentation Type Planner Agent" in call["messages"][0]["content"]:
            return LLMResponse(_VALID_PLANNER_JSON, "stop", 10, 10, 1.0)
        return LLMResponse(_valid_dialogue("CLI Export Test"), "stop", 10, 10, 1.0)

    mock_client = _ScriptedLLM(ok_handler)
    with patch("agentic_augmentation.pipeline.AsyncLLMClient", return_value=mock_client):
        rc_run = main(
            [
                "--dataset",
                str(sample_seed_jsonl),
                "--model",
                "mock-teacher",
                "--limit",
                "1",
                "--output-dir",
                str(dry_out),
            ]
        )
    assert rc_run == 0
    assert (dry_out / "state.db").is_file()

    # Running again without --resume or --overwrite fails fast with code 1
    rc_dup = main(
        [
            "--dataset",
            str(sample_seed_jsonl),
            "--model",
            "mock-teacher",
            "--output-dir",
            str(dry_out),
        ]
    )
    assert rc_dup == 1

    # --export-only succeeds without --model or --dataset
    rc_exp = main(
        [
            "--export-only",
            "--export-format",
            "both",
            "--output-dir",
            str(dry_out),
        ]
    )
    assert rc_exp == 0
    assert (dry_out / "export" / "redsage_conv.jsonl").is_file()

    # --overwrite clears existing artifacts and starts fresh
    with patch("agentic_augmentation.pipeline.AsyncLLMClient", return_value=_ScriptedLLM(ok_handler)):
        rc_overwrite = main(
            [
                "--dataset",
                str(sample_seed_jsonl),
                "--model",
                "mock-teacher",
                "--limit",
                "1",
                "--overwrite",
                "--output-dir",
                str(dry_out),
            ]
        )
    assert rc_overwrite == 0


async def test_pipeline_error_classes_empty_response_content_filter_and_hub_push(
    tmp_path: Path,
) -> None:
    seed_file = tmp_path / "four_seeds.jsonl"
    rows = [
        {"id": "s1", "content": "Seed one overflow"},
        {"id": "s2", "content": "Seed two policy 400"},
        {"id": "s3", "content": "Seed three content filter"},
        {"id": "s4", "content": "Seed four empty then success"},
    ]
    seed_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    s4_state = {"calls": 0}

    def multi_handler(call: dict[str, Any]) -> LLMResponse:
        sys_msg = call["messages"][0]["content"]
        user_msg = call["messages"][1]["content"]
        if "Augmentation Type Planner Agent" in sys_msg:
            if "Seed one" in user_msg:
                raise ContextOverflowError("too many tokens", http_status=400)
            if "Seed two" in user_msg:
                raise NonRetryableLLMError("forbidden", http_status=403)
            if "Seed three" in user_msg:
                return LLMResponse("", "content_filter", 10, 0, 1.0)
            s4_state["calls"] += 1
            if s4_state["calls"] == 1:
                raise EmptyResponseError("empty choices")
            return LLMResponse(_VALID_PLANNER_JSON, "stop", 20, 20, 2.0)

        return LLMResponse(_valid_dialogue("Seed Four Dialogue"), "stop", 30, 40, 3.0)

    out_dir = tmp_path / "err_out"
    cfg = AugmentationConfig(
        dataset=str(seed_file),
        model="mock-teacher",
        output_dir=out_dir,
        max_retries=1,
        max_concurrency=1,
        push_to_hub=True,
        hub_repo="RISys-Lab/RedSage-Conv-Test",
        hub_config_name="smoke",
        hf_token="hf_test_token",
    )

    with patch("agentic_augmentation.pipeline.push_parquet_dir_to_hub") as mock_push:
        rc = await ConversationPipeline(cfg, llm_client=_ScriptedLLM(multi_handler)).run()

    assert rc == 2
    mock_push.assert_called_once()
    summary = json.loads((out_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["failures_by_class"] == {
        "client_error": 1,
        "content_filter": 1,
        "context_overflow": 1,
    }
    assert summary["conversations_exported"] == 2


def test_pipeline_and_cli_handle_preflight_llm_errors_cleanly(
    sample_seed_jsonl: Path,
    tmp_path: Path,
) -> None:
    import asyncio

    class _FailingPreflightLLM(_ScriptedLLM):
        def __init__(self, exc: Exception) -> None:
            super().__init__(lambda _c: LLMResponse("", "stop", 0, 0, 0.0))
            self._exc = exc

        async def preflight_check(self) -> None:
            raise self._exc

    # NonRetryableLLMError during preflight -> exit 1 with aborted run_summary.json
    out_auth = tmp_path / "preflight_auth"
    cfg_auth = AugmentationConfig(
        dataset=str(sample_seed_jsonl),
        model="mock-teacher",
        output_dir=out_auth,
    )
    rc_auth = asyncio.run(
        ConversationPipeline(
            cfg_auth,
            llm_client=_FailingPreflightLLM(NonRetryableLLMError("invalid key", http_status=401)),
        ).run()
    )
    assert rc_auth == 1
    assert json.loads((out_auth / "run_summary.json").read_text(encoding="utf-8"))["status"] == "aborted"

    # RetryableTransportError during preflight via cli.main -> exit 1 without traceback
    out_conn = tmp_path / "preflight_conn"
    failing_conn = _FailingPreflightLLM(RetryableTransportError("connection refused"))
    with patch("agentic_augmentation.pipeline.AsyncLLMClient", return_value=failing_conn):
        rc_cli = main(
            [
                "--dataset",
                str(sample_seed_jsonl),
                "--model",
                "mock-teacher",
                "--output-dir",
                str(out_conn),
            ]
        )
    assert rc_cli == 1
    assert json.loads((out_conn / "run_summary.json").read_text(encoding="utf-8"))["status"] == "aborted"

    # --resume and --retry-failed must fail fast when state.db does not exist
    missing_dir = tmp_path / "missing_resume_dir"
    with patch("agentic_augmentation.pipeline.AsyncLLMClient") as mock_llm_cls:
        rc_missing_resume = main(
            [
                "--dataset",
                str(sample_seed_jsonl),
                "--model",
                "mock-teacher",
                "--resume",
                "--output-dir",
                str(missing_dir),
            ]
        )
        rc_missing_retry = main(
            [
                "--dataset",
                str(sample_seed_jsonl),
                "--model",
                "mock-teacher",
                "--retry-failed",
                "--output-dir",
                str(missing_dir),
            ]
        )
    assert rc_missing_resume == 1
    assert rc_missing_retry == 1
    assert not missing_dir.exists()
    mock_llm_cls.assert_not_called()


def test_export_only_push_to_hub_guards_against_source_dataset_overwrite(
    sample_seed_jsonl: Path,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "export_guard_out"

    def ok_handler(call: dict[str, Any]) -> LLMResponse:
        if "Augmentation Type Planner Agent" in call["messages"][0]["content"]:
            return LLMResponse(_VALID_PLANNER_JSON, "stop", 10, 10, 1.0)
        return LLMResponse(_valid_dialogue("Hub Guard Test"), "stop", 10, 10, 1.0)

    with patch("agentic_augmentation.pipeline.AsyncLLMClient", return_value=_ScriptedLLM(ok_handler)):
        assert (
            main(
                [
                    "--dataset",
                    str(sample_seed_jsonl),
                    "--model",
                    "mock-teacher",
                    "--limit",
                    "1",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            == 0
        )

    # Matching hub_repo == original manifest dataset must fail with exit 1 without uploading
    with patch("agentic_augmentation.pipeline.push_parquet_dir_to_hub") as mock_push:
        rc_same = main(
            [
                "--export-only",
                "--push-to-hub",
                "--hub-repo",
                str(sample_seed_jsonl),
                "--hf-token",
                "hf_test_token",
                "--output-dir",
                str(out_dir),
            ]
        )
    assert rc_same == 1
    mock_push.assert_not_called()

    # Separate hub_repo succeeds
    with patch("agentic_augmentation.pipeline.push_parquet_dir_to_hub") as mock_push:
        rc_diff = main(
            [
                "--export-only",
                "--push-to-hub",
                "--hub-repo",
                "RISys-Lab/RedSage-Conv-Separate",
                "--hf-token",
                "hf_test_token",
                "--output-dir",
                str(out_dir),
            ]
        )
    assert rc_diff == 0
    mock_push.assert_called_once()

    # Missing run_manifest.json prevents unverified --push-to-hub during --export-only
    (out_dir / "run_manifest.json").unlink()
    with patch("agentic_augmentation.pipeline.push_parquet_dir_to_hub") as mock_push:
        rc_no_manifest = main(
            [
                "--export-only",
                "--push-to-hub",
                "--hub-repo",
                "RISys-Lab/RedSage-Conv-Separate",
                "--hf-token",
                "hf_test_token",
                "--output-dir",
                str(out_dir),
            ]
        )
    assert rc_no_manifest == 1
    mock_push.assert_not_called()


async def test_pipeline_bounded_worker_pool_and_shutdown_stops_queued_work(
    sample_seed_jsonl: Path,
    tmp_path: Path,
) -> None:
    import asyncio
    import os
    import signal

    out_dir = tmp_path / "shutdown_out"
    active = 0
    max_active = 0
    stage2_calls = 0

    class _BoundedSlowLLM(_ScriptedLLM):
        async def complete(
            self,
            messages: Sequence[Mapping[str, str]],
            max_tokens: int,
            temperature: float,
            extra_body: Mapping[str, Any] | None = None,
        ) -> LLMResponse:
            nonlocal active, max_active, stage2_calls
            active += 1
            max_active = max(max_active, active)
            try:
                sys_msg = messages[0]["content"]
                if "Augmentation Type Planner Agent" in sys_msg:
                    return LLMResponse(_VALID_PLANNER_JSON, "stop", 10, 10, 1.0)
                stage2_calls += 1
                if stage2_calls == 1:
                    # Trigger SIGINT on first Stage 2 call so remaining queued plans do not launch
                    os.kill(os.getpid(), signal.SIGINT)
                    await asyncio.sleep(0.05)
                return LLMResponse(_valid_dialogue("Interrupted Test"), "stop", 10, 10, 1.0)
            finally:
                active -= 1

    cfg = AugmentationConfig(
        dataset=str(sample_seed_jsonl),
        model="mock-teacher",
        output_dir=out_dir,
        max_concurrency=1,
    )
    rc = await ConversationPipeline(cfg, llm_client=_BoundedSlowLLM(lambda _c: None)).run()
    assert rc == 130
    assert max_active == 1
    assert stage2_calls == 1
    summary = json.loads((out_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "interrupted"
