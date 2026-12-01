"""Unit tests for AsyncLLMClient, RunStore SQLite WAL persistence, Parquet/JSONL export, and Hub push."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from openai import APIConnectionError, APIStatusError, APITimeoutError

from agentic_augmentation.chunking import SeedChunk, build_token_counter
from agentic_augmentation.config import AugmentationConfig
from agentic_augmentation.ingestion import IngestionStats
from agentic_augmentation.llm import (
    AsyncLLMClient,
    ContextOverflowError,
    EmptyResponseError,
    NonRetryableLLMError,
    RetryableTransportError,
    resolve_api_key,
)
from agentic_augmentation.parser import AugmentationPlanItem, Message, ParsedConversation
from agentic_augmentation.storage import (
    REDSAGE_CONV_SCHEMA,
    RunStore,
    export_redsage_conv,
    push_parquet_dir_to_hub,
    resolve_hf_token,
)


def _fake_request() -> Any:
    return SimpleNamespace(url="http://localhost:8000/v1/chat/completions", headers={})


def _status_error(status_code: int, message: str, body: object = None) -> APIStatusError:
    req = _fake_request()
    resp = SimpleNamespace(
        status_code=status_code,
        request=req,
        headers={},
        history=[],
        next_request=None,
    )
    return APIStatusError(message=message, response=resp, body=body)


def test_resolve_api_key_localhost_vs_remote(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert resolve_api_key("http://localhost:8000/v1", None) == "EMPTY"
    assert resolve_api_key("http://127.0.0.1:8000/v1", None) == "EMPTY"
    assert resolve_api_key("http://[::1]:8000/v1", None) == "EMPTY"
    assert resolve_api_key("https://api.example.com/v1", "sk-explicit") == "sk-explicit"

    with pytest.raises(ValueError, match="API key is required"):
        resolve_api_key("https://api.example.com/v1", None)


async def test_async_llm_client_success_null_guards_and_error_classification() -> None:
    mock_openai = MagicMock()
    mock_openai.close = AsyncMock()
    mock_openai.models = MagicMock()
    mock_openai.models.list = AsyncMock(
        return_value=SimpleNamespace(data=[SimpleNamespace(id="teacher-70b")])
    )

    ok_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="hello"), finish_reason="stop")],
        usage=None,  # usage=None must default to 0
    )
    mock_openai.chat = MagicMock()
    mock_openai.chat.completions = MagicMock()
    mock_openai.chat.completions.create = AsyncMock(return_value=ok_resp)

    async with AsyncLLMClient(
        base_url="http://localhost:8000/v1",
        model="teacher-70b",
        client=mock_openai,
    ) as llm:
        await llm.preflight_check()
        res = await llm.complete(
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=128,
            temperature=0.5,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        assert res.content == "hello"
        assert res.prompt_tokens == 0
        assert res.completion_tokens == 0

        # Empty choices -> EmptyResponseError
        mock_openai.chat.completions.create = AsyncMock(return_value=SimpleNamespace(choices=[]))
        with pytest.raises(EmptyResponseError):
            await llm.complete([{"role": "user", "content": "hi"}], 64, 0.5)

        # None content with stop -> EmptyResponseError
        mock_openai.chat.completions.create = AsyncMock(
            return_value=SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=None), finish_reason="stop")]
            )
        )
        with pytest.raises(EmptyResponseError):
            await llm.complete([{"role": "user", "content": "hi"}], 64, 0.5)

        # None content with content_filter or length preserves finish_reason and usage tokens
        for reason in ("content_filter", "length"):
            mock_openai.chat.completions.create = AsyncMock(
                return_value=SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=None), finish_reason=reason)],
                    usage=SimpleNamespace(prompt_tokens=42, completion_tokens=17),
                )
            )
            norm_res = await llm.complete([{"role": "user", "content": "hi"}], 64, 0.5)
            assert norm_res.content == ""
            assert norm_res.finish_reason == reason
            assert norm_res.prompt_tokens == 42
            assert norm_res.completion_tokens == 17

        # HTTP 400 context overflow vs HTTP 400 policy vs 401 vs 429 vs timeout
        mock_openai.chat.completions.create = AsyncMock(
            side_effect=_status_error(400, "maximum context length exceeded", {"error": "too many tokens"})
        )
        with pytest.raises(ContextOverflowError):
            await llm.complete([{"role": "user", "content": "hi"}], 64, 0.5)

        mock_openai.chat.completions.create = AsyncMock(
            side_effect=_status_error(400, "policy violation")
        )
        with pytest.raises(NonRetryableLLMError):
            await llm.complete([{"role": "user", "content": "hi"}], 64, 0.5)

        mock_openai.chat.completions.create = AsyncMock(
            side_effect=_status_error(401, "unauthorized")
        )
        with pytest.raises(NonRetryableLLMError):
            await llm.complete([{"role": "user", "content": "hi"}], 64, 0.5)

        mock_openai.chat.completions.create = AsyncMock(
            side_effect=_status_error(429, "rate limit")
        )
        with pytest.raises(RetryableTransportError):
            await llm.complete([{"role": "user", "content": "hi"}], 64, 0.5)

        req = _fake_request()
        mock_openai.chat.completions.create = AsyncMock(side_effect=APITimeoutError(request=req))
        with pytest.raises(RetryableTransportError):
            await llm.complete([{"role": "user", "content": "hi"}], 64, 0.5)

        mock_openai.chat.completions.create = AsyncMock(side_effect=APIConnectionError(request=req))
        with pytest.raises(RetryableTransportError):
            await llm.complete([{"role": "user", "content": "hi"}], 64, 0.5)

    mock_openai.close.assert_awaited_once()


def test_run_store_stage_persistence_fingerprint_and_parquet_export(tmp_path: Path) -> None:
    count_tokens, _ = build_token_counter(None)
    cfg = AugmentationConfig(
        dataset="local.jsonl",
        model="teacher",
        output_dir=tmp_path / "run",
    )
    store = RunStore(cfg.output_dir)
    try:
        store.verify_or_write_manifest(
            cfg=cfg,
            prompt_version="redsage-conv-v1",
            tokenizer_label="tiktoken:gpt2",
            effective_chunk_budget=16000,
            config_fingerprint="fp-abc",
        )

        # Fingerprint mismatch fails on resume unless force_resume=True
        resume_cfg = AugmentationConfig(
            dataset="local.jsonl",
            model="teacher",
            output_dir=cfg.output_dir,
            resume=True,
        )
        with pytest.raises(ValueError, match="fingerprint mismatch"):
            store.verify_or_write_manifest(
                cfg=resume_cfg,
                prompt_version="redsage-conv-v1",
                tokenizer_label="tiktoken:gpt2",
                effective_chunk_budget=16000,
                config_fingerprint="fp-different",
            )

        force_cfg = AugmentationConfig(
            dataset="local.jsonl",
            model="teacher",
            output_dir=cfg.output_dir,
            resume=True,
            force_resume=True,
        )
        store.verify_or_write_manifest(
            cfg=force_cfg,
            prompt_version="redsage-conv-v1",
            tokenizer_label="tiktoken:gpt2",
            effective_chunk_budget=16000,
            config_fingerprint="fp-different",
        )

        # 0-row export writes valid empty Parquet with exact schema
        empty_stats = export_redsage_conv(store, export_format="both")
        assert empty_stats.conversations_exported == 0
        assert len(empty_stats.parquet_files) == 1
        empty_table = pq.read_table(empty_stats.parquet_files[0])
        assert empty_table.num_rows == 0
        assert empty_table.schema.equals(REDSAGE_CONV_SCHEMA)

        # Stage 0 idempotency + Stage 1/2 UPSERT clearing prior failure + cumulative tokens
        chunk0 = SeedChunk(
            chunk_id="seedA::c0",
            seed_id="seedA",
            chunk_idx=0,
            title="Seed A",
            type="Tools",
            source="unit",
            text_column="refined_content",
            seed_data="# Seed A\nChunk 0 content",
            chunk_tokens=10,
        )
        chunk1 = SeedChunk(
            chunk_id="seedA::c1",
            seed_id="seedA",
            chunk_idx=1,
            title="Seed A",
            type="Tools",
            source="unit",
            text_column="refined_content",
            seed_data="# Seed A\nChunk 1 content",
            chunk_tokens=10,
        )
        ing_stats = IngestionStats(total_rows=1, loaded=1, skipped_empty=0, column_counts={"refined_content": 1})
        store.save_stage0([chunk0, chunk1], ing_stats)
        store.save_stage0([chunk0, chunk1], ing_stats)  # Idempotent repeat
        assert store.is_stage0_complete() is True

        plan_a = AugmentationPlanItem(title="Skill", type="Walkthrough", description="Walk through")
        plan_b = AugmentationPlanItem(title="Skill", type="Troubleshooting", description="Debug errors")

        store.record_failure(
            stage="stage1",
            chunk_id=chunk0.chunk_id,
            plan_idx=-1,
            seed_id=chunk0.seed_id,
            chunk_idx=0,
            attempts=1,
            error_class="validation_error",
            http_status=None,
            finish_reason="stop",
            validation_errors=["bad json"],
            raw_snippet="{",
            prompt_tokens=100,
            completion_tokens=20,
            retryable=True,
        )
        # Retry succeeds -> failure deleted, prior 100/20 tokens added to 110/30
        store.save_stage1_plan(chunk0, [plan_a, plan_b], prompt_tokens=110, completion_tokens=30, latency_ms=12.5)
        store.save_stage1_plan(chunk1, [plan_a], prompt_tokens=90, completion_tokens=25, latency_ms=10.0)
        assert store.count_failures() == 0

        pending_s2 = store.get_pending_stage2_tasks(retry_failed=False)
        assert [(t.chunk_id, t.plan_idx) for t in pending_s2] == [
            ("seedA::c0", 0),
            ("seedA::c0", 1),
            ("seedA::c1", 0),
        ]

        block1 = ParsedConversation(
            conv_title="Conv 1",
            conversations=[
                Message(role="system", content="You are an expert."),
                Message(role="user", content="Q1"),
                Message(role="assistant", content="A1"),
            ],
        )
        block2 = ParsedConversation(
            conv_title="Conv 2",
            conversations=[
                Message(role="system", content="You are an expert."),
                Message(role="user", content="Q2"),
                Message(role="assistant", content="A2"),
            ],
        )
        store.save_stage2_conversation(pending_s2[0], [block1, block2], count_tokens, 200, 80, 50.0)
        store.save_stage2_conversation(pending_s2[2], [block1], count_tokens, 150, 60, 40.0)

        # Create a stale shard file to verify export cleans stale shards
        stale_shard = store.export_dir / "redsage_conv-99999.parquet"
        stale_shard.write_bytes(b"stale")

        export_stats = export_redsage_conv(store, export_format="both", batch_size=2, max_shard_rows=2)
        assert not stale_shard.exists()
        assert export_stats.conversations_exported == 3
        assert len(export_stats.parquet_files) == 2

        tables = [pq.read_table(p) for p in export_stats.parquet_files]
        combined = pa.concat_tables(tables)
        assert combined.schema.equals(REDSAGE_CONV_SCHEMA)
        rows = combined.to_pylist()
        assert [r["id"] for r in rows] == ["seedA--1", "seedA--2", "seedA--3"]
        assert all(r["conv_turns"] == len(r["conversations"]) for r in rows)
        assert all(r["conv_tokens"] > 0 for r in rows)
        assert export_stats.jsonl_file is not None
        assert len(export_stats.jsonl_file.read_text(encoding="utf-8").splitlines()) == 3

        summary = store.write_summary(
            status="completed",
            elapsed_seconds=1.23,
            conversations_exported=export_stats.conversations_exported,
        )
        assert summary["tokens"]["stage1_prompt"] == 100 + 110 + 90
        assert summary["tokens"]["stage1_completion"] == 20 + 30 + 25
        assert summary["tokens"]["stage2_prompt"] == 350
    finally:
        store.close()


def test_push_parquet_dir_to_hub_and_token_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_env_token")
    assert resolve_hf_token(None) == "hf_env_token"
    assert resolve_hf_token("hf_cli_token") == "hf_cli_token"

    with patch("agentic_augmentation.storage.HfApi") as mock_api_cls:
        api_instance = mock_api_cls.return_value
        push_parquet_dir_to_hub(
            export_dir=tmp_path,
            repo_id="RISys-Lab/RedSage-Conv-Test",
            config_name="cybersecurity_tools_cli",
            private=True,
            token="hf_cli_token",
        )
        mock_api_cls.assert_called_once_with(token="hf_cli_token")
        api_instance.create_repo.assert_called_once_with(
            repo_id="RISys-Lab/RedSage-Conv-Test",
            repo_type="dataset",
            private=True,
            exist_ok=True,
        )
        api_instance.upload_folder.assert_called_once()
        _, kwargs = api_instance.upload_folder.call_args
        assert kwargs["path_in_repo"] == "data/cybersecurity_tools_cli"
        assert kwargs["allow_patterns"] == ["*.parquet"]
        assert kwargs["delete_patterns"] == ["redsage_conv-*.parquet"]
