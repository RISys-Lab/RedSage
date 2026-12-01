"""End-to-end async Stage 0 -> 1 -> 2 -> 3 pipeline orchestrator."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
import sys
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import TypeVar

from tqdm import tqdm

from agentic_augmentation.chunking import (
    SeedChunk,
    build_token_counter,
    chunk_seed_document,
    compute_effective_chunk_budget,
)
from agentic_augmentation.config import AugmentationConfig, compute_config_fingerprint
from agentic_augmentation.ingestion import load_seed_documents
from agentic_augmentation.llm import (
    AsyncLLMClient,
    ContextOverflowError,
    EmptyResponseError,
    LLMError,
    LLMResponse,
    NonRetryableLLMError,
    RetryableTransportError,
)
from agentic_augmentation.parser import (
    AugmentationPlanItem,
    parse_augmenter_output,
    parse_planner_output,
)
from agentic_augmentation.prompts import (
    AUGMENTER_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    PROMPT_VERSION,
    build_augmenter_messages,
    build_planner_messages,
)
from agentic_augmentation.storage import (
    RunStore,
    Stage2TaskRef,
    export_redsage_conv,
    push_parquet_dir_to_hub,
    resolve_hf_token,
)
from agentic_augmentation.validator import validate_augmenter_response, validate_plans

logger = logging.getLogger(__name__)

_DRAIN_TIMEOUT_SECONDS = 15.0
_LOG_PROGRESS_EVERY = 25
_T = TypeVar("_T")


class CircuitBreakerAbortError(RuntimeError):
    """Raised when consecutive exhausted transport errors hit consecutive_error_limit."""


class PipelineInterruptedError(RuntimeError):
    """Raised when SIGINT or SIGTERM requests graceful shutdown."""


class ConversationPipeline:
    """Orchestrates ingestion, chunking, Stage 1 Planner, Stage 2 Augmenter, and export."""

    def __init__(
        self,
        cfg: AugmentationConfig,
        llm_client: AsyncLLMClient | None = None,
        store: RunStore | None = None,
    ) -> None:
        self.cfg = cfg
        self._injected_llm = llm_client
        self._injected_store = store

    def _tokenizer_label(self) -> str:
        return self.cfg.tokenizer if self.cfg.tokenizer else "tiktoken:gpt2"

    def _compute_budget(self, count_tokens: Callable[[str], int], is_fallback: bool) -> int:
        prompt_overhead = max(
            count_tokens(PLANNER_SYSTEM_PROMPT),
            count_tokens(AUGMENTER_SYSTEM_PROMPT) + 256,
        )
        return compute_effective_chunk_budget(self.cfg, prompt_overhead, is_fallback)

    def _run_dry_run(
        self,
        count_tokens: Callable[[str], int],
        effective_budget: int,
    ) -> int:
        docs, stats = load_seed_documents(self.cfg)
        all_chunks: list[SeedChunk] = []
        for doc in docs:
            all_chunks.extend(
                chunk_seed_document(
                    doc,
                    max_tokens=effective_budget,
                    min_tokens=self.cfg.min_chunk_tokens,
                    count_tokens=count_tokens,
                )
            )

        total_chunk_tokens = sum(c.chunk_tokens for c in all_chunks)
        print("=== RedSage-Conv Dry Run ===")
        print(f"Dataset:                {self.cfg.dataset} ({self.cfg.dataset_config}/{self.cfg.split})")
        print(f"Tokenizer:              {self._tokenizer_label()}")
        print(f"Effective chunk budget: {effective_budget} tokens")
        print(f"Seeds loaded:           {stats.loaded} (skipped empty: {stats.skipped_empty})")
        print(f"Text column counts:     {stats.column_counts}")
        print(f"Total chunks:           {len(all_chunks)} ({total_chunk_tokens} tokens)")

        if all_chunks:
            sample = all_chunks[0]
            planner_msgs = build_planner_messages(sample.seed_data)
            sample_plan = AugmentationPlanItem(
                title="Sample Skill Set",
                type="Sample Augmentation Type",
                description="Transform seed concepts into a guided multi-turn dialogue.",
            )
            augmenter_msgs = build_augmenter_messages(sample.seed_data, sample_plan)
            print("\n--- Sample Stage 1 Planner Prompt (Preview) ---")
            print(f"chunk_id={sample.chunk_id} tokens={sample.chunk_tokens}")
            print(planner_msgs[1]["content"][:400])
            print("\n--- Sample Stage 2 Augmenter User Prompt (Preview) ---")
            print(augmenter_msgs[1]["content"][:400])
        return 0

    async def _run_export_stage(self, store: RunStore) -> int:
        if self.cfg.push_to_hub:
            assert self.cfg.hub_repo is not None
            source_dataset = self.cfg.dataset or store.get_manifest_dataset()
            if not source_dataset:
                raise ValueError(
                    "Refusing --push-to-hub during --export-only: unable to verify source "
                    "dataset provenance from run_manifest.json."
                )
            if self.cfg.hub_repo == source_dataset:
                raise ValueError(
                    f"hub_repo '{self.cfg.hub_repo}' matches the source dataset "
                    f"'{source_dataset}'; refusing to overwrite source data."
                )

        stats = export_redsage_conv(
            store,
            export_format=self.cfg.export_format,
        )
        logger.info(
            "Exported %d conversations (%d Parquet shard(s)%s).",
            stats.conversations_exported,
            len(stats.parquet_files),
            f", jsonl={stats.jsonl_file}" if stats.jsonl_file else "",
        )
        if self.cfg.push_to_hub:
            assert self.cfg.hub_repo is not None
            token = resolve_hf_token(self.cfg.hf_token)
            await asyncio.to_thread(
                push_parquet_dir_to_hub,
                store.export_dir,
                self.cfg.hub_repo,
                self.cfg.hub_config_name,
                self.cfg.hub_private,
                token,
            )
            logger.info(
                "Uploaded Parquet shards to Hugging Face Hub repo '%s' (data/%s).",
                self.cfg.hub_repo,
                self.cfg.hub_config_name,
            )
        return stats.conversations_exported

    async def run(self) -> int:
        """Execute the configured pipeline mode and return CLI exit code (0/1/2/130)."""
        start_time = time.monotonic()
        count_tokens, is_fallback = build_token_counter(self.cfg.tokenizer)
        effective_budget = self._compute_budget(count_tokens, is_fallback)

        if self.cfg.dry_run:
            return self._run_dry_run(count_tokens, effective_budget)

        store = self._injected_store or RunStore(self.cfg.output_dir)
        owns_store = self._injected_store is None

        try:
            if self.cfg.export_only:
                exported_count = await self._run_export_stage(store)
                store.write_summary(
                    status="completed",
                    elapsed_seconds=time.monotonic() - start_time,
                    conversations_exported=exported_count,
                )
                return 0

            assert self.cfg.model is not None
            fingerprint = compute_config_fingerprint(self.cfg, PROMPT_VERSION)
            store.verify_or_write_manifest(
                cfg=self.cfg,
                prompt_version=PROMPT_VERSION,
                tokenizer_label=self._tokenizer_label(),
                effective_chunk_budget=effective_budget,
                config_fingerprint=fingerprint,
            )

            # Stage 0: Ingestion & Chunking (idempotent resume if incomplete)
            if not (self.cfg.resume and store.is_stage0_complete()):
                docs, ingestion_stats = load_seed_documents(self.cfg)
                chunks: list[SeedChunk] = []
                for doc in docs:
                    chunks.extend(
                        chunk_seed_document(
                            doc,
                            max_tokens=effective_budget,
                            min_tokens=self.cfg.min_chunk_tokens,
                            count_tokens=count_tokens,
                        )
                    )
                store.save_stage0(chunks, ingestion_stats)
                logger.info(
                    "Stage 0 complete: loaded=%d seeds, skipped_empty=%d, chunks=%d (budget=%d).",
                    ingestion_stats.loaded,
                    ingestion_stats.skipped_empty,
                    len(chunks),
                    effective_budget,
                )
            else:
                logger.info("Stage 0 skipped (already committed in state.db).")

            # Setup LLM client & signal shutdown event
            shutdown_event = asyncio.Event()
            loop = asyncio.get_running_loop()
            installed_signals: list[signal.Signals] = []
            for sig in (signal.SIGINT, signal.SIGTERM):
                with contextlib.suppress(NotImplementedError, RuntimeError):
                    loop.add_signal_handler(sig, shutdown_event.set)
                    installed_signals.append(sig)

            llm = self._injected_llm or AsyncLLMClient(
                base_url=self.cfg.base_url,
                model=self.cfg.model,
                api_key=self.cfg.api_key,
                timeout=self.cfg.timeout,
                transport_retries=self.cfg.transport_retries,
            )
            owns_llm = self._injected_llm is None

            try:
                if not self.cfg.skip_preflight:
                    await llm.preflight_check()

                semaphore = asyncio.Semaphore(self.cfg.max_concurrency)
                consecutive_transport_errors = 0

                def _note_transport_success() -> None:
                    nonlocal consecutive_transport_errors
                    consecutive_transport_errors = 0

                def _note_transport_failure() -> None:
                    nonlocal consecutive_transport_errors
                    consecutive_transport_errors += 1
                    if consecutive_transport_errors >= self.cfg.consecutive_error_limit:
                        raise CircuitBreakerAbortError(
                            f"Aborting after {consecutive_transport_errors} consecutive "
                            "exhausted transport failures."
                        )

                async def _execute_bounded(
                    items: Sequence[_T],
                    worker_fn: Callable[[_T], Awaitable[None]],
                    desc: str,
                ) -> None:
                    if not items:
                        return
                    total = len(items)
                    item_iter = iter(items)
                    completed = 0
                    disable_tqdm = not sys.stderr.isatty()
                    pbar = tqdm(total=total, desc=desc, disable=disable_tqdm)

                    async def _worker() -> None:
                        nonlocal completed
                        while not shutdown_event.is_set():
                            try:
                                item = next(item_iter)
                            except StopIteration:
                                return
                            await worker_fn(item)
                            if shutdown_event.is_set():
                                return
                            completed += 1
                            pbar.update(1)
                            if completed % _LOG_PROGRESS_EVERY == 0 or completed == total:
                                logger.info("%s progress: %d/%d", desc, completed, total)

                    worker_count = min(self.cfg.max_concurrency, total)
                    workers: set[asyncio.Task[None]] = {
                        asyncio.create_task(_worker()) for _ in range(worker_count)
                    }
                    shutdown_waiter = asyncio.create_task(shutdown_event.wait())
                    try:
                        while workers:
                            done, _ = await asyncio.wait(
                                workers | {shutdown_waiter},
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                            if shutdown_waiter in done:
                                if workers:
                                    _, still_running = await asyncio.wait(
                                        workers,
                                        timeout=_DRAIN_TIMEOUT_SECONDS,
                                    )
                                    for t in still_running:
                                        t.cancel()
                                    if still_running:
                                        await asyncio.gather(
                                            *still_running, return_exceptions=True
                                        )
                                raise PipelineInterruptedError(f"Interrupted during {desc}.")

                            workers -= done
                            for task in done:
                                exc = task.exception()
                                if exc is not None:
                                    for rem in workers:
                                        rem.cancel()
                                    if workers:
                                        await asyncio.gather(*workers, return_exceptions=True)
                                    raise exc
                    finally:
                        shutdown_waiter.cancel()
                        await asyncio.gather(shutdown_waiter, return_exceptions=True)
                        pbar.close()

                async def _run_retryable_call(
                    *,
                    stage: str,
                    chunk_id: str,
                    plan_idx: int,
                    seed_id: str,
                    chunk_idx: int,
                    messages: Sequence[Mapping[str, str]],
                    max_tokens: int,
                    handle_response: Callable[[LLMResponse, int, int], tuple[bool, str, list[str]]],
                ) -> None:
                    """Shared bounded-semaphore + semantic retry + failure persistence loop."""
                    if shutdown_event.is_set():
                        return
                    max_attempts = self.cfg.max_retries + 1
                    prompt_tok_sum = 0
                    comp_tok_sum = 0
                    last_err_class = "validation_error"
                    last_errors: list[str] = []
                    last_finish: str | None = None
                    last_snippet: str | None = None

                    for attempt in range(1, max_attempts + 1):
                        if shutdown_event.is_set():
                            return
                        async with semaphore:
                            if shutdown_event.is_set():
                                return
                            try:
                                resp: LLMResponse = await llm.complete(
                                    messages=messages,
                                    max_tokens=max_tokens,
                                    temperature=self.cfg.temperature,
                                    extra_body=self.cfg.extra_body,
                                )
                            except RetryableTransportError as exc:
                                store.record_failure(
                                    stage=stage,
                                    chunk_id=chunk_id,
                                    plan_idx=plan_idx,
                                    seed_id=seed_id,
                                    chunk_idx=chunk_idx,
                                    attempts=attempt,
                                    error_class="transport_error",
                                    http_status=exc.http_status,
                                    finish_reason=None,
                                    validation_errors=[str(exc)],
                                    raw_snippet=None,
                                    prompt_tokens=prompt_tok_sum,
                                    completion_tokens=comp_tok_sum,
                                    retryable=True,
                                )
                                _note_transport_failure()
                                return
                            except (ContextOverflowError, NonRetryableLLMError) as exc:
                                _note_transport_success()
                                is_overflow = isinstance(exc, ContextOverflowError)
                                store.record_failure(
                                    stage=stage,
                                    chunk_id=chunk_id,
                                    plan_idx=plan_idx,
                                    seed_id=seed_id,
                                    chunk_idx=chunk_idx,
                                    attempts=attempt,
                                    error_class="context_overflow" if is_overflow else "client_error",
                                    http_status=exc.http_status,
                                    finish_reason=None,
                                    validation_errors=[str(exc)],
                                    raw_snippet=None,
                                    prompt_tokens=prompt_tok_sum,
                                    completion_tokens=comp_tok_sum,
                                    retryable=False,
                                )
                                return
                            except EmptyResponseError as exc:
                                _note_transport_success()
                                last_err_class = "validation_error"
                                last_errors = [str(exc)]
                                last_finish = None
                                last_snippet = None
                                continue

                        _note_transport_success()
                        prompt_tok_sum += resp.prompt_tokens
                        comp_tok_sum += resp.completion_tokens
                        last_finish = resp.finish_reason
                        last_snippet = resp.content

                        if resp.finish_reason == "content_filter":
                            store.record_failure(
                                stage=stage,
                                chunk_id=chunk_id,
                                plan_idx=plan_idx,
                                seed_id=seed_id,
                                chunk_idx=chunk_idx,
                                attempts=attempt,
                                error_class="content_filter",
                                http_status=None,
                                finish_reason=resp.finish_reason,
                                validation_errors=["content_filter"],
                                raw_snippet=resp.content,
                                prompt_tokens=prompt_tok_sum,
                                completion_tokens=comp_tok_sum,
                                retryable=False,
                            )
                            return

                        ok, err_class, errs = handle_response(resp, prompt_tok_sum, comp_tok_sum)
                        if ok:
                            return
                        last_err_class = err_class
                        last_errors = errs

                    store.record_failure(
                        stage=stage,
                        chunk_id=chunk_id,
                        plan_idx=plan_idx,
                        seed_id=seed_id,
                        chunk_idx=chunk_idx,
                        attempts=max_attempts,
                        error_class=last_err_class,
                        http_status=None,
                        finish_reason=last_finish,
                        validation_errors=last_errors,
                        raw_snippet=last_snippet,
                        prompt_tokens=prompt_tok_sum,
                        completion_tokens=comp_tok_sum,
                        retryable=True,
                    )

                async def _process_stage1_chunk(chunk: SeedChunk) -> None:
                    def _handle_s1(
                        resp: LLMResponse, prompt_tok_sum: int, comp_tok_sum: int
                    ) -> tuple[bool, str, list[str]]:
                        if resp.finish_reason == "length":
                            return False, "truncation", ["truncated_output"]
                        try:
                            parsed_plans = parse_planner_output(resp.content)
                        except Exception as exc:
                            return False, "validation_error", [f"planner_parse_error: {exc}"]
                        plans, val_res = validate_plans(parsed_plans, self.cfg.max_plans_per_chunk)
                        if not val_res.valid:
                            return False, "validation_error", val_res.errors
                        store.save_stage1_plan(
                            chunk=chunk,
                            plans=plans,
                            prompt_tokens=prompt_tok_sum,
                            completion_tokens=comp_tok_sum,
                            latency_ms=resp.latency_ms,
                        )
                        return True, "", []

                    await _run_retryable_call(
                        stage="stage1",
                        chunk_id=chunk.chunk_id,
                        plan_idx=-1,
                        seed_id=chunk.seed_id,
                        chunk_idx=chunk.chunk_idx,
                        messages=build_planner_messages(chunk.seed_data),
                        max_tokens=self.cfg.planner_max_tokens,
                        handle_response=_handle_s1,
                    )

                chunk_seed_cache: dict[str, str] = {}
                max_cached_chunks = max(4, self.cfg.max_concurrency * 2)

                async def _process_stage2_ref(ref: Stage2TaskRef) -> None:
                    def _handle_s2(
                        resp: LLMResponse, prompt_tok_sum: int, comp_tok_sum: int
                    ) -> tuple[bool, str, list[str]]:
                        parse_result = parse_augmenter_output(resp.content)
                        val_res = validate_augmenter_response(parse_result, resp.finish_reason)
                        if not val_res.valid:
                            err_cls = (
                                "truncation" if resp.finish_reason == "length" else "validation_error"
                            )
                            return False, err_cls, val_res.errors
                        store.save_stage2_conversation(
                            task=ref,
                            blocks=parse_result.conversations,
                            count_tokens=count_tokens,
                            prompt_tokens=prompt_tok_sum,
                            completion_tokens=comp_tok_sum,
                            latency_ms=resp.latency_ms,
                        )
                        return True, "", []

                    seed_data = chunk_seed_cache.get(ref.chunk_id)
                    if seed_data is None:
                        seed_data = store.get_chunk_seed_data(ref.chunk_id)
                        if len(chunk_seed_cache) >= max_cached_chunks:
                            chunk_seed_cache.clear()
                        chunk_seed_cache[ref.chunk_id] = seed_data

                    await _run_retryable_call(
                        stage="stage2",
                        chunk_id=ref.chunk_id,
                        plan_idx=ref.plan_idx,
                        seed_id=ref.seed_id,
                        chunk_idx=ref.chunk_idx,
                        messages=build_augmenter_messages(seed_data, ref.plan),
                        max_tokens=self.cfg.augmenter_max_tokens,
                        handle_response=_handle_s2,
                    )

                # Stage 1: Planner
                stage1_chunks = store.get_pending_stage1_chunks(self.cfg.retry_failed)
                logger.info("Stage 1 pending chunks: %d", len(stage1_chunks))
                await _execute_bounded(
                    stage1_chunks,
                    _process_stage1_chunk,
                    desc="Stage 1 (Planner)",
                )

                # Stage 2: Chunk-ordered Augmenter
                stage2_refs = store.get_pending_stage2_refs(self.cfg.retry_failed)
                logger.info("Stage 2 pending plans: %d", len(stage2_refs))
                await _execute_bounded(
                    stage2_refs,
                    _process_stage2_ref,
                    desc="Stage 2 (Augmenter)",
                )

            except PipelineInterruptedError:
                logger.warning("Pipeline interrupted; flushing committed state to run_summary.json.")
                store.write_summary(
                    status="interrupted",
                    elapsed_seconds=time.monotonic() - start_time,
                    conversations_exported=0,
                )
                return 130
            except (CircuitBreakerAbortError, LLMError) as exc:
                logger.error("%s", exc)
                store.write_summary(
                    status="aborted",
                    elapsed_seconds=time.monotonic() - start_time,
                    conversations_exported=0,
                )
                return 1
            finally:
                for sig in installed_signals:
                    with contextlib.suppress(NotImplementedError, RuntimeError):
                        loop.remove_signal_handler(sig)
                if owns_llm:
                    await llm.close()

            # Stage 3: Streaming Export + Optional Hub Push
            exported_count = await self._run_export_stage(store)
            store.write_summary(
                status="completed",
                elapsed_seconds=time.monotonic() - start_time,
                conversations_exported=exported_count,
            )

            failure_count = store.count_failures()
            return 2 if failure_count > 0 else 0

        finally:
            if owns_store:
                store.close()
