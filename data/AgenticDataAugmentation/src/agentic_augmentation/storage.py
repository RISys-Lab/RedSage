"""SQLite WAL run store, atomic manifests, streaming Parquet/JSONL export, and Hub upload."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import tempfile
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, get_token

from agentic_augmentation.chunking import SeedChunk
from agentic_augmentation.config import AugmentationConfig, redact_config
from agentic_augmentation.ingestion import IngestionStats
from agentic_augmentation.parser import AugmentationPlanItem, ParsedConversation

logger = logging.getLogger(__name__)

MANIFEST_SCHEMA_VERSION = 1

REDSAGE_CONV_SCHEMA = pa.schema(
    [
        pa.field("id", pa.string()),
        pa.field("type", pa.string()),
        pa.field("title", pa.string()),
        pa.field("conv_title", pa.string()),
        pa.field(
            "conversations",
            pa.list_(
                pa.struct(
                    [
                        pa.field("role", pa.string()),
                        pa.field("content", pa.string()),
                    ]
                )
            ),
        ),
        pa.field("conv_turns", pa.int64()),
        pa.field("conv_tokens", pa.int64()),
        pa.field(
            "augmentation_plan",
            pa.struct(
                [
                    pa.field("title", pa.string()),
                    pa.field("type", pa.string()),
                    pa.field("description", pa.string()),
                ]
            ),
        ),
        pa.field("seed_data", pa.string()),
    ]
)


def utc_now_iso() -> str:
    """Return current UTC timestamp formatted as ISO-8601 ending in 'Z'."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write JSON to path using a sibling temp file + os.replace()."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


@dataclass(frozen=True)
class Stage2Task:
    """Pending Stage 2 work item ordered by chunk locality."""

    chunk_id: str
    plan_idx: int
    seed_id: str
    chunk_idx: int
    seed_data: str
    plan: AugmentationPlanItem


@dataclass(frozen=True)
class Stage2TaskRef:
    """Lightweight Stage 2 work reference without duplicating chunk text across plans."""

    chunk_id: str
    plan_idx: int
    seed_id: str
    chunk_idx: int
    plan: AugmentationPlanItem


@dataclass(frozen=True)
class ExportStats:
    """Counters returned by Stage 3 export."""

    conversations_exported: int
    parquet_files: list[Path]
    jsonl_file: Path | None


class RunStore:
    """Single-writer SQLite WAL store for crash-safe pipeline state."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.output_dir / "state.db"
        self.manifest_path = self.output_dir / "run_manifest.json"
        self.summary_path = self.output_dir / "run_summary.json"
        self.export_dir = self.output_dir / "export"

        self._conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    seed_id TEXT NOT NULL,
                    chunk_idx INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    type TEXT NOT NULL,
                    source TEXT NOT NULL,
                    text_column TEXT NOT NULL,
                    seed_data TEXT NOT NULL,
                    chunk_tokens INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_seed_chunk
                    ON chunks(seed_id, chunk_idx);

                CREATE TABLE IF NOT EXISTS plans (
                    chunk_id TEXT PRIMARY KEY,
                    seed_id TEXT NOT NULL,
                    chunk_idx INTEGER NOT NULL,
                    plans_json TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    latency_ms REAL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conversations (
                    chunk_id TEXT NOT NULL,
                    plan_idx INTEGER NOT NULL,
                    seed_id TEXT NOT NULL,
                    chunk_idx INTEGER NOT NULL,
                    plan_json TEXT NOT NULL,
                    blocks_json TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    latency_ms REAL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (chunk_id, plan_idx)
                );
                CREATE INDEX IF NOT EXISTS idx_conversations_order
                    ON conversations(seed_id, chunk_idx, plan_idx);

                CREATE TABLE IF NOT EXISTS failures (
                    stage TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    plan_idx INTEGER NOT NULL DEFAULT -1,
                    seed_id TEXT NOT NULL,
                    chunk_idx INTEGER NOT NULL,
                    attempts INTEGER NOT NULL,
                    error_class TEXT NOT NULL,
                    http_status INTEGER,
                    finish_reason TEXT,
                    validation_errors_json TEXT NOT NULL,
                    raw_snippet TEXT,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    retryable INTEGER NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (stage, chunk_id, plan_idx)
                );
                """
            )

    def close(self) -> None:
        """Checkpoint WAL and close the SQLite connection."""
        try:
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        except sqlite3.Error as exc:
            logger.debug("WAL checkpoint skipped during close: %s", exc)
        self._conn.close()

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row is not None else default

    def set_meta(self, key: str, value: str) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO meta(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def is_stage0_complete(self) -> bool:
        return self.get_meta("stage0_complete") == "true"

    def verify_or_write_manifest(
        self,
        cfg: AugmentationConfig,
        prompt_version: str,
        tokenizer_label: str,
        effective_chunk_budget: int,
        config_fingerprint: str,
    ) -> None:
        """Verify config_fingerprint on resume or write run_manifest.json on new runs."""
        if cfg.resume and self.manifest_path.is_file():
            existing = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            prev_fp = existing.get("config_fingerprint")
            if prev_fp != config_fingerprint and not cfg.force_resume:
                raise ValueError(
                    "Configuration fingerprint mismatch on --resume: "
                    f"manifest={prev_fp}, current={config_fingerprint}. "
                    "Use the matching configuration or pass --force-resume to override."
                )
            if prev_fp == config_fingerprint:
                return

        manifest = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "created_at": utc_now_iso(),
            "prompt_version": prompt_version,
            "config_fingerprint": config_fingerprint,
            "tokenizer": tokenizer_label,
            "effective_chunk_budget": effective_chunk_budget,
            "config": redact_config(cfg),
        }
        write_json_atomic(self.manifest_path, manifest)

    def get_manifest_dataset(self) -> str | None:
        """Return the original input dataset recorded in run_manifest.json, if available."""
        if not self.manifest_path.is_file():
            return None
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(data, Mapping):
            return None
        cfg_obj = data.get("config")
        if not isinstance(cfg_obj, Mapping):
            return None
        dataset_val = cfg_obj.get("dataset")
        if not isinstance(dataset_val, str):
            return None
        stripped = dataset_val.strip()
        return stripped or None

    def save_stage0(self, chunks: Sequence[SeedChunk], stats: IngestionStats) -> None:
        """Idempotently persist all Stage 0 chunks and ingestion metadata atomically."""
        with self._conn:
            self._conn.executemany(
                """
                INSERT OR IGNORE INTO chunks (
                    chunk_id, seed_id, chunk_idx, title, type, source,
                    text_column, seed_data, chunk_tokens
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.chunk_id,
                        c.seed_id,
                        c.chunk_idx,
                        c.title,
                        c.type,
                        c.source,
                        c.text_column,
                        c.seed_data,
                        c.chunk_tokens,
                    )
                    for c in chunks
                ],
            )
            meta_items = {
                "seeds_loaded": str(stats.loaded),
                "seeds_skipped_empty": str(stats.skipped_empty),
                "text_column_counts": json.dumps(stats.column_counts, sort_keys=True),
                "stage0_complete": "true",
            }
            self._conn.executemany(
                "INSERT INTO meta(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                list(meta_items.items()),
            )

    def get_pending_stage1_chunks(self, retry_failed: bool) -> list[SeedChunk]:
        """Return chunks needing Stage 1 planning."""
        if retry_failed:
            query = """
                SELECT c.*
                FROM chunks c
                LEFT JOIN plans p ON p.chunk_id = c.chunk_id
                LEFT JOIN failures f
                    ON f.stage = 'stage1' AND f.chunk_id = c.chunk_id AND f.plan_idx = -1
                WHERE p.chunk_id IS NULL
                  AND (f.chunk_id IS NULL OR f.retryable = 1)
                ORDER BY c.seed_id, c.chunk_idx
            """
        else:
            query = """
                SELECT c.*
                FROM chunks c
                LEFT JOIN plans p ON p.chunk_id = c.chunk_id
                LEFT JOIN failures f
                    ON f.stage = 'stage1' AND f.chunk_id = c.chunk_id AND f.plan_idx = -1
                WHERE p.chunk_id IS NULL
                  AND f.chunk_id IS NULL
                ORDER BY c.seed_id, c.chunk_idx
            """
        rows = self._conn.execute(query).fetchall()
        return [
            SeedChunk(
                chunk_id=row["chunk_id"],
                seed_id=row["seed_id"],
                chunk_idx=int(row["chunk_idx"]),
                title=row["title"],
                type=row["type"],
                source=row["source"],
                text_column=row["text_column"],
                seed_data=row["seed_data"],
                chunk_tokens=int(row["chunk_tokens"]),
            )
            for row in rows
        ]

    def _pop_failure_tokens(self, stage: str, chunk_id: str, plan_idx: int) -> tuple[int, int]:
        row = self._conn.execute(
            "SELECT prompt_tokens, completion_tokens FROM failures "
            "WHERE stage = ? AND chunk_id = ? AND plan_idx = ?",
            (stage, chunk_id, plan_idx),
        ).fetchone()
        if row is None:
            return 0, 0
        self._conn.execute(
            "DELETE FROM failures WHERE stage = ? AND chunk_id = ? AND plan_idx = ?",
            (stage, chunk_id, plan_idx),
        )
        return int(row["prompt_tokens"]), int(row["completion_tokens"])

    def save_stage1_plan(
        self,
        chunk: SeedChunk,
        plans: Sequence[AugmentationPlanItem],
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
    ) -> None:
        """Persist Stage 1 plans and remove any prior failure record atomically."""
        plans_payload = json.dumps([p.model_dump() for p in plans], ensure_ascii=False)
        now = utc_now_iso()
        with self._conn:
            prev_prompt, prev_completion = self._pop_failure_tokens("stage1", chunk.chunk_id, -1)
            self._conn.execute(
                """
                INSERT INTO plans (
                    chunk_id, seed_id, chunk_idx, plans_json,
                    prompt_tokens, completion_tokens, latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    plans_json = excluded.plans_json,
                    prompt_tokens = excluded.prompt_tokens,
                    completion_tokens = excluded.completion_tokens,
                    latency_ms = excluded.latency_ms,
                    created_at = excluded.created_at
                """,
                (
                    chunk.chunk_id,
                    chunk.seed_id,
                    chunk.chunk_idx,
                    plans_payload,
                    prev_prompt + prompt_tokens,
                    prev_completion + completion_tokens,
                    latency_ms,
                    now,
                ),
            )

    def get_chunk_seed_data(self, chunk_id: str) -> str:
        """Fetch raw Markdown chunk text for lazy Stage 2 prompt construction."""
        row = self._conn.execute(
            "SELECT seed_data FROM chunks WHERE chunk_id = ?",
            (chunk_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Chunk not found in state.db: {chunk_id}")
        return str(row["seed_data"])

    def get_pending_stage2_refs(self, retry_failed: bool) -> list[Stage2TaskRef]:
        """Return lightweight pending Stage 2 references ordered by chunk_id."""
        rows = self._conn.execute(
            """
            SELECT p.chunk_id, p.seed_id, p.chunk_idx, p.plans_json
            FROM plans p
            ORDER BY p.chunk_id
            """
        ).fetchall()

        done_rows = self._conn.execute(
            "SELECT chunk_id, plan_idx FROM conversations"
        ).fetchall()
        done_keys = {(row["chunk_id"], int(row["plan_idx"])) for row in done_rows}

        failure_rows = self._conn.execute(
            "SELECT chunk_id, plan_idx, retryable FROM failures WHERE stage = 'stage2'"
        ).fetchall()
        blocked_keys = {
            (row["chunk_id"], int(row["plan_idx"]))
            for row in failure_rows
            if not (retry_failed and int(row["retryable"]) == 1)
        }

        refs: list[Stage2TaskRef] = []
        for row in rows:
            chunk_id = row["chunk_id"]
            seed_id = row["seed_id"]
            chunk_idx = int(row["chunk_idx"])
            raw_plans = json.loads(row["plans_json"])
            for plan_idx, raw_plan in enumerate(raw_plans):
                key = (chunk_id, plan_idx)
                if key in done_keys or key in blocked_keys:
                    continue
                refs.append(
                    Stage2TaskRef(
                        chunk_id=chunk_id,
                        plan_idx=plan_idx,
                        seed_id=seed_id,
                        chunk_idx=chunk_idx,
                        plan=AugmentationPlanItem.model_validate(raw_plan),
                    )
                )
        return refs

    def get_pending_stage2_tasks(self, retry_failed: bool) -> list[Stage2Task]:
        """Return pending (chunk_id, plan_idx) tasks ordered by chunk_id for prefix cache locality."""
        rows = self._conn.execute(
            """
            SELECT p.chunk_id, p.seed_id, p.chunk_idx, p.plans_json, c.seed_data
            FROM plans p
            JOIN chunks c ON c.chunk_id = p.chunk_id
            ORDER BY p.chunk_id
            """
        ).fetchall()

        done_rows = self._conn.execute(
            "SELECT chunk_id, plan_idx FROM conversations"
        ).fetchall()
        done_keys = {(row["chunk_id"], int(row["plan_idx"])) for row in done_rows}

        failure_rows = self._conn.execute(
            "SELECT chunk_id, plan_idx, retryable FROM failures WHERE stage = 'stage2'"
        ).fetchall()
        blocked_keys = {
            (row["chunk_id"], int(row["plan_idx"]))
            for row in failure_rows
            if not (retry_failed and int(row["retryable"]) == 1)
        }

        tasks: list[Stage2Task] = []
        for row in rows:
            chunk_id = row["chunk_id"]
            seed_id = row["seed_id"]
            chunk_idx = int(row["chunk_idx"])
            seed_data = row["seed_data"]
            raw_plans = json.loads(row["plans_json"])
            for plan_idx, raw_plan in enumerate(raw_plans):
                key = (chunk_id, plan_idx)
                if key in done_keys or key in blocked_keys:
                    continue
                tasks.append(
                    Stage2Task(
                        chunk_id=chunk_id,
                        plan_idx=plan_idx,
                        seed_id=seed_id,
                        chunk_idx=chunk_idx,
                        seed_data=seed_data,
                        plan=AugmentationPlanItem.model_validate(raw_plan),
                    )
                )
        return tasks

    def save_stage2_conversation(
        self,
        task: Stage2Task | Stage2TaskRef,
        blocks: Sequence[ParsedConversation],
        count_tokens: Callable[[str], int],
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
    ) -> None:
        """Persist validated Stage 2 dialogue blocks and clear any prior failure record."""
        block_records = []
        for block in blocks:
            conv_dicts = [m.model_dump() for m in block.conversations]
            conv_tokens = sum(count_tokens(m["content"]) for m in conv_dicts)
            block_records.append(
                {
                    "conv_title": block.conv_title,
                    "conversations": conv_dicts,
                    "conv_turns": len(conv_dicts),
                    "conv_tokens": conv_tokens,
                }
            )

        plan_payload = json.dumps(task.plan.model_dump(), ensure_ascii=False)
        blocks_payload = json.dumps(block_records, ensure_ascii=False)
        now = utc_now_iso()

        with self._conn:
            prev_prompt, prev_completion = self._pop_failure_tokens(
                "stage2", task.chunk_id, task.plan_idx
            )
            self._conn.execute(
                """
                INSERT INTO conversations (
                    chunk_id, plan_idx, seed_id, chunk_idx, plan_json, blocks_json,
                    prompt_tokens, completion_tokens, latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id, plan_idx) DO UPDATE SET
                    plan_json = excluded.plan_json,
                    blocks_json = excluded.blocks_json,
                    prompt_tokens = excluded.prompt_tokens,
                    completion_tokens = excluded.completion_tokens,
                    latency_ms = excluded.latency_ms,
                    created_at = excluded.created_at
                """,
                (
                    task.chunk_id,
                    task.plan_idx,
                    task.seed_id,
                    task.chunk_idx,
                    plan_payload,
                    blocks_payload,
                    prev_prompt + prompt_tokens,
                    prev_completion + completion_tokens,
                    latency_ms,
                    now,
                ),
            )

    def record_failure(
        self,
        *,
        stage: str,
        chunk_id: str,
        plan_idx: int,
        seed_id: str,
        chunk_idx: int,
        attempts: int,
        error_class: str,
        http_status: int | None,
        finish_reason: str | None,
        validation_errors: Sequence[str],
        raw_snippet: str | None,
        prompt_tokens: int,
        completion_tokens: int,
        retryable: bool,
    ) -> None:
        """Record or update a Stage 1 or Stage 2 failure row."""
        snippet = raw_snippet[:500] if raw_snippet else None
        errors_json = json.dumps(list(validation_errors), ensure_ascii=False)
        now = utc_now_iso()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO failures (
                    stage, chunk_id, plan_idx, seed_id, chunk_idx, attempts,
                    error_class, http_status, finish_reason, validation_errors_json,
                    raw_snippet, prompt_tokens, completion_tokens, retryable, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(stage, chunk_id, plan_idx) DO UPDATE SET
                    attempts = failures.attempts + excluded.attempts,
                    error_class = excluded.error_class,
                    http_status = excluded.http_status,
                    finish_reason = excluded.finish_reason,
                    validation_errors_json = excluded.validation_errors_json,
                    raw_snippet = excluded.raw_snippet,
                    prompt_tokens = failures.prompt_tokens + excluded.prompt_tokens,
                    completion_tokens = failures.completion_tokens + excluded.completion_tokens,
                    retryable = excluded.retryable,
                    updated_at = excluded.updated_at
                """,
                (
                    stage,
                    chunk_id,
                    plan_idx,
                    seed_id,
                    chunk_idx,
                    attempts,
                    error_class,
                    http_status,
                    finish_reason,
                    errors_json,
                    snippet,
                    prompt_tokens,
                    completion_tokens,
                    1 if retryable else 0,
                    now,
                ),
            )

    def count_failures(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS cnt FROM failures").fetchone()
        return int(row["cnt"]) if row is not None else 0

    def iter_export_rows(self) -> Any:
        """Yield exported conversation rows in deterministic (seed_id, chunk_idx, plan_idx) order."""
        cursor = self._conn.execute(
            """
            SELECT
                cv.seed_id,
                cv.chunk_idx,
                cv.plan_idx,
                ch.type,
                ch.title,
                cv.plan_json,
                cv.blocks_json,
                ch.seed_data
            FROM conversations cv
            JOIN chunks ch ON ch.chunk_id = cv.chunk_id
            ORDER BY cv.seed_id, cv.chunk_idx, cv.plan_idx
            """
        )
        current_seed: str | None = None
        seq = 0
        for row in cursor:
            seed_id = row["seed_id"]
            if seed_id != current_seed:
                current_seed = seed_id
                seq = 0

            plan_dict = json.loads(row["plan_json"])
            blocks = json.loads(row["blocks_json"])
            for block in blocks:
                seq += 1
                yield {
                    "id": f"{seed_id}--{seq}",
                    "type": row["type"] or "",
                    "title": row["title"] or seed_id,
                    "conv_title": block["conv_title"],
                    "conversations": block["conversations"],
                    "conv_turns": int(block["conv_turns"]),
                    "conv_tokens": int(block["conv_tokens"]),
                    "augmentation_plan": plan_dict,
                    "seed_data": row["seed_data"],
                }

    def build_summary(
        self,
        *,
        status: str,
        elapsed_seconds: float,
        conversations_exported: int = 0,
    ) -> dict[str, Any]:
        """Compute current stage metrics, token totals, and failure counts from state.db."""
        chunks_total = int(self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        stage1_succeeded = int(self._conn.execute("SELECT COUNT(*) FROM plans").fetchone()[0])
        stage1_failed = int(
            self._conn.execute(
                "SELECT COUNT(*) FROM failures WHERE stage = 'stage1'"
            ).fetchone()[0]
        )

        stage2_plans_total = 0
        for row in self._conn.execute("SELECT plans_json FROM plans"):
            stage2_plans_total += len(json.loads(row["plans_json"]))

        stage2_succeeded = int(
            self._conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
        )
        stage2_failed = int(
            self._conn.execute(
                "SELECT COUNT(*) FROM failures WHERE stage = 'stage2'"
            ).fetchone()[0]
        )

        s1_tokens = self._conn.execute(
            "SELECT COALESCE(SUM(prompt_tokens), 0), COALESCE(SUM(completion_tokens), 0) FROM plans"
        ).fetchone()
        s2_tokens = self._conn.execute(
            "SELECT COALESCE(SUM(prompt_tokens), 0), COALESCE(SUM(completion_tokens), 0) FROM conversations"
        ).fetchone()
        f1_tokens = self._conn.execute(
            "SELECT COALESCE(SUM(prompt_tokens), 0), COALESCE(SUM(completion_tokens), 0) "
            "FROM failures WHERE stage = 'stage1'"
        ).fetchone()
        f2_tokens = self._conn.execute(
            "SELECT COALESCE(SUM(prompt_tokens), 0), COALESCE(SUM(completion_tokens), 0) "
            "FROM failures WHERE stage = 'stage2'"
        ).fetchone()

        failures_by_class: dict[str, int] = {}
        for row in self._conn.execute(
            "SELECT error_class, COUNT(*) AS cnt FROM failures GROUP BY error_class ORDER BY error_class"
        ):
            failures_by_class[row["error_class"]] = int(row["cnt"])

        col_counts_raw = self.get_meta("text_column_counts", "{}") or "{}"

        return {
            "updated_at": utc_now_iso(),
            "status": status,
            "seeds_loaded": int(self.get_meta("seeds_loaded", "0") or 0),
            "seeds_skipped_empty": int(self.get_meta("seeds_skipped_empty", "0") or 0),
            "text_column_counts": json.loads(col_counts_raw),
            "chunks_total": chunks_total,
            "stage1_plans_succeeded": stage1_succeeded,
            "stage1_plans_failed": stage1_failed,
            "stage2_plans_total": stage2_plans_total,
            "stage2_plans_succeeded": stage2_succeeded,
            "stage2_plans_failed": stage2_failed,
            "conversations_exported": conversations_exported,
            "tokens": {
                "stage1_prompt": int(s1_tokens[0]) + int(f1_tokens[0]),
                "stage1_completion": int(s1_tokens[1]) + int(f1_tokens[1]),
                "stage2_prompt": int(s2_tokens[0]) + int(f2_tokens[0]),
                "stage2_completion": int(s2_tokens[1]) + int(f2_tokens[1]),
            },
            "failures_by_class": failures_by_class,
            "elapsed_seconds": round(elapsed_seconds, 2),
        }

    def write_summary(
        self,
        *,
        status: str,
        elapsed_seconds: float,
        conversations_exported: int = 0,
    ) -> dict[str, Any]:
        summary = self.build_summary(
            status=status,
            elapsed_seconds=elapsed_seconds,
            conversations_exported=conversations_exported,
        )
        write_json_atomic(self.summary_path, summary)
        return summary


def export_redsage_conv(
    store: RunStore,
    export_format: str = "parquet",
    batch_size: int = 256,
    max_shard_rows: int = 25000,
) -> ExportStats:
    """Stream validated conversations into RedSage-Conv Parquet shards and/or JSONL."""
    export_dir = store.export_dir
    export_dir.mkdir(parents=True, exist_ok=True)

    for stale in export_dir.glob("redsage_conv-*.parquet"):
        stale.unlink()
    stale_jsonl = export_dir / "redsage_conv.jsonl"
    if stale_jsonl.exists():
        stale_jsonl.unlink()

    write_parquet = export_format in {"parquet", "both"}
    write_jsonl = export_format in {"jsonl", "both"}

    parquet_files: list[Path] = []
    jsonl_file: Path | None = stale_jsonl if write_jsonl else None

    writer: pq.ParquetWriter | None = None
    shard_idx = 0
    shard_rows = 0
    total_exported = 0
    batch: list[dict[str, Any]] = []

    def _open_next_writer() -> pq.ParquetWriter:
        nonlocal shard_idx, shard_rows
        shard_path = export_dir / f"redsage_conv-{shard_idx:05d}.parquet"
        parquet_files.append(shard_path)
        shard_idx += 1
        shard_rows = 0
        return pq.ParquetWriter(
            str(shard_path),
            REDSAGE_CONV_SCHEMA,
            compression="zstd",
            use_dictionary=True,
        )

    def _flush_batch() -> None:
        nonlocal writer, shard_rows
        if not batch:
            return
        if write_parquet:
            if writer is None:
                writer = _open_next_writer()
            table = pa.Table.from_pylist(batch, schema=REDSAGE_CONV_SCHEMA)
            writer.write_table(table, row_group_size=len(batch))
            shard_rows += len(batch)
            if shard_rows >= max_shard_rows:
                writer.close()
                writer = None
        batch.clear()

    with ExitStack() as stack:
        jsonl_handle = (
            stack.enter_context(open(stale_jsonl, "w", encoding="utf-8")) if write_jsonl else None
        )
        try:
            for record in store.iter_export_rows():
                total_exported += 1
                if jsonl_handle is not None:
                    jsonl_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                if write_parquet:
                    batch.append(record)
                    if len(batch) >= batch_size:
                        _flush_batch()
            _flush_batch()

            if write_parquet and total_exported == 0:
                writer = _open_next_writer()
                empty_table = pa.Table.from_pylist([], schema=REDSAGE_CONV_SCHEMA)
                writer.write_table(empty_table)
        finally:
            if writer is not None:
                writer.close()

    return ExportStats(
        conversations_exported=total_exported,
        parquet_files=parquet_files,
        jsonl_file=jsonl_file,
    )


def resolve_hf_token(explicit_token: str | None = None) -> str:
    """Resolve Hugging Face token from explicit flag, HF_TOKEN env var, or local CLI login."""
    token = (explicit_token or "").strip() or os.environ.get("HF_TOKEN", "").strip() or get_token()
    if not token:
        raise ValueError(
            "Hugging Face token is required for --push-to-hub. "
            "Pass --hf-token, set HF_TOKEN, or run `hf auth login`."
        )
    return token


def push_parquet_dir_to_hub(
    export_dir: Path,
    repo_id: str,
    config_name: str,
    private: bool,
    token: str,
) -> None:
    """Upload exported Parquet shards to a separate Hugging Face dataset repository."""
    api = HfApi(token=token)
    api.create_repo(
        repo_id=repo_id,
        repo_type="dataset",
        private=private,
        exist_ok=True,
    )
    api.upload_folder(
        folder_path=str(export_dir),
        path_in_repo=f"data/{config_name}",
        repo_id=repo_id,
        repo_type="dataset",
        allow_patterns=["*.parquet"],
        delete_patterns=["redsage_conv-*.parquet"],
        commit_message=f"Upload RedSage-Conv Parquet shards ({config_name})",
    )
