"""CLI entrypoint for redsage-augment."""

from __future__ import annotations

import argparse
import asyncio
import logging
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from agentic_augmentation.config import AugmentationConfig, load_config
from agentic_augmentation.llm import LLMError
from agentic_augmentation.pipeline import ConversationPipeline

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser with None defaults so omitted flags preserve YAML/env precedence."""
    parser = argparse.ArgumentParser(
        prog="redsage-augment",
        description="Generate RedSage-Conv multi-turn cybersecurity conversations from seed datasets.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML config file (overridden by env vars and CLI flags).",
    )

    # Dataset ingestion
    parser.add_argument("--dataset", type=str, default=None, help="HF dataset repo ID or local .jsonl/.json/.parquet path.")
    parser.add_argument("--dataset-config", type=str, default=None, help="HF dataset config name (default: default).")
    parser.add_argument("--split", type=str, default=None, help="Dataset split (default: train).")
    parser.add_argument("--text-column", type=str, default=None, help="Explicit text column (default: refined_content -> content).")
    parser.add_argument("--id-column", type=str, default=None, help="Explicit ID column (default: id).")
    parser.add_argument("--title-column", type=str, default=None, help="Explicit title column (default: title).")
    parser.add_argument("--type-column", type=str, default=None, help="Explicit type column (default: type).")
    parser.add_argument("--source-column", type=str, default=None, help="Explicit source column (default: source).")
    parser.add_argument("--offset", type=int, default=None, help="Start row index before skipping empty rows.")
    parser.add_argument("--limit", type=int, default=None, help="Max raw rows to load after --offset.")

    # Teacher LLM endpoint
    parser.add_argument("--base-url", type=str, default=None, help="OpenAI-compatible base URL (default: http://localhost:8000/v1).")
    parser.add_argument("--model", type=str, default=None, help="Teacher model name served at --base-url.")
    parser.add_argument("--api-key", type=str, default=None, help="API key (or set OPENAI_API_KEY; localhost defaults to EMPTY).")
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature (default: 0.5).")
    parser.add_argument("--planner-max-tokens", type=int, default=None, help="Max completion tokens for Stage 1 Planner (default: 8192).")
    parser.add_argument("--augmenter-max-tokens", type=int, default=None, help="Max completion tokens for Stage 2 Augmenter (default: 16384).")
    parser.add_argument("--max-model-len", type=int, default=None, help="Teacher server max context window (default: 65536).")
    parser.add_argument("--timeout", type=float, default=None, help="Per-request HTTP timeout in seconds (default: 240.0).")
    parser.add_argument("--extra-body", type=str, default=None, help="JSON object string passed as extra_body to completions.")
    parser.add_argument(
        "--skip-preflight",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Skip GET /models startup preflight check.",
    )

    # Tokenization & Markdown chunking
    parser.add_argument("--max-chunk-tokens", type=int, default=None, help="Max tokens per seed chunk (default: 32768).")
    parser.add_argument("--min-chunk-tokens", type=int, default=None, help="Minimum trailing chunk size before merge (default: 200).")
    parser.add_argument("--tokenizer", type=str, default=None, help="Optional HF model ID for exact token counting.")
    parser.add_argument("--max-plans-per-chunk", type=int, default=None, help="Optional cap on plans executed per chunk.")

    # Concurrency & fault handling
    parser.add_argument("--max-retries", type=int, default=None, help="Semantic format/validation retries per call (default: 3).")
    parser.add_argument("--transport-retries", type=int, default=None, help="SDK transport retries per request (default: 3).")
    parser.add_argument("--max-concurrency", type=int, default=None, help="Max concurrent LLM requests (default: 16).")
    parser.add_argument(
        "--consecutive-error-limit",
        type=int,
        default=None,
        help="Abort after N consecutive exhausted transport errors (default: 20).",
    )

    # Output & execution modes
    parser.add_argument("--output-dir", type=Path, default=None, help="Run output directory for state.db, manifests, and export/.")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=None, help="Resume an existing run in --output-dir.")
    parser.add_argument(
        "--retry-failed",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Implies --resume and re-queues retryable failures.",
    )
    parser.add_argument(
        "--export-only",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Skip LLM stages and export directly from existing state.db.",
    )
    parser.add_argument(
        "--overwrite",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Clear existing run artifacts in --output-dir before starting.",
    )
    parser.add_argument(
        "--force-resume",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Bypass config_fingerprint mismatch check on --resume.",
    )
    parser.add_argument(
        "--dry-run",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run Stage 0 ingestion/chunking in memory and preview sample prompts without disk writes or LLM calls.",
    )

    # Export & Hub push
    parser.add_argument(
        "--export-format",
        choices=["parquet", "jsonl", "both"],
        default=None,
        help="Export file format(s) written under output_dir/export/ (default: parquet).",
    )
    parser.add_argument(
        "--push-to-hub",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Upload exported Parquet shards to Hugging Face Hub.",
    )
    parser.add_argument("--hub-repo", type=str, default=None, help="Target HF dataset repo ID (must differ from --dataset).")
    parser.add_argument("--hub-config-name", type=str, default=None, help="Target Hub config subfolder under data/ (default: default).")
    parser.add_argument(
        "--hub-private",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Create Hub target repo as private.",
    )
    parser.add_argument("--hf-token", type=str, default=None, help="Hugging Face token (or set HF_TOKEN).")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO", help="Logging verbosity.")

    return parser


def _prepare_output_dir(cfg: AugmentationConfig) -> None:
    if cfg.dry_run:
        return

    out_dir = cfg.output_dir
    state_db = out_dir / "state.db"
    manifest = out_dir / "run_manifest.json"
    summary = out_dir / "run_summary.json"
    export_dir = out_dir / "export"

    has_existing = state_db.exists() or manifest.exists()
    if cfg.export_only:
        if not state_db.is_file():
            raise FileNotFoundError(
                f"--export-only requires an existing state.db in '{out_dir}'."
            )
        return

    if cfg.resume:
        if not state_db.is_file():
            raise FileNotFoundError(
                f"--resume requires an existing state.db in '{out_dir}'."
            )
        return

    if cfg.overwrite:
        for file_path in (
            state_db,
            out_dir / "state.db-wal",
            out_dir / "state.db-shm",
            manifest,
            summary,
        ):
            if file_path.exists():
                file_path.unlink()
        if export_dir.exists():
            shutil.rmtree(export_dir)
        return

    if has_existing:
        raise FileExistsError(
            f"Output directory '{out_dir}' already contains run artifacts (state.db / run_manifest.json). "
            "Pass --resume, --retry-failed, --export-only, or --overwrite."
        )


def _configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    # Prevent httpx/httpx2/openai from logging raw auth headers at INFO
    for noisy in ("httpx", "httpx2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning exit code 0 (ok), 2 (partial failures), 1 (fatal), or 130 (interrupted)."""
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.log_level)

    raw_ns: dict[str, Any] = vars(args)
    yaml_path: Path | None = raw_ns.pop("config", None)
    raw_ns.pop("log_level", None)

    try:
        cfg = load_config(cli_overrides=raw_ns, yaml_path=yaml_path)
        _prepare_output_dir(cfg)
        pipeline = ConversationPipeline(cfg)
        return asyncio.run(pipeline.run())
    except (ValidationError, ValueError, FileNotFoundError, FileExistsError, RuntimeError, LLMError) as exc:
        logger.error("Fatal error: %s", exc)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
