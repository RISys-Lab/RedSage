"""Dataset ingestion and column normalization for RedSage-Seed and local files."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datasets import Dataset, load_dataset
from datasets.exceptions import DatasetNotFoundError
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

from agentic_augmentation.config import AugmentationConfig

LOCAL_FILE_SUFFIXES = (".jsonl", ".json", ".parquet")


@dataclass(frozen=True)
class SeedDocument:
    """Normalized seed document passed to Markdown chunking."""

    seed_id: str
    title: str
    type: str
    source: str
    text: str
    text_column: str


@dataclass(frozen=True)
class IngestionStats:
    """Summary counters from dataset ingestion."""

    total_rows: int
    loaded: int
    skipped_empty: int
    column_counts: dict[str, int]


def _is_local_dataset_spec(dataset_spec: str) -> bool:
    lower = dataset_spec.lower()
    return (
        lower.endswith(LOCAL_FILE_SUFFIXES)
        or dataset_spec.startswith(("./", "../", "/", "~"))
    )


def _detect_local_format(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".json"}:
        return "json"
    if suffix == ".parquet":
        return "parquet"
    raise ValueError(
        f"Unsupported local dataset extension '{path.suffix}' for {path}. "
        "Supported local formats: .jsonl, .json, .parquet."
    )


def _clean_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _validate_columns(columns: list[str], cfg: AugmentationConfig) -> None:
    col_set = set(columns)
    available = ", ".join(columns) if columns else "<none>"

    if cfg.text_column is not None:
        if cfg.text_column not in col_set:
            raise ValueError(
                f"Configured text_column '{cfg.text_column}' not found in dataset columns: "
                f"[{available}]."
            )
    elif "refined_content" not in col_set and "content" not in col_set:
        raise ValueError(
            "Dataset must contain 'refined_content' or 'content' when --text-column is omitted. "
            f"Available columns: [{available}]."
        )

    for opt_name, col_name in (
        ("id_column", cfg.id_column),
        ("title_column", cfg.title_column),
        ("type_column", cfg.type_column),
        ("source_column", cfg.source_column),
    ):
        if col_name is not None and col_name not in col_set:
            raise ValueError(
                f"Configured {opt_name} '{col_name}' not found in dataset columns: [{available}]."
            )


def _load_raw_dataset(cfg: AugmentationConfig) -> Dataset:
    assert cfg.dataset is not None
    dataset_spec = cfg.dataset

    if _is_local_dataset_spec(dataset_spec):
        if cfg.dataset_config != "default":
            raise ValueError(
                f"--dataset-config must remain 'default' for local files (got '{cfg.dataset_config}')."
            )
        local_path = Path(dataset_spec).expanduser()
        if not local_path.is_file():
            raise FileNotFoundError(f"Local dataset file not found: {local_path}")
        builder = _detect_local_format(local_path)
        ds = load_dataset(builder, data_files=str(local_path), split=cfg.split)
        if not isinstance(ds, Dataset):
            raise TypeError(f"Expected Dataset from load_dataset, got {type(ds).__name__}.")
        return ds

    token = cfg.hf_token or os.environ.get("HF_TOKEN") or None
    try:
        ds = load_dataset(
            dataset_spec,
            name=cfg.dataset_config,
            split=cfg.split,
            token=token,
        )
    except (GatedRepoError, DatasetNotFoundError, RepositoryNotFoundError) as exc:
        raise RuntimeError(
            f"Unable to access Hugging Face dataset '{dataset_spec}' "
            f"(config='{cfg.dataset_config}', split='{cfg.split}').\n"
            f"If this is a gated repository, accept its terms at "
            f"https://huggingface.co/datasets/{dataset_spec} and authenticate via "
            "`export HF_TOKEN=...` or `hf auth login`."
        ) from exc
    except HfHubHTTPError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in {401, 403, 404}:
            raise RuntimeError(
                f"Hugging Face Hub returned HTTP {status} for dataset '{dataset_spec}' "
                f"(config='{cfg.dataset_config}').\n"
                f"Accept access conditions at https://huggingface.co/datasets/{dataset_spec} "
                "and authenticate via `export HF_TOKEN=...` or `hf auth login`."
            ) from exc
        raise

    if not isinstance(ds, Dataset):
        raise TypeError(f"Expected Dataset from load_dataset, got {type(ds).__name__}.")
    return ds


def load_seed_documents(cfg: AugmentationConfig) -> tuple[list[SeedDocument], IngestionStats]:
    """Load, slice, resolve columns, and normalize seed documents."""
    assert cfg.dataset is not None
    ds = _load_raw_dataset(cfg)
    _validate_columns(list(ds.column_names), cfg)

    total_dataset_rows = len(ds)
    start_idx = min(cfg.offset, total_dataset_rows)
    end_idx = total_dataset_rows if cfg.limit is None else min(start_idx + cfg.limit, total_dataset_rows)

    sliced = ds.select(range(start_idx, end_idx)) if start_idx < end_idx else ds.select([])

    id_col = cfg.id_column or "id"
    title_col = cfg.title_column or "title"
    type_col = cfg.type_column or "type"
    source_col = cfg.source_column or "source"

    col_set = set(ds.column_names)
    has_refined = "refined_content" in col_set
    has_content = "content" in col_set

    documents: list[SeedDocument] = []
    skipped_empty = 0
    column_counts: dict[str, int] = {}
    used_ids: set[str] = set()

    for rel_idx, row in enumerate(sliced):
        global_idx = start_idx + rel_idx

        resolved_text: str | None = None
        resolved_col: str | None = None

        if cfg.text_column is not None:
            candidate = row.get(cfg.text_column)
            if isinstance(candidate, str) and candidate.strip():
                resolved_text = candidate
                resolved_col = cfg.text_column
            elif candidate is not None and not isinstance(candidate, str):
                text_val = str(candidate)
                if text_val.strip():
                    resolved_text = text_val
                    resolved_col = cfg.text_column
        else:
            if has_refined:
                refined = row.get("refined_content")
                if refined is not None:
                    refined_str = refined if isinstance(refined, str) else str(refined)
                    if refined_str.strip():
                        resolved_text = refined_str
                        resolved_col = "refined_content"
            if resolved_text is None and has_content:
                raw_content = row.get("content")
                if raw_content is not None:
                    content_str = raw_content if isinstance(raw_content, str) else str(raw_content)
                    if content_str.strip():
                        resolved_text = content_str
                        resolved_col = "content"

        if resolved_text is None or resolved_col is None:
            skipped_empty += 1
            continue

        raw_id = _clean_optional_str(row.get(id_col)) if id_col in col_set else None
        base_id = raw_id if raw_id is not None else f"row_{global_idx:06d}"
        seed_id = base_id
        if seed_id in used_ids:
            dup_suffix = 2
            while f"{base_id}_dup{dup_suffix}" in used_ids:
                dup_suffix += 1
            seed_id = f"{base_id}_dup{dup_suffix}"
        used_ids.add(seed_id)

        title = (_clean_optional_str(row.get(title_col)) if title_col in col_set else None) or seed_id
        doc_type = (_clean_optional_str(row.get(type_col)) if type_col in col_set else None) or ""
        source = (
            (_clean_optional_str(row.get(source_col)) if source_col in col_set else None)
            or cfg.dataset
        )

        column_counts[resolved_col] = column_counts.get(resolved_col, 0) + 1
        documents.append(
            SeedDocument(
                seed_id=seed_id,
                title=title,
                type=doc_type,
                source=source,
                text=resolved_text,
                text_column=resolved_col,
            )
        )

    stats = IngestionStats(
        total_rows=len(sliced),
        loaded=len(documents),
        skipped_empty=skipped_empty,
        column_counts=column_counts,
    )
    return documents, stats
