"""Unit tests for dataset ingestion, token counting, context budgeting, and Markdown chunking."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from agentic_augmentation.chunking import (
    build_token_counter,
    chunk_seed_document,
    compute_effective_chunk_budget,
)
from agentic_augmentation.config import AugmentationConfig
from agentic_augmentation.ingestion import SeedDocument, load_seed_documents


def test_load_sample_seed_fixture_column_fallback(sample_seed_jsonl: Path, tmp_path: Path) -> None:
    cfg = AugmentationConfig(
        dataset=str(sample_seed_jsonl),
        dry_run=True,
        output_dir=tmp_path / "out",
    )
    docs, stats = load_seed_documents(cfg)

    assert stats.total_rows == 2
    assert stats.loaded == 2
    assert stats.skipped_empty == 0
    assert stats.column_counts == {"refined_content": 1, "content": 1}
    assert docs[0].seed_id == "seed_nmap_discovery"
    assert docs[0].text_column == "refined_content"
    assert docs[1].seed_id == "seed_ssrf_mitigations"
    assert docs[1].text_column == "content"


def test_ingestion_empty_skip_preslice_ids_duplicates_and_parquet(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "seeds.jsonl"
    rows = [
        {"id": None, "title": "Row0", "type": None, "source": None, "refined_content": "alpha", "content": ""},
        {"id": "", "title": " ", "type": "t1", "source": "s1", "refined_content": "   ", "content": ""},
        {"id": "dup_id", "title": "Row2", "type": "t2", "source": "s2", "refined_content": "", "content": "beta"},
        {"id": "dup_id", "title": "Row3", "type": "t3", "source": "s3", "refined_content": "gamma", "content": ""},
        {"id": None, "title": None, "type": "t4", "source": "s4", "refined_content": "delta", "content": ""},
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Slice offset=1, limit=4 -> skips row 1 (empty), preserves global_idx=4 -> row_000004
    cfg = AugmentationConfig(
        dataset=str(jsonl_path),
        offset=1,
        limit=4,
        dry_run=True,
        output_dir=tmp_path / "out",
    )
    docs, stats = load_seed_documents(cfg)
    assert stats.total_rows == 4
    assert stats.loaded == 3
    assert stats.skipped_empty == 1
    assert [d.seed_id for d in docs] == ["dup_id", "dup_id_dup2", "row_000004"]
    assert docs[2].title == "row_000004"

    # Also verify local Parquet loading with custom columns
    pq_path = tmp_path / "custom.parquet"
    table = pa.table(
        {
            "doc_id": ["p1", "p2"],
            "markdown_body": ["# Heading\nBody 1", "Body 2"],
            "category": ["catA", "catB"],
        }
    )
    pq.write_table(table, pq_path)

    pq_cfg = AugmentationConfig(
        dataset=str(pq_path),
        text_column="markdown_body",
        id_column="doc_id",
        type_column="category",
        dry_run=True,
        output_dir=tmp_path / "out2",
    )
    pq_docs, pq_stats = load_seed_documents(pq_cfg)
    assert pq_stats.loaded == 2
    assert pq_docs[0].seed_id == "p1"
    assert pq_docs[0].type == "catA"
    assert pq_docs[0].title == "p1"


def test_ingestion_missing_file_or_column_errors(tmp_path: Path) -> None:
    missing_cfg = AugmentationConfig(
        dataset=str(tmp_path / "does_not_exist.jsonl"),
        dry_run=True,
        output_dir=tmp_path / "out",
    )
    with pytest.raises(FileNotFoundError):
        load_seed_documents(missing_cfg)

    bad_config_cfg = AugmentationConfig(
        dataset=str(tmp_path / "local.jsonl"),
        dataset_config="custom_cfg",
        dry_run=True,
        output_dir=tmp_path / "out",
    )
    (tmp_path / "local.jsonl").write_text('{"content": "hi"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="dataset-config"):
        load_seed_documents(bad_config_cfg)

    bad_col_cfg = AugmentationConfig(
        dataset=str(tmp_path / "local.jsonl"),
        text_column="missing_col",
        dry_run=True,
        output_dir=tmp_path / "out",
    )
    with pytest.raises(ValueError, match="missing_col"):
        load_seed_documents(bad_col_cfg)


def test_tiktoken_handles_endoftext_and_budget_calculation(tmp_path: Path) -> None:
    count_tokens, is_fallback = build_token_counter(None)
    assert is_fallback is True
    assert count_tokens("payload <|endoftext|> marker") > 0

    cfg = AugmentationConfig(
        dataset="local.jsonl",
        dry_run=True,
        output_dir=tmp_path / "out",
        max_model_len=65536,
        max_chunk_tokens=32768,
        planner_max_tokens=4096,
        augmenter_max_tokens=8192,
    )
    # available = 65536 - 1350 - 8192 = 55994; * 0.75 = 41995 -> capped at 32768
    assert compute_effective_chunk_budget(cfg, prompt_overhead=1350, is_fallback_tokenizer=True) == 32768

    tight_cfg = AugmentationConfig(
        dataset="local.jsonl",
        dry_run=True,
        output_dir=tmp_path / "out",
        max_model_len=9000,
        max_chunk_tokens=32768,
        planner_max_tokens=4096,
        augmenter_max_tokens=8192,
    )
    with pytest.raises(ValueError, match="too small"):
        compute_effective_chunk_budget(tight_cfg, prompt_overhead=1350, is_fallback_tokenizer=True)


def test_chunking_fence_preservation_breadcrumbs_and_merge_cap() -> None:
    count_tokens, _ = build_token_counter(None)

    code_block = (
        "```python\n"
        + "\n".join(f"# comment line {i}\nprint('value_{i}')" for i in range(5))
        + "\n```\n"
    )
    doc_text = (
        "# Tool Guide\n\n"
        + ("Introductory overview of network reconnaissance techniques and port auditing. " * 6)
        + "\n\n## Enumeration\n\n"
        + code_block
        + "\n## Remediation\n\n"
        + ("Apply least privilege and egress filtering across internal subnets. " * 12)
        + "\n\nTail note."
    )
    doc = SeedDocument(
        seed_id="doc1",
        title="Tool Guide",
        type="Tools",
        source="unit",
        text=doc_text,
        text_column="refined_content",
    )

    chunks = chunk_seed_document(doc, max_tokens=160, min_tokens=30, count_tokens=count_tokens)
    assert len(chunks) >= 2
    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_idx == idx
        assert chunk.chunk_id == f"doc1::c{idx}"
        assert chunk.chunk_tokens <= 160
        assert count_tokens(chunk.seed_data) == chunk.chunk_tokens

    # Ensure code fence was not split mid-block across chunks
    fence_chunks = [c for c in chunks if "```python" in c.seed_data]
    assert len(fence_chunks) == 1
    assert fence_chunks[0].seed_data.count("```") == 2

    # Ensure chunks 1..N start with breadcrumb and do not duplicate '# Tool Guide'
    assert chunks[1].seed_data.startswith("# Tool Guide\n")
    assert chunks[1].seed_data.count("# Tool Guide") == 1


def test_chunking_oversized_single_line_binary_search() -> None:
    count_tokens, _ = build_token_counter(None)
    oversized = "A0B1C2D3E4F5 " * 200
    doc = SeedDocument(
        seed_id="hexdoc",
        title="Hex Dump",
        type="",
        source="unit",
        text=oversized,
        text_column="content",
    )
    chunks = chunk_seed_document(doc, max_tokens=120, min_tokens=20, count_tokens=count_tokens)
    assert len(chunks) >= 3
    assert all(c.chunk_tokens <= 120 for c in chunks)


def test_chunking_h3_tilde_fences_breadcrumb_truncation_and_tail_merge() -> None:
    count_tokens, _ = build_token_counter(None)

    tilde_block = "~~~\necho hello\necho world\n~~~\n"
    h3_doc = SeedDocument(
        seed_id="h3doc",
        title="Very Long Cybersecurity Document Title " * 8,
        type="",
        source="unit",
        text=(
            "### Subtopic Alpha\n\n"
            + ("Paragraph detailing defensive controls and auditing procedures. " * 10)
            + "\n\n### Subtopic Beta\n\n"
            + tilde_block
            + ("Additional analysis of kernel telemetry and firewall rules. " * 10)
            + "\n\n### Tiny Tail\n\nEnd."
        ),
        text_column="content",
    )
    chunks = chunk_seed_document(h3_doc, max_tokens=140, min_tokens=40, count_tokens=count_tokens)
    assert len(chunks) >= 2
    assert all(c.chunk_tokens <= 140 for c in chunks)
    # Tiny tail should merge into preceding chunk when within max_tokens
    assert "End." in chunks[-1].seed_data
    assert any("~~~" in c.seed_data and c.seed_data.count("~~~") == 2 for c in chunks)

    # Empty title fallback still chunks cleanly without crashing
    empty_title_doc = SeedDocument(
        seed_id="empty_title",
        title="   ",
        type="",
        source="unit",
        text="Word " * 120,
        text_column="content",
    )
    et_chunks = chunk_seed_document(empty_title_doc, max_tokens=80, min_tokens=10, count_tokens=count_tokens)
    assert len(et_chunks) >= 2
    assert all(c.chunk_tokens <= 80 for c in et_chunks)


def test_chunking_oversized_fenced_code_block_preserves_balanced_fences() -> None:
    count_tokens, _ = build_token_counter(None)
    code_lines = [f"def fn_{i}(x):\n    return x + {i}  # payload padding value" for i in range(16)]
    fenced_text = "```python\n" + "\n".join(code_lines) + "\n```\n"
    doc = SeedDocument(
        seed_id="big_code",
        title="Big Code",
        type="Skills",
        source="unit",
        text=fenced_text,
        text_column="refined_content",
    )

    chunks = chunk_seed_document(doc, max_tokens=120, min_tokens=10, count_tokens=count_tokens)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert chunk.chunk_tokens <= 120
        assert "```python\n" in chunk.seed_data
        assert chunk.seed_data.count("```") == 2
        assert chunk.seed_data.rstrip().endswith("```")
