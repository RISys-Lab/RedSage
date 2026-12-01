"""Shared pytest configuration and fixtures for agentic_augmentation tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


@pytest.fixture
def sample_seed_jsonl() -> Path:
    """Return path to the ungated 2-row sample_seed.jsonl fixture."""
    return Path(__file__).resolve().parents[1] / "examples" / "sample_seed.jsonl"
