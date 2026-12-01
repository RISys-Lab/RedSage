"""Token counting, context-window budgeting, and fence-aware Markdown chunking."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

import tiktoken

from agentic_augmentation.config import AugmentationConfig
from agentic_augmentation.ingestion import SeedDocument

_FENCE_OPEN_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})")
_HEADING_RE = re.compile(r"^(#{1,3})[ \t]+(.+?)\s*$")
_MAX_BREADCRUMB_TOKENS = 128
_MIN_EFFECTIVE_CHUNK_BUDGET = 1024


@dataclass(frozen=True)
class SeedChunk:
    """Immutable Markdown chunk produced during Stage 0."""

    chunk_id: str
    seed_id: str
    chunk_idx: int
    title: str
    type: str
    source: str
    text_column: str
    seed_data: str
    chunk_tokens: int


def build_token_counter(tokenizer_name: str | None = None) -> tuple[Callable[[str], int], bool]:
    """Build a token-counting callable and flag indicating fallback tiktoken usage."""
    if tokenizer_name is None:
        encoding = tiktoken.get_encoding("gpt2")

        def _count_gpt2(text: str) -> int:
            return len(encoding.encode(text, disallowed_special=()))

        return _count_gpt2, True

    from transformers import AutoTokenizer

    hf_tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def _count_hf(text: str) -> int:
        return len(hf_tokenizer.encode(text, add_special_tokens=False))

    return _count_hf, False


def compute_effective_chunk_budget(
    cfg: AugmentationConfig,
    prompt_overhead: int,
    is_fallback_tokenizer: bool,
) -> int:
    """Compute safe per-chunk token budget and fail fast if context window is too small."""
    safety_factor = 0.75 if is_fallback_tokenizer else 0.95
    reserved_output = max(cfg.planner_max_tokens, cfg.augmenter_max_tokens)
    available_ctx = cfg.max_model_len - prompt_overhead - reserved_output
    scaled_ctx = int(available_ctx * safety_factor)
    effective_budget = min(cfg.max_chunk_tokens, scaled_ctx)

    if effective_budget < _MIN_EFFECTIVE_CHUNK_BUDGET:
        raise ValueError(
            "Effective chunk token budget is too small "
            f"({effective_budget} < {_MIN_EFFECTIVE_CHUNK_BUDGET}). "
            f"Breakdown: max_model_len={cfg.max_model_len}, prompt_overhead={prompt_overhead}, "
            f"reserved_output={reserved_output}, available_ctx={available_ctx}, "
            f"safety_factor={safety_factor}, max_chunk_tokens={cfg.max_chunk_tokens}. "
            "Increase --max-model-len, lower --augmenter-max-tokens, or pass --tokenizer."
        )

    return effective_budget


def _update_fence_state(
    line: str,
    fence_state: tuple[str, int] | None,
) -> tuple[str, int] | None:
    stripped_right = line.rstrip("\r\n")
    match = _FENCE_OPEN_RE.match(stripped_right)
    if match is None:
        return fence_state

    marker = match.group(1)
    fence_char = marker[0]
    fence_len = len(marker)

    if fence_state is None:
        return (fence_char, fence_len)

    open_char, open_len = fence_state
    if fence_char == open_char and fence_len >= open_len:
        # Closing fence lines contain only optional trailing whitespace after the fence chars
        after = stripped_right[match.end() :].strip()
        if not after:
            return None
    return fence_state


def _split_at_heading_level(text: str, level: int) -> list[str]:
    """Split text at `# ` / `## ` / `### ` headings outside fenced code blocks."""
    lines = text.splitlines(keepends=True)
    if not lines:
        return []

    prefix = "#" * level
    heading_pattern = re.compile(rf"^{re.escape(prefix)}[ \t]+\S")

    sections: list[str] = []
    current: list[str] = []
    fence_state: tuple[str, int] | None = None

    for line in lines:
        was_in_fence = fence_state is not None
        next_fence_state = _update_fence_state(line, fence_state)

        if not was_in_fence and next_fence_state is None and heading_pattern.match(line) and current:
            sections.append("".join(current))
            current = [line]
        else:
            current.append(line)

        fence_state = next_fence_state

    if current:
        sections.append("".join(current))
    return sections


def _split_outside_fences(text: str, separator_mode: str) -> list[str]:
    """Split text on blank lines (`paragraph`) or newlines (`line`) while keeping fences atomic."""
    lines = text.splitlines(keepends=True)
    if not lines:
        return []

    units: list[str] = []
    current: list[str] = []
    fence_state: tuple[str, int] | None = None

    for line in lines:
        was_in_fence = fence_state is not None
        next_fence_state = _update_fence_state(line, fence_state)
        in_fence = was_in_fence or (next_fence_state is not None)

        if separator_mode == "paragraph":
            if not in_fence and not line.strip():
                if current:
                    current.append(line)
                    units.append("".join(current))
                    current = []
                else:
                    # Attach standalone blank line to the next unit if one follows
                    current.append(line)
            else:
                current.append(line)
        elif separator_mode == "line":
            current.append(line)
            if not in_fence:
                units.append("".join(current))
                current = []
        else:
            raise ValueError(f"Unsupported separator_mode: {separator_mode}")

        fence_state = next_fence_state

    if current:
        units.append("".join(current))

    return [u for u in units if u]


def _binary_slice_text(
    text: str,
    max_tokens: int,
    count_tokens: Callable[[str], int],
) -> list[str]:
    """Hard-split an oversized atomic block via binary search over character positions."""
    pieces: list[str] = []
    start = 0
    length = len(text)

    while start < length:
        if count_tokens(text[start:]) <= max_tokens:
            pieces.append(text[start:])
            break

        lo = 1
        hi = length - start
        best = 1
        while lo <= hi:
            mid = (lo + hi) // 2
            candidate = text[start : start + mid]
            if count_tokens(candidate) <= max_tokens:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1

        pieces.append(text[start : start + best])
        start += best

    return pieces


def _split_oversized_fenced_block(
    text: str,
    max_tokens: int,
    count_tokens: Callable[[str], int],
) -> list[str] | None:
    """Split a single oversized fenced code block into balanced fenced slices."""
    lines = text.splitlines(keepends=True)
    if not lines:
        return None

    first_idx = 0
    while first_idx < len(lines) and not lines[first_idx].strip():
        first_idx += 1
    last_idx = len(lines) - 1
    while last_idx > first_idx and not lines[last_idx].strip():
        last_idx -= 1

    if first_idx >= len(lines):
        return None

    open_match = _FENCE_OPEN_RE.match(lines[first_idx].rstrip("\r\n"))
    if open_match is None:
        return None

    open_marker = open_match.group(1)
    open_char = open_marker[0]
    open_len = len(open_marker)
    open_header = lines[first_idx]
    if not open_header.endswith("\n"):
        open_header += "\n"

    close_match = _FENCE_OPEN_RE.match(lines[last_idx].rstrip("\r\n")) if last_idx > first_idx else None
    has_explicit_close = (
        close_match is not None
        and close_match.group(1)[0] == open_char
        and len(close_match.group(1)) >= open_len
        and not lines[last_idx].rstrip("\r\n")[close_match.end() :].strip()
    )
    if has_explicit_close:
        close_footer = lines[last_idx]
        body_lines = lines[first_idx + 1 : last_idx]
    else:
        close_footer = f"{open_char * open_len}\n"
        body_lines = lines[first_idx + 1 :]

    # Ensure there is no intermediate closing fence inside body_lines (multiple blocks).
    fence_state: tuple[str, int] | None = (open_char, open_len)
    for body_line in body_lines:
        fence_state = _update_fence_state(body_line, fence_state)
        if fence_state is None:
            return None

    if not close_footer.endswith("\n"):
        close_footer += "\n"

    wrapper_tokens = count_tokens(open_header + close_footer)
    if wrapper_tokens >= max_tokens:
        return None

    inner_budget = max(1, max_tokens - wrapper_tokens)
    atomic_pieces: list[str] = []
    for body_line in body_lines:
        if count_tokens(open_header + body_line + close_footer) <= max_tokens:
            atomic_pieces.append(body_line)
        else:
            atomic_pieces.extend(_binary_slice_text(body_line, inner_budget, count_tokens))

    if not atomic_pieces:
        return [open_header + close_footer]

    slices: list[str] = []
    current_body = ""
    for piece in atomic_pieces:
        candidate_body = current_body + piece
        body_with_nl = (
            candidate_body if (not candidate_body or candidate_body.endswith("\n")) else candidate_body + "\n"
        )
        candidate = open_header + body_with_nl + close_footer
        if current_body and count_tokens(candidate) > max_tokens:
            flushed_body = current_body if current_body.endswith("\n") else current_body + "\n"
            slices.append(open_header + flushed_body + close_footer)
            current_body = piece
        else:
            current_body = candidate_body

    if current_body:
        flushed_body = current_body if current_body.endswith("\n") else current_body + "\n"
        slices.append(open_header + flushed_body + close_footer)

    return slices


def _split_block_within_budget(
    text: str,
    max_tokens: int,
    count_tokens: Callable[[str], int],
    stage: int = 0,
) -> list[str]:
    """Recursively split text down Markdown hierarchy so every leaf fits max_tokens."""
    if not text:
        return []
    if count_tokens(text) <= max_tokens:
        return [text]

    if stage == 0:
        parts = _split_at_heading_level(text, 1)
    elif stage == 1:
        parts = _split_at_heading_level(text, 2)
    elif stage == 2:
        parts = _split_at_heading_level(text, 3)
    elif stage == 3:
        parts = _split_outside_fences(text, "paragraph")
    elif stage == 4:
        parts = _split_outside_fences(text, "line")
    else:
        fenced_parts = _split_oversized_fenced_block(text, max_tokens, count_tokens)
        if fenced_parts is not None:
            return fenced_parts
        return _binary_slice_text(text, max_tokens, count_tokens)

    # If the current split level did not break the block into smaller pieces, advance immediately
    if len(parts) <= 1:
        return _split_block_within_budget(text, max_tokens, count_tokens, stage + 1)

    result: list[str] = []
    for part in parts:
        if count_tokens(part) <= max_tokens:
            result.append(part)
        else:
            result.extend(_split_block_within_budget(part, max_tokens, count_tokens, stage + 1))
    return result


def _advance_heading_stack(
    text: str,
    stack: list[str | None],
) -> None:
    """Update active [h1, h2, h3] heading titles while ignoring fenced code blocks."""
    fence_state: tuple[str, int] | None = None
    for line in text.splitlines():
        was_in_fence = fence_state is not None
        next_fence_state = _update_fence_state(line, fence_state)
        if not was_in_fence and next_fence_state is None:
            match = _HEADING_RE.match(line)
            if match:
                level = len(match.group(1))
                heading_text = match.group(2).strip()
                stack[level - 1] = heading_text
                for lower in range(level, 3):
                    stack[lower] = None
        fence_state = next_fence_state


def _format_breadcrumb(
    doc_title: str,
    stack: list[str | None],
    max_breadcrumb_tokens: int,
    count_tokens: Callable[[str], int],
) -> str:
    """Build a compact Markdown breadcrumb header capped at max_breadcrumb_tokens."""
    if max_breadcrumb_tokens <= 0:
        return ""

    clean_title = doc_title.strip()
    lines: list[str] = []
    if clean_title:
        lines.append(f"# {clean_title}")

    h1, h2, h3 = stack
    if h1 and (not clean_title or h1.casefold() != clean_title.casefold()):
        lines.append(f"# {h1}")
    if h2:
        lines.append(f"## {h2}")
    if h3:
        lines.append(f"### {h3}")

    if not lines:
        return ""

    # Trim deepest heading levels first if breadcrumb exceeds token cap
    while lines:
        candidate = "\n".join(lines) + "\n\n"
        if count_tokens(candidate) <= max_breadcrumb_tokens:
            return candidate
        if len(lines) == 1:
            # Truncate single oversized title line cleanly
            header_line = lines[0]
            sliced = _binary_slice_text(
                header_line,
                max(1, max_breadcrumb_tokens - count_tokens("\n\n")),
                count_tokens,
            )
            if sliced:
                candidate = sliced[0].rstrip() + "\n\n"
                if count_tokens(candidate) <= max_breadcrumb_tokens:
                    return candidate
            return ""
        lines.pop()

    return ""


def _pack_units(
    units: list[str],
    body_budget: int,
    count_tokens: Callable[[str], int],
) -> tuple[str, list[str]]:
    """Greedily pack leading units whose concatenated token count fits body_budget."""
    if not units:
        return "", []

    first = units[0]
    if count_tokens(first) > body_budget:
        sub_units = _split_block_within_budget(first, body_budget, count_tokens)
        units = sub_units + units[1:]

    acc = units[0]
    idx = 1
    while idx < len(units):
        candidate = acc + units[idx]
        if count_tokens(candidate) <= body_budget:
            acc = candidate
            idx += 1
        else:
            break

    return acc, units[idx:]


def chunk_seed_document(
    doc: SeedDocument,
    max_tokens: int,
    min_tokens: int,
    count_tokens: Callable[[str], int],
) -> list[SeedChunk]:
    """Split a SeedDocument into fence-safe Markdown chunks within max_tokens."""
    if max_tokens <= 0:
        raise ValueError(f"max_tokens must be positive, got {max_tokens}")

    total_tokens = count_tokens(doc.text)
    if total_tokens <= max_tokens:
        return [
            SeedChunk(
                chunk_id=f"{doc.seed_id}::c0",
                seed_id=doc.seed_id,
                chunk_idx=0,
                title=doc.title,
                type=doc.type,
                source=doc.source,
                text_column=doc.text_column,
                seed_data=doc.text,
                chunk_tokens=total_tokens,
            )
        ]

    max_bc_cap = min(_MAX_BREADCRUMB_TOKENS, max(0, max_tokens // 4))
    initial_body_budget = max(1, max_tokens - max_bc_cap)
    remaining_units = _split_block_within_budget(doc.text, initial_body_budget, count_tokens)

    raw_chunks: list[tuple[str, str, int]] = []
    heading_stack: list[str | None] = [None, None, None]

    while remaining_units:
        chunk_idx = len(raw_chunks)
        breadcrumb = (
            ""
            if chunk_idx == 0
            else _format_breadcrumb(doc.title, heading_stack, max_bc_cap, count_tokens)
        )
        bc_tokens = count_tokens(breadcrumb) if breadcrumb else 0
        body_budget = max(1, max_tokens - bc_tokens)

        body, remaining_units = _pack_units(remaining_units, body_budget, count_tokens)
        combined = breadcrumb + body
        combined_tokens = count_tokens(combined)

        # Guard against BPE boundary merge adding 1-2 tokens across breadcrumb + body
        while combined_tokens > max_tokens and body:
            narrowed_budget = max(1, body_budget - (combined_tokens - max_tokens) - 1)
            re_split = _split_block_within_budget(body, narrowed_budget, count_tokens)
            if len(re_split) <= 1 and len(body) > 1:
                re_split = _binary_slice_text(body, narrowed_budget, count_tokens)
            body = re_split[0]
            remaining_units = re_split[1:] + remaining_units
            combined = breadcrumb + body
            combined_tokens = count_tokens(combined)
            body_budget = narrowed_budget

        _advance_heading_stack(body, heading_stack)
        raw_chunks.append((breadcrumb, body, combined_tokens))

    # Merge tiny trailing fragment into preceding chunk only if it stays within max_tokens
    if len(raw_chunks) >= 2 and min_tokens > 0 and raw_chunks[-1][2] < min_tokens:
        prev_bc, prev_body, _ = raw_chunks[-2]
        _, last_body, _ = raw_chunks[-1]
        merged_text = prev_bc + prev_body + last_body
        merged_tokens = count_tokens(merged_text)
        if merged_tokens <= max_tokens:
            raw_chunks[-2] = (prev_bc, prev_body + last_body, merged_tokens)
            raw_chunks.pop()

    return [
        SeedChunk(
            chunk_id=f"{doc.seed_id}::c{idx}",
            seed_id=doc.seed_id,
            chunk_idx=idx,
            title=doc.title,
            type=doc.type,
            source=doc.source,
            text_column=doc.text_column,
            seed_data=bc + body,
            chunk_tokens=tokens,
        )
        for idx, (bc, body, tokens) in enumerate(raw_chunks)
    ]
