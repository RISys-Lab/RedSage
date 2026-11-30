"""Deterministic validators for Stage 1 Planner plans and Stage 2 Augmenter dialogues."""

from __future__ import annotations

import re
from dataclasses import dataclass

from agentic_augmentation.parser import AugmentationPlanItem, ParsedConversation, ParseResult

_FENCE_LINE_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})")
_PROTOCOL_TAG_RE = re.compile(r"<\|(?:start|title|system|user|assistant|end)\|>")

_PLACEHOLDER_SUBSTRINGS = (
    "[conversation title]",
    "[system prompt for the custom assistant",
    "[user's initial question",
    "[user’s initial question",
    "[assistant's detailed",
    "[assistant’s detailed",
    "[follow-up question",
)

_META_PROMPT_LEAK_SUBSTRINGS = (
    "your goal is to create enriched synthetic",
    "data augmentation agent",
    "provided seed data and augmentation types",
)


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of deterministic validation."""

    valid: bool
    errors: list[str]


def validate_plans(
    plans: list[AugmentationPlanItem],
    max_plans_per_chunk: int | None = None,
) -> tuple[list[AugmentationPlanItem], ValidationResult]:
    """Validate non-empty Planner plans and optionally apply max_plans_per_chunk cap."""
    if not plans:
        return [], ValidationResult(valid=False, errors=["empty_plans"])

    trimmed = plans[:max_plans_per_chunk] if max_plans_per_chunk is not None else list(plans)
    return trimmed, ValidationResult(valid=True, errors=[])


def _strip_fenced_and_inline_code(text: str) -> str:
    """Return text outside fenced code blocks and inline backtick spans."""
    non_fenced_lines: list[str] = []
    fence_state: tuple[str, int] | None = None

    for line in text.splitlines():
        match = _FENCE_LINE_RE.match(line)
        if fence_state is None:
            if match is not None:
                marker = match.group(1)
                fence_state = (marker[0], len(marker))
                continue
            non_fenced_lines.append(line)
        else:
            if match is not None:
                marker = match.group(1)
                open_char, open_len = fence_state
                if (
                    marker[0] == open_char
                    and len(marker) >= open_len
                    and not line[match.end() :].strip()
                ):
                    fence_state = None

    plain_text = "\n".join(non_fenced_lines)

    # Strip inline backtick code spans (`...`, ``...``, etc.)
    out: list[str] = []
    i = 0
    n = len(plain_text)
    while i < n:
        if plain_text[i] != "`":
            out.append(plain_text[i])
            i += 1
            continue

        run_len = 0
        while i + run_len < n and plain_text[i + run_len] == "`":
            run_len += 1
        delimiter = "`" * run_len

        close_idx = plain_text.find(delimiter, i + run_len)
        while close_idx != -1:
            before_ok = plain_text[close_idx - 1] != "`"
            after_pos = close_idx + run_len
            after_ok = after_pos >= n or plain_text[after_pos] != "`"
            if before_ok and after_ok:
                break
            close_idx = plain_text.find(delimiter, after_pos)

        if close_idx != -1:
            i = close_idx + run_len
        else:
            out.append(delimiter)
            i += run_len

    return "".join(out)


def _validate_single_conversation(conv: ParsedConversation, block_idx: int) -> list[str]:
    errors: list[str] = []
    prefix = f"block[{block_idx}]"

    if not conv.conv_title.strip():
        errors.append(f"{prefix}:empty_conv_title")

    title_lower = conv.conv_title.casefold()
    for placeholder in _PLACEHOLDER_SUBSTRINGS:
        if placeholder in title_lower:
            errors.append(f"{prefix}:placeholder_leak_title")
            break

    if _PROTOCOL_TAG_RE.search(_strip_fenced_and_inline_code(conv.conv_title)):
        errors.append(f"{prefix}:protocol_marker_leak_title")

    turns = conv.conversations
    if len(turns) < 3:
        errors.append(f"{prefix}:too_few_turns({len(turns)})")
        return errors

    if turns[0].role != "system":
        errors.append(f"{prefix}:missing_leading_system")

    expected_role = "user"
    for turn_idx, msg in enumerate(turns[1:], start=1):
        if msg.role != expected_role:
            errors.append(
                f"{prefix}:invalid_turn_order_at_{turn_idx}(expected={expected_role},got={msg.role})"
            )
            break
        expected_role = "assistant" if expected_role == "user" else "user"

    if turns[-1].role != "assistant":
        errors.append(f"{prefix}:must_end_with_assistant")

    for turn_idx, msg in enumerate(turns):
        if not msg.content.strip():
            errors.append(f"{prefix}:empty_content_turn_{turn_idx}")
            continue

        content_lower = msg.content.casefold()
        for placeholder in _PLACEHOLDER_SUBSTRINGS:
            if placeholder in content_lower:
                errors.append(f"{prefix}:placeholder_leak_turn_{turn_idx}")
                break

        if msg.role == "system":
            for leak in _META_PROMPT_LEAK_SUBSTRINGS:
                if leak in content_lower:
                    errors.append(f"{prefix}:system_meta_prompt_leak")
                    break

        outside_code = _strip_fenced_and_inline_code(msg.content)
        if _PROTOCOL_TAG_RE.search(outside_code):
            errors.append(f"{prefix}:protocol_marker_leak_turn_{turn_idx}")

    return errors


def validate_augmenter_response(
    parse_result: ParseResult,
    finish_reason: str | None = None,
) -> ValidationResult:
    """Validate Stage 2 Augmenter ParseResult all-or-nothing per LLM call."""
    errors: list[str] = []

    if finish_reason == "length":
        errors.append("truncated_output")

    if parse_result.parse_errors:
        errors.extend(parse_result.parse_errors)

    if parse_result.unclosed_fence and "unclosed_code_fence" not in errors:
        errors.append("unclosed_code_fence")

    if not parse_result.conversations:
        errors.append("no_parsed_conversations")

    for idx, conv in enumerate(parse_result.conversations):
        errors.extend(_validate_single_conversation(conv, idx))

    # Deduplicate errors while preserving order
    deduped = list(dict.fromkeys(errors))
    return ValidationResult(valid=len(deduped) == 0, errors=deduped)
