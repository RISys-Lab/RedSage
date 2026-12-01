"""Planner JSON parser and fence-aware stateful Augmenter <|...|> lexer."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

import json_repair
from pydantic import BaseModel, Field

_THINK_BLOCK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_FENCE_LINE_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})")
_HR_SEPARATOR_RE = re.compile(r"^-{3,}$")

_PROTOCOL_PREFIXES = (
    "<|start|>",
    "<|title|>:",
    "<|system|>:",
    "<|user|>:",
    "<|assistant|>:",
    "<|end|>",
)


class AugmentationType(BaseModel):
    """Single augmentation strategy proposed under a skill set."""

    type: str = Field(description="Descriptive Augmentation Type Name or Title")
    description: str = Field(description="Brief explanation of the augmentation strategy")


class AugmentationPlan(BaseModel):
    """Skill set grouping multiple augmentation types."""

    name: str = Field(description="Skill Set Name")
    augmentation_types: list[AugmentationType]


class SkillSet(BaseModel):
    """Top-level Stage 1 Planner JSON output schema."""

    skill_sets: list[AugmentationPlan]


class AugmentationPlanItem(BaseModel):
    """Flattened augmentation plan item passed to Stage 2 Augmenter."""

    title: str
    type: str
    description: str


class Message(BaseModel):
    """Single dialogue turn in a parsed conversation."""

    role: Literal["system", "user", "assistant"]
    content: str


class ParsedConversation(BaseModel):
    """Parsed conversation block matching RedSage-Conv fields."""

    conv_title: str
    conversations: list[Message]


@dataclass(frozen=True)
class ParseResult:
    """Result of lexing an Augmenter response."""

    conversations: list[ParsedConversation]
    parse_errors: list[str]
    unclosed_fence: bool
    stripped_think_block: bool


def strip_think_blocks(text: str) -> tuple[str, bool]:
    """Strip leading <think>...</think> reasoning blocks if present."""
    stripped_any = False
    current = text
    while True:
        match = _THINK_BLOCK_RE.match(current)
        if not match:
            break
        stripped_any = True
        current = current[match.end() :]
    return current, stripped_any


def parse_planner_output(raw_text: str) -> list[AugmentationPlanItem]:
    """Parse Stage 1 Planner output into deduplicated AugmentationPlanItem entries."""
    cleaned, _ = strip_think_blocks(raw_text)
    cleaned = cleaned.strip()
    if not cleaned:
        raise ValueError("Planner output is empty.")

    fence_match = _JSON_FENCE_RE.search(cleaned)
    candidate = fence_match.group(1).strip() if fence_match else cleaned

    parsed_obj: object
    try:
        parsed_obj = json.loads(candidate)
    except json.JSONDecodeError:
        parsed_obj = json_repair.loads(candidate)

    if not isinstance(parsed_obj, dict):
        raise ValueError(
            f"Planner output did not decode to a JSON object (got {type(parsed_obj).__name__})."
        )

    skill_set = SkillSet.model_validate(parsed_obj)

    items: list[AugmentationPlanItem] = []
    seen_keys: set[tuple[str, str]] = set()
    for plan in skill_set.skill_sets:
        title = plan.name.strip()
        if not title:
            raise ValueError("Planner skill_set 'name' must not be empty.")
        for aug_type in plan.augmentation_types:
            type_name = aug_type.type.strip()
            description = aug_type.description.strip()
            if not type_name or not description:
                raise ValueError(
                    "Planner augmentation_type 'type' and 'description' must not be empty."
                )
            dedup_key = (title.casefold(), type_name.casefold())
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            items.append(
                AugmentationPlanItem(
                    title=title,
                    type=type_name,
                    description=description,
                )
            )

    return items


def _is_protocol_marker_line(stripped_line: str) -> bool:
    return (
        stripped_line == "<|start|>"
        or stripped_line == "<|end|>"
        or stripped_line.startswith("<|title|>:")
        or stripped_line.startswith("<|system|>:")
        or stripped_line.startswith("<|user|>:")
        or stripped_line.startswith("<|assistant|>:")
    )


def _update_fence_state(
    line: str,
    fence_state: tuple[str, int] | None,
) -> tuple[str, int] | None:
    match = _FENCE_LINE_RE.match(line)
    if match is None:
        return fence_state

    marker = match.group(1)
    fence_char = marker[0]
    fence_len = len(marker)

    if fence_state is None:
        return (fence_char, fence_len)

    open_char, open_len = fence_state
    if fence_char == open_char and fence_len >= open_len and not line[match.end() :].strip():
        return None
    return fence_state


def _trim_outer_blank_lines(lines: list[str]) -> str:
    start = 0
    end = len(lines)
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    return "\n".join(lines[start:end])


def _has_matching_close_fence(
    lines: list[str],
    start_idx: int,
    fence_state: tuple[str, int],
    *,
    current_is_end_marker: bool,
) -> bool:
    """Return True if an open fence actually closes cleanly later in the current block."""
    open_char, open_len = fence_state
    close_idx: int | None = None

    for idx in range(start_idx + 1, len(lines)):
        line = lines[idx]
        stripped = line.strip()
        if (
            stripped.startswith("<|system|>:")
            or stripped.startswith("<|user|>:")
            or stripped.startswith("<|assistant|>:")
        ):
            colon_idx = stripped.find(":")
            first_line = stripped[colon_idx + 1 :].strip()
            role_match = _FENCE_LINE_RE.match(first_line) if first_line else None
            if role_match is not None:
                role_marker = role_match.group(1)
                if role_marker[0] == open_char and len(role_marker) >= open_len:
                    # A later turn opened a matching fence before the prior fence closed.
                    return False

        match = _FENCE_LINE_RE.match(line)
        if match is not None:
            marker = match.group(1)
            if marker[0] == open_char and len(marker) >= open_len:
                if line[match.end() :].strip():
                    # A new opening fence with an info string means the prior fence was unclosed.
                    return False
                close_idx = idx
                break

    if close_idx is None:
        return False

    local_fence: tuple[str, int] | None = None
    for idx in range(close_idx + 1, len(lines)):
        line = lines[idx]
        stripped = line.strip()

        if local_fence is None:
            if stripped == "<|end|>":
                return True
            if (
                stripped.startswith("<|system|>:")
                or stripped.startswith("<|user|>:")
                or stripped.startswith("<|assistant|>:")
            ):
                colon_idx = stripped.find(":")
                first_line = stripped[colon_idx + 1 :].strip()
                if first_line:
                    local_fence = _update_fence_state(first_line, local_fence)
                continue

        local_fence = _update_fence_state(line, local_fence)

    if current_is_end_marker:
        return False
    return local_fence is None


def parse_augmenter_output(raw_text: str) -> ParseResult:
    """Lex Stage 2 Augmenter <|...|> conversation blocks while preserving Markdown indentation."""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned, stripped_think = strip_think_blocks(normalized)

    conversations: list[ParsedConversation] = []
    parse_errors: list[str] = []
    saw_unclosed_fence = False
    in_code_fence: tuple[str, int] | None = None

    in_block = False
    has_title = False
    current_title = ""
    messages: list[Message] = []
    current_role: Literal["system", "user", "assistant"] | None = None
    content_lines: list[str] = []

    def _flush_turn() -> None:
        nonlocal current_role, content_lines
        if current_role is not None:
            messages.append(
                Message(
                    role=current_role,
                    content=_trim_outer_blank_lines(content_lines),
                )
            )
            current_role = None
            content_lines = []

    def _reset_block() -> None:
        nonlocal in_block, has_title, current_title, messages, current_role, content_lines
        in_block = False
        has_title = False
        current_title = ""
        messages = []
        current_role = None
        content_lines = []

    lines = cleaned.split("\n")
    for idx, line in enumerate(lines):
        stripped = line.strip()

        if in_code_fence is not None:
            if _is_protocol_marker_line(stripped) and not _has_matching_close_fence(
                lines,
                idx,
                in_code_fence,
                current_is_end_marker=(stripped == "<|end|>"),
            ):
                parse_errors.append("unclosed_code_fence")
                saw_unclosed_fence = True
                in_code_fence = None
                # Fall through to handle the protocol marker cleanly
            else:
                in_code_fence = _update_fence_state(line, in_code_fence)
                if in_block and current_role is not None:
                    content_lines.append(line)
                continue

        # Outside open code fence
        if _HR_SEPARATOR_RE.match(stripped) and current_role is None:
            continue

        if stripped == "<|start|>":
            if in_block:
                parse_errors.append("missing_end_marker")
                _reset_block()
            in_block = True
            continue

        if stripped.startswith("<|title|>:"):
            if in_block and (has_title or messages or current_role is not None):
                parse_errors.append("missing_end_marker")
                _reset_block()
            in_block = True
            has_title = True
            current_title = stripped[len("<|title|>:") :].strip()
            current_role = None
            content_lines = []
            continue

        if stripped.startswith("<|system|>:") or stripped.startswith("<|user|>:") or stripped.startswith("<|assistant|>:"):
            if not in_block:
                parse_errors.append("marker_outside_block")
                in_block = True
            _flush_turn()
            if stripped.startswith("<|system|>:"):
                current_role = "system"
                first_line = stripped[len("<|system|>:") :].strip()
            elif stripped.startswith("<|user|>:"):
                current_role = "user"
                first_line = stripped[len("<|user|>:") :].strip()
            else:
                current_role = "assistant"
                first_line = stripped[len("<|assistant|>:") :].strip()
            content_lines = [first_line] if first_line else []
            if first_line:
                in_code_fence = _update_fence_state(first_line, in_code_fence)
            continue

        if stripped == "<|end|>":
            if not in_block:
                parse_errors.append("unexpected_end_marker")
            else:
                _flush_turn()
                conversations.append(
                    ParsedConversation(
                        conv_title=current_title,
                        conversations=messages,
                    )
                )
                _reset_block()
            continue

        in_code_fence = _update_fence_state(line, in_code_fence)
        if in_block and current_role is not None:
            content_lines.append(line)

    if in_code_fence is not None:
        saw_unclosed_fence = True

    if in_block:
        parse_errors.append("missing_end_marker")

    return ParseResult(
        conversations=conversations,
        parse_errors=parse_errors,
        unclosed_fence=saw_unclosed_fence,
        stripped_think_block=stripped_think,
    )
