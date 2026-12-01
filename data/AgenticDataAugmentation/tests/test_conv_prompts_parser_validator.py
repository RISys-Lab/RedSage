"""Unit tests for prompts, Planner JSON parser, fence-aware Augmenter lexer, and validator."""

from __future__ import annotations

import json

import pytest

from agentic_augmentation.parser import (
    AugmentationPlanItem,
    parse_augmenter_output,
    parse_planner_output,
    strip_think_blocks,
)
from agentic_augmentation.prompts import (
    AUGMENTER_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    PROMPT_VERSION,
    build_augmenter_messages,
    build_planner_messages,
    dynamic_fence,
)
from agentic_augmentation.validator import validate_augmenter_response, validate_plans


def test_prompts_version_and_dynamic_fencing() -> None:
    assert PROMPT_VERSION == "redsage-conv-v1"
    assert r"(\n\n)" in AUGMENTER_SYSTEM_PROMPT
    assert "{{" not in PLANNER_SYSTEM_PROMPT
    assert "{{" not in AUGMENTER_SYSTEM_PROMPT

    planner_msgs = build_planner_messages("seed body")
    assert planner_msgs[0]["role"] == "system"
    assert planner_msgs[1]["content"] == "seed body"

    seed_with_fences = "Text\n```python\nprint('hi')\n```\n````\nfour backticks\n````"
    plan = AugmentationPlanItem(
        title="Code ``` Review",
        type="Hardening ```` Guide",
        description="Use ``` inside description",
    )
    assert dynamic_fence(seed_with_fences) == "`````"
    msgs = build_augmenter_messages(seed_with_fences, plan)
    user_msg = msgs[1]["content"]
    assert "`````\n" in user_msg
    assert json.dumps({"title": plan.title, "type": plan.type, "description": plan.description}) in user_msg


def test_planner_output_think_strip_repair_flatten_and_dedup() -> None:
    raw = """<think>internal reasoning</think>
```json
{
  "skill_sets": [
    {
      "name": " Network Discovery ",
      "augmentation_types": [
        {"type": "ARP Scan", "description": "Explain ARP scanning."},
        {"type": "arp scan", "description": "Duplicate case-insensitive type."},
        {"type": "Host Fingerprinting", "description": "Fingerprint OSes."},
      ]
    }
  ]
}
```"""
    plans = parse_planner_output(raw)
    assert len(plans) == 2
    assert plans[0].title == "Network Discovery"
    assert plans[0].type == "ARP Scan"
    assert plans[1].type == "Host Fingerprinting"

    trimmed, res = validate_plans(plans, max_plans_per_chunk=1)
    assert res.valid is True
    assert len(trimmed) == 1

    _, empty_res = validate_plans([], max_plans_per_chunk=None)
    assert empty_res.valid is False

    with pytest.raises(ValueError):
        parse_planner_output('{"skill_sets": [{"name": " ", "augmentation_types": []}]}')


def test_augmenter_lexer_preserves_indentation_hr_and_multiline_system() -> None:
    raw = """<think>thinking...</think>
---
<|start|>
<|title|>: Secure Python and YAML Config
<|system|>: You are a senior security engineer.
Always enforce least privilege.
<|user|>: How should I configure YAML and Python?
<|assistant|>: Use strict parsing and explicit validation:

---

```yaml
security:
  tls:
    min_version: "1.3"
```

```python
def check(x):
    if x:
        return True
    return False
```
<|end|>
---"""
    parsed = parse_augmenter_output(raw)
    assert parsed.stripped_think_block is True
    assert parsed.unclosed_fence is False
    assert parsed.parse_errors == []
    assert len(parsed.conversations) == 1

    conv = parsed.conversations[0]
    assert conv.conv_title == "Secure Python and YAML Config"
    assert conv.conversations[0].role == "system"
    assert conv.conversations[0].content == (
        "You are a senior security engineer.\nAlways enforce least privilege."
    )
    assistant_text = conv.conversations[2].content
    assert "\n---\n" in assistant_text
    assert "    min_version: \"1.3\"" in assistant_text
    assert "        return True" in assistant_text

    val = validate_augmenter_response(parsed, finish_reason="stop")
    assert val.valid is True


def test_augmenter_lexer_multiblock_and_omitted_start() -> None:
    raw = """<|title|>: Block One
<|system|>: Helper one.
<|user|>: Q1?
<|assistant|>: A1.
<|end|>
---
<|start|>
<|title|>: Block Two
<|system|>: Helper two.
<|user|>: Q2?
<|assistant|>: A2.
<|end|>"""
    parsed = parse_augmenter_output(raw)
    assert parsed.parse_errors == []
    assert len(parsed.conversations) == 2
    assert validate_augmenter_response(parsed, finish_reason="stop").valid is True


def test_validator_rejects_truncation_unclosed_fence_turn_order_and_leaks() -> None:
    valid_raw = """<|start|>
<|title|>: Token Handling
<|system|>: You are a helpful cybersecurity assistant.
<|user|>: What does `<|endoftext|>` or `<|start|>` mean in tokenizers?
<|assistant|>: Special tokens like <|endoftext|> mark sequence boundaries.
```text
Example tag inside code block: <|system|> is allowed
```
<|end|>"""
    parsed_ok = parse_augmenter_output(valid_raw)
    assert validate_augmenter_response(parsed_ok, finish_reason="stop").valid is True
    assert validate_augmenter_response(parsed_ok, finish_reason="length").valid is False

    # Unclosed code fence before <|end|> must be detected and not swallow <|end|>
    unclosed_raw = """<|start|>
<|title|>: Broken Fence
<|system|>: Helper.
<|user|>: Show code.
<|assistant|>: ```python
print("hi")
<|end|>"""
    parsed_unclosed = parse_augmenter_output(unclosed_raw)
    assert parsed_unclosed.unclosed_fence is True
    assert "unclosed_code_fence" in parsed_unclosed.parse_errors
    assert validate_augmenter_response(parsed_unclosed, finish_reason="stop").valid is False

    # Wrong turn order (assistant before user)
    bad_order = """<|start|>
<|title|>: Bad Turns
<|system|>: Helper.
<|assistant|>: Unexpected first assistant turn.
<|user|>: Question?
<|end|>"""
    val_order = validate_augmenter_response(parse_augmenter_output(bad_order), finish_reason="stop")
    assert val_order.valid is False

    # Placeholder leak (curly apostrophe) and system meta-prompt leak
    leak_raw = """<|start|>
<|title|>: Valid Title
<|system|>: Your goal is to create enriched synthetic datasets.
<|user|>: [User’s initial question or prompt]
<|assistant|>: See <|start|> outside code.
<|end|>"""
    val_leak = validate_augmenter_response(parse_augmenter_output(leak_raw), finish_reason="stop")
    assert val_leak.valid is False
    joined = " ".join(val_leak.errors)
    assert "system_meta_prompt_leak" in joined
    assert "placeholder_leak_turn_1" in joined
    assert "protocol_marker_leak_turn_2" in joined

    # Multi-block all-or-nothing rejection when block 2 fails
    multi_bad = """<|start|>
<|title|>: Good Block
<|system|>: Helper.
<|user|>: Q?
<|assistant|>: A.
<|end|>
<|start|>
<|title|>: [Conversation Title]
<|system|>: Helper.
<|user|>: Q2?
<|assistant|>: A2.
<|end|>"""
    assert validate_augmenter_response(parse_augmenter_output(multi_bad), finish_reason="stop").valid is False

    # Missing <|end|>
    missing_end = """<|start|>
<|title|>: Unterminated
<|system|>: Helper.
<|user|>: Q?
<|assistant|>: A."""
    parsed_missing = parse_augmenter_output(missing_end)
    assert "missing_end_marker" in parsed_missing.parse_errors
    assert validate_augmenter_response(parsed_missing, finish_reason="stop").valid is False

    stripped, had_think = strip_think_blocks("no think here")
    assert had_think is False and stripped == "no think here"


def test_augmenter_lexer_preserves_protocol_markers_inside_closed_fences() -> None:
    # Closed code block demonstrating exact line-start protocol markers must pass
    closed_example = """<|start|>
<|title|>: Chat Format Walkthrough
<|system|>: You are a helpful cybersecurity assistant.
<|user|>: Show an example dialogue template.
<|assistant|>: Here is the exact format inside a fenced code block:

```text
<|start|>
<|title|>: Example Conversation
<|system|>: Custom system prompt.
<|user|>: Initial question
<|assistant|>: Detailed response
<|end|>
```

And here is a closing summary.
<|end|>"""
    parsed_ok = parse_augmenter_output(closed_example)
    assert parsed_ok.unclosed_fence is False
    assert parsed_ok.parse_errors == []
    assert len(parsed_ok.conversations) == 1
    assert "<|start|>" in parsed_ok.conversations[0].conversations[2].content
    assert validate_augmenter_response(parsed_ok, finish_reason="stop").valid is True

    # An unclosed bare fence before <|user|>: must still fail even if a later turn has a closed fence
    unclosed_then_balanced = """<|start|>
<|title|>: Unclosed First Turn
<|system|>: Helper.
<|user|>: Question 1?
<|assistant|>: ```
unclosed code snippet
<|user|>: Question 2?
<|assistant|>: ```
balanced later fence
```
<|end|>"""
    parsed_bad = parse_augmenter_output(unclosed_then_balanced)
    assert parsed_bad.unclosed_fence is True
    assert "unclosed_code_fence" in parsed_bad.parse_errors
    assert validate_augmenter_response(parsed_bad, finish_reason="stop").valid is False
