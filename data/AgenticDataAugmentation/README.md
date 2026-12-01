# AgenticDataAugmentation

AgenticDataAugmentation reproduces the two-stage **Planner → Augmenter** data-generation pipeline from the RedSage ICLR 2026 paper (Section 3.2 and Appendix A.3). Given cybersecurity seed documents from [`RISys-Lab/RedSage-Seed`](https://huggingface.co/datasets/RISys-Lab/RedSage-Seed) or local JSONL/Parquet corpora, it generates and deterministically validates multi-turn, role-grounded cybersecurity dialogues matching the `RISys-Lab/RedSage-Conv` schema.

> **Scope:** This module releases the **`RedSage-Conv`** conversation generation pipeline. Benchmark generation (`RedSage-Bench` MCQA/OpenQA) is excluded and will be released separately.

This folder is a self-contained data-processing package; its dependencies are optional and are not required for RedSage inference, training, or evaluation.

## Released Dataset

If you only need the generated SFT corpus, download [`RISys-Lab/RedSage-Conv`](https://huggingface.co/datasets/RISys-Lab/RedSage-Conv) from Hugging Face instead of running this pipeline locally.

## What This Contains

- `src/agentic_augmentation/`: modular async `openai.AsyncOpenAI` pipeline (`config`, `ingestion`, `chunking`, `prompts`, `parser`, `validator`, `llm`, `storage`, `pipeline`, `cli`).
- `configs/redsage_conv.yaml`: commented YAML configuration template with paper defaults (no credentials or private URLs).
- `examples/sample_seed.jsonl`: ungated 2-row Markdown cybersecurity seed fixture for quickstart dry runs and smoke tests.
- `tests/`: offline unit and mocked end-to-end test suite.

## Install

From `data/AgenticDataAugmentation/`:

```bash
uv venv --python 3.12 --seed
source .venv/bin/activate
uv pip install -e .
```

Optional extras:

- `uv pip install -e ".[hf-tokenizer]"` to compute chunk budgets with a Hugging Face `AutoTokenizer` (`--tokenizer <hf-model-id>`).
- `uv pip install -e ".[dev]"` to install `pytest`, `pytest-asyncio`, `pytest-cov`, and `ruff`.

Verify installation:

```bash
redsage-augment --help
```

## Ungated Quickstart

Preview chunk counts, token budgets, and rendered prompts without making LLM calls or writing to disk:

```bash
redsage-augment \
  --dataset examples/sample_seed.jsonl \
  --output-dir outputs/smoke \
  --dry-run
```

Run a 2-row smoke test against a running OpenAI-compatible teacher endpoint:

```bash
redsage-augment \
  --dataset examples/sample_seed.jsonl \
  --base-url http://localhost:8000/v1 \
  --model meta-llama/Llama-3.3-70B-Instruct \
  --output-dir outputs/smoke \
  --limit 2
```

## Teacher LLM Serving

> **Note:** Data generation uses a strong **teacher model** (the paper uses `meta-llama/Llama-3.3-70B-Instruct`), not the 8B RedSage student models. For general vLLM setup details, see [`docs/deploy/vllm.md`](../../docs/deploy/vllm.md).

### Local vLLM (Recommended for Full Reproduction)

Open-weight teacher models avoid hosted safety-policy HTTP 400 refusals on offensive-security seeds (roughly 19% of `RISys-Lab/RedSage-Seed`):

```bash
vllm serve meta-llama/Llama-3.3-70B-Instruct \
  --port 8000 \
  --max-model-len 65536 \
  --tensor-parallel-size 4 \
  --enable-prefix-caching
```

`redsage-augment` dispatches Stage 2 Augmenter plans in chunk order so sibling plans from the same chunk benefit from vLLM `--enable-prefix-caching`. Defaults reserve generous completion budgets (`--planner-max-tokens 8192`, `--augmenter-max-tokens 16384`) to accommodate reasoning models; if you prefer non-thinking mode for faster throughput, disable thinking tokens via `--extra-body '{"chat_template_kwargs": {"enable_thinking": false}}'` on vLLM or `--extra-body '{"reasoning": {"enabled": false}}'` on OpenRouter.

### Hosted OpenAI-Compatible APIs

```bash
export OPENAI_API_KEY="your_api_key"
redsage-augment \
  --dataset examples/sample_seed.jsonl \
  --base-url https://api.openai.com/v1 \
  --model gpt-4o \
  --output-dir outputs/smoke
```

Localhost URLs (`localhost`, `127.0.0.1`, `::1`) default `api_key` to `"EMPTY"`. Remote endpoints require `--api-key` or `OPENAI_API_KEY`.

## Reproducing `RedSage-Conv` from `RISys-Lab/RedSage-Seed`

[`RISys-Lab/RedSage-Seed`](https://huggingface.co/datasets/RISys-Lab/RedSage-Seed) is gated; accept access terms on Hugging Face and authenticate first:

```bash
export HF_TOKEN="your_huggingface_token"
```

Available `RISys-Lab/RedSage-Seed` configurations mapped to Paper Table 3 and Table 8:

| `--dataset-config` | Paper Category | Seed Samples | Sources |
| --- | --- | ---: | --- |
| `default` | All 5 categories combined | 28,637 | Full curated seed corpus |
| `cybersecurity_knowledge_generals` | Knowledge – General | 6,924 | Cybersecurity Wikis, Cybersecurity Roadmaps |
| `cybersecurity_knowledge_frameworks` | Knowledge – Frameworks | 3,715 | MITRE ATT&CK, CAPEC, CWE, OWASP |
| `cybersecurity_skills` | Skill – Offensive | 4,032 | Offensive Tricks, Hacking Articles, Null Byte Tutorials, CTF Write-ups |
| `cybersecurity_tools_cli` | Tools – CLI | 12,943 | TLDR Pages (English), Unix Man Pages |
| `cybersecurity_tools_kali` | Tools – Kali | 1,023 | Kali Documentation, Kali Tools |

Run with the provided YAML template (overridable by env vars and CLI flags):

```bash
redsage-augment \
  --config configs/redsage_conv.yaml \
  --dataset-config cybersecurity_knowledge_frameworks \
  --output-dir outputs/frameworks
```

### Column Resolution (`refined_content` vs. `content`)

When `--text-column` is omitted, each row prefers non-empty `refined_content` and falls back to `content` (rows where both are empty/whitespace are skipped and counted in `run_summary.json`). Pass `--text-column`, `--id-column`, `--title-column`, `--type-column`, or `--source-column` for custom local JSONL/Parquet schemas.

### Context-Window Budget Formula

At startup, Stage 0 computes `effective_chunk_budget` before chunking:

```text
prompt_overhead        = max(tokens(PLANNER_SYSTEM_PROMPT), tokens(AUGMENTER_SYSTEM_PROMPT) + 256)
available_ctx          = max_model_len - prompt_overhead - max(planner_max_tokens, augmenter_max_tokens)
safety_factor          = 0.75 (default tiktoken gpt2) | 0.95 (explicit --tokenizer)
effective_chunk_budget = min(max_chunk_tokens, int(available_ctx * safety_factor))
```

Runs fail fast if `effective_chunk_budget < 1024` so oversized chunks do not trigger runtime HTTP 400 context errors.

## Output Directory & `RedSage-Conv` Schema

```text
<output-dir>/
├── run_manifest.json               # Redacted config, tokenizer, prompt_version, config_fingerprint
├── run_summary.json                # Stage counts, cumulative tokens, failure breakdown
├── state.db                        # SQLite WAL database (chunks, plans, conversations, failures)
└── export/
    ├── redsage_conv-00000.parquet  # Zstd Parquet matching RISys-Lab/RedSage-Conv
    └── redsage_conv.jsonl          # Optional JSONL (--export-format jsonl|both)
```

Exported Parquet schema:

| Column | Arrow Type | Description |
| --- | --- | --- |
| `id` | `string` | Deterministic 1-based `<seed_id>--<n>` per seed |
| `type` | `string` | Carried from seed metadata (`""` if absent) |
| `title` | `string` | Carried from seed metadata (`seed_id` if absent) |
| `conv_title` | `string` | Extracted from `<|title|>:` |
| `conversations` | `list<struct<role: string, content: string>>` | Role-grounded `system`/`user`/`assistant` turns |
| `conv_turns` | `int64` | `len(conversations)` including system turn |
| `conv_tokens` | `int64` | Total tokens across turn contents |
| `augmentation_plan` | `struct<title: string, type: string, description: string>` | Stage 1 plan metadata |
| `seed_data` | `string` | Markdown chunk passed to Planner and Augmenter |

> **Notes:**
> - For SFT training (Paper Appendix B.2 / Axolotl `chat_template`), map `conversations` directly as the ShareGPT/OpenAI message list (`role` + `content`).
> - Code prompts reproduce legacy `AgenticDataAugmentation` verbatim while fixing the `(\n\n)` literal newline escape and normalizing Paper PDF typesetting typos (`"System System Prompt"` on p. 24 and `"--"` on p. 25).

## Resume, Retry & Inspection

- **Resume incomplete work:** `redsage-augment --config ... --output-dir outputs/run --resume` (verifies `config_fingerprint`; pass `--force-resume` only if intentionally changing parameters).
- **Retry failed chunks/plans:** Add `--retry-failed` (implies `--resume`) to re-attempt retryable failures (`transport_error`, `truncation`, `validation_error`) without re-running completed units.
- **Re-export without LLM calls:** `redsage-augment --output-dir outputs/run --export-only --export-format both`.
- **Inspect run status:** Check `outputs/run/run_summary.json` or query `failures` in `outputs/run/state.db`.

## Optional Hugging Face Hub Push

Upload exported Parquet shards to a separate output dataset repository (never the input `--dataset`):

```bash
redsage-augment \
  --output-dir outputs/frameworks \
  --export-only \
  --push-to-hub \
  --hub-repo your-org/redsage-conv-repro \
  --hub-config-name cybersecurity_knowledge_frameworks \
  --hub-private
```

## Running Tests

With dev extras installed (`uv pip install -e ".[dev]"`):

```bash
pytest -v --cov=agentic_augmentation --cov-branch --cov-report=term-missing
ruff check src tests
```
