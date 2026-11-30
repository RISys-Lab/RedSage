# RedSage Data

This folder contains data-processing modules for RedSage. The root
[`README.md`](../README.md) summarizes the released datasets and links to the public dataset collection; module-specific READMEs provide setup and usage instructions.

## Modules

| Module | Status | Purpose |
| --- | --- | --- |
| [`FineWebSecurity`](FineWebSecurity/README.md) | Available | Filters FineWeb with the cybersecurity BERT/ModernBERT classifier to build CyberFineWeb-style cybersecurity web data. The released filtered corpus is available as [`RISys-Lab/RedSage-CFW`](https://huggingface.co/datasets/RISys-Lab/RedSage-CFW). |
| [`AgenticDataAugmentation`](AgenticDataAugmentation/README.md) | Available | Generates and validates multi-turn, role-grounded cybersecurity dialogues from seed data via the two-stage Planner → Augmenter pipeline. The released corpus is available as [`RISys-Lab/RedSage-Conv`](https://huggingface.co/datasets/RISys-Lab/RedSage-Conv). |

## Notes

- `FineWebSecurity` is self-contained and optional; its dependencies are not required for RedSage inference, training, or evaluation.
- Legacy API, vLLM, prompt-based, and embedding FineWeb filters were removed. The available FineWeb workflow is the BERT/ModernBERT filtering path.
- `AgenticDataAugmentation` is self-contained and optional; it implements the `RedSage-Conv` generation pipeline over `openai.AsyncOpenAI` and SQLite WAL state tracking (`RedSage-Bench` generation is deferred to a future release).

For module setup, commands, output layouts, resume behavior, and Hugging Face upload, see [`FineWebSecurity/README.md`](FineWebSecurity/README.md) and [`AgenticDataAugmentation/README.md`](AgenticDataAugmentation/README.md).
