<div align="center">

<img src="pages/redsage.svg" alt="RedSage" width="120">

<h1>RedSage</h1>

<h3>A Cybersecurity Generalist LLM</h3>

<p>
  <a href="https://openreview.net/forum?id=W4FAenIrQ2"><img src="https://img.shields.io/badge/Venue-ICLR%202026-4B5FC1?style=flat-square" alt="Venue: ICLR 2026"></a>
  <a href="https://arxiv.org/abs/2601.22159"><img src="https://img.shields.io/badge/Paper-arXiv-B31B1B?style=flat-square&logo=arxiv&logoColor=white" alt="Paper: arXiv"></a>
  <a href="https://risys-lab.github.io/RedSage/"><img src="https://img.shields.io/badge/Project-Page-2E8B57?style=flat-square&logo=googlechrome&logoColor=white" alt="Project: Page"></a>
  <a href="https://huggingface.co/collections/RISys-Lab/redsage-models"><img src="https://img.shields.io/badge/Models-Hugging%20Face-E08A00?style=flat-square&logo=huggingface&logoColor=white" alt="Models: Hugging Face"></a>
  <a href="https://huggingface.co/collections/RISys-Lab/redsage-datasets"><img src="https://img.shields.io/badge/Datasets-Hugging%20Face-E08A00?style=flat-square&logo=huggingface&logoColor=white" alt="Datasets: Hugging Face"></a>
  <a href="https://huggingface.co/collections/RISys-Lab/redsage-benchmarks"><img src="https://img.shields.io/badge/Benchmark-Hugging%20Face-E08A00?style=flat-square&logo=huggingface&logoColor=white" alt="Benchmark: Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-6E7781?style=flat-square" alt="License: Apache 2.0"></a>
</p>

<p><img src="pages/divider.svg" alt="" width="100%" height="3"></p>

<p>Naufal Suryanto<sup>1</sup>, Muzammal Naseer<sup>1,†</sup>, Pengfei Li<sup>1</sup>, Syed Talal Wasim<sup>2</sup>, Jinhui Yi<sup>2</sup>, Juergen Gall<sup>2</sup>, Paolo Ceravolo<sup>3</sup>, Ernesto Damiani<sup>3</sup></p>

<p><sub><sup>1</sup> Khalifa University &nbsp; <sup>2</sup> Universität Bonn &nbsp; <sup>3</sup> University of Milan &nbsp; <sup>†</sup> Project lead</sub></p>

<p>
  <a href="#-news">News</a> &nbsp;•&nbsp;
  <a href="#-overview">Overview</a> &nbsp;•&nbsp;
  <a href="#-models">Models</a> &nbsp;•&nbsp;
  <a href="#-data">Data</a> &nbsp;•&nbsp;
  <a href="#-getting-started">Getting&nbsp;Started</a> &nbsp;•&nbsp;
  <a href="#-training">Training</a> &nbsp;•&nbsp;
  <a href="#-evaluation">Evaluation</a> &nbsp;•&nbsp;
  <a href="#-responsible-use">Responsible&nbsp;Use</a> &nbsp;•&nbsp;
  <a href="#-citation">Citation</a> &nbsp;•&nbsp;
  <a href="#-license">License</a>
</p>

<p><img src="pages/divider.svg" alt="" width="100%" height="3"></p>

</div>

## 📰 News

- **2026-01-26:** Our paper has been accepted to ICLR 2026! We will release all the code, models, and datasets gradually. Please stay tuned!
- **2026-01-14:** Added inference, deployment, and evaluation code (except OpenQA).
- **2025-10-14:** Update the README.md
<!-- - 2025-08-12: Public release of **RedSage-Qwen3-8B-Base**, **-Ins**, **-DPO**.  
- **2025-08-05:** RedSage-Bench task definitions added to `eval/lighteval_tasks/`.  
- **2025-07-28:** Agentic augmentation pipeline open-sourced in `data/augment/`. -->

### Release Plan & Checklist

We are releasing RedSage sequentially in four phases. Track progress here (we’ll keep this list updated).

<details>
  <summary><b>View checklist</b></summary>

#### 1) Model & Inference
- [x] Publish `RedSage-Qwen3-8B-DPO` on Hugging Face (weights + model card)
- [x] Publish `RedSage-Qwen3-8B-Ins` on Hugging Face (weights + model card)
- [x] Publish `RedSage-Qwen3-8B-Base` on Hugging Face (weights + model card)
- [x] Publish `RedSage-Qwen3-8B-CFW` on Hugging Face (weights + model card)
- [ ] Publish `RedSage-Qwen3-8B-Seed` on Hugging Face (weights + model card)
- [x] Provide `inference/hf_chat.py` (Transformers chat example)
- [x] Provide `inference/vllm_demo.py` (simple client)
- [x] Add **vLLM** serving guide in `docs/deploy/vllm.md`

#### 2) Data
- [x] Release **RedSage-CFW** on Hugging Face (datasets + card)
- [x] Release **RedSage-Seed** on Hugging Face (datasets + card)
- [x] Release **RedSage-Conv** on Hugging Face (datasets + card)
- [x] Release cybersecurity-filtering code.
- [x] Release agentic data augmentation code for generating multi-turn conversation from seed.
- [ ] Add `data/README.md` (provenance, dedup, cleaning, TOS/licensing)

#### 3) Evaluation
- [x] Release **RedSage-MCQ** data and lighteval implementation
- [x] Release lighteval task implementations for related **Cybersecurity Benchmarks**
- [x] Provide `eval/run_lighteval.py` and example command lines
- [ ] Release **RedSage-OpenQA** data and lighteval implementation
- [ ] Publish baseline results (RedSage variants + common 8B baselines)
- [ ] Add results table/plots to **Docs**

#### 4) Training
- [ ] Add Axolotl **CPT** (continual pretraining) notes/configs in `training/configs/cpt/`
- [ ] Add Axolotl **SFT** config(s) in `training/configs/sft/`
- [ ] Add Axolotl **DPO** config(s) in `training/configs/dpo/`
- [ ] Provide `scripts/train_*.sh` runners + `accelerate` tips
- [ ] Document hardware requirements & expected throughput

</details>

## 🔍 Overview

**RedSage** is an open-source, 8B-scale cybersecurity assistant engineered to tackle complex security workflows without the privacy risks of proprietary APIs. By combining massive domain-specific pretraining with a novel agentic dialogue pipeline, RedSage provides a locally deployable expert for everything from threat analysis to vulnerability management.

### Key Highlights

* **Cyber-Domain Intelligence:** Built on **CyberFineWeb**, a curated **11.8B-token** corpus of high-quality cybersecurity resources spanning frameworks, offensive techniques, and security tool documentation.
* **Agentic Augmentation:** Trained on **266,000 multi-turn dialogues** generated by a specialized agentic pipeline that simulates "User-Expert" workflows to solve multi-step security challenges.
* **SOTA Performance:** Outperforms Llama-3.1-8B and Qwen3-8B by **+5.59 points** on cyber-benchmarks and **+5.05 points** on the Open LLM Leaderboard.
* **Comprehensive Benchmarking:** Introduced **RedSage-Bench**, a new evaluation suite with 30,000+ MCQs and 240 open-ended tasks to measure cybersecurity knowledge, skill, and tools.
* **Privacy-First Deployment:** Optimized for the 8B scale, RedSage supports **private, on-premise deployment** on consumer-grade GPUs—ensuring your sensitive security data never leaves your environment.

## 🧠 Models

| Model | Type | Best For | Link |
| :--- | :--- | :--- | :--- |
| **RedSage-8B-Base** | Base | Domain adaptation, further fine-tuning. | [🤗 Link](https://huggingface.co/RISys-Lab/RedSage-Qwen3-8B-Base) |
| **RedSage-8B-Ins** | Instruct | Multi-turn chat, step-by-step security explanations. | [🤗 Link](https://huggingface.co/RISys-Lab/RedSage-Qwen3-8B-Ins) |
| **RedSage-8B-DPO** | Chat | Production-ready assistants with aligned behavior. | [🤗 Link](https://huggingface.co/RISys-Lab/RedSage-Qwen3-8B-DPO) |

<!-- [🤗 Link](https://huggingface.co/RISys-Lab/RedSage-Qwen3-8B-Base) -->

<details>
  <summary><b>Previous / Experimental Variants</b></summary>

- **RedSage-Qwen3-8B-CFW** ([🤗 Model Card](https://huggingface.co/RISys-Lab/RedSage-Qwen3-8B-CFW)) — CPT on cybersecurity-filtered web only (ablation).  
- **RedSage-Qwen3-8B-Seed** (release pending) — CPT on curated seed sources only (ablation).
</details>

## 📂 Data

The released datasets are available in the [RedSage Datasets collection](https://huggingface.co/collections/RISys-Lab/redsage-datasets).

| Dataset | Training Stage | Scale | Description | Link |
| :--- | :--- | :--- | :--- | :--- |
| **RedSage-CFW** | Continual pretraining | ~13M documents / ~11.7B tokens | Cybersecurity-filtered FineWeb corpus with general-domain replay and global deduplication. | [🤗 Dataset](https://huggingface.co/datasets/RISys-Lab/RedSage-CFW) |
| **RedSage-Seed** | Continual pretraining and data augmentation | 28,637 samples / ~150M tokens | Curated, authoritative cybersecurity resources spanning knowledge, skills, and tools. | [🤗 Dataset](https://huggingface.co/datasets/RISys-Lab/RedSage-Seed) |
| **RedSage-Conv** | Supervised fine-tuning | 265,388 multi-turn conversations | Agentically generated, role-grounded cybersecurity dialogues with automatic validation. | [🤗 Dataset](https://huggingface.co/datasets/RISys-Lab/RedSage-Conv) |

The source code for generating the released data is documented in [`data/README.md`](data/README.md).

## 🚀 Getting Started

### Installation (uv)

Install uv first if you don't have it yet (see https://docs.astral.sh/uv/getting-started/installation/), then create an environment:

```bash
uv venv --python 3.12 --seed
source .venv/bin/activate
```

Install the tools you need with uv inside the env, for example:

```bash
uv pip install transformers torch accelerate
```

### Local Inference (Transformers)
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_name = "RISys-Lab/RedSage-Qwen3-8B-Ins"

tok = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name, torch_dtype=torch.bfloat16, device_map="auto"
)

messages = [
  {"role": "system", "content": "You are RedSage, a helpful cybersecurity assistant."},
  {"role": "user", "content": "List three SSRF mitigations."}
]

text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tok(text, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=300, temperature=0.2)
print(tok.decode(out[0], skip_special_tokens=True))
```

> **Note:** `-Ins` / `-DPO` are non-thinking chat models; no `<think>` blocks.

For more examples, see [inference/README.md](inference/README.md) which includes the full chat inference demo code.

### Serve with vLLM

RedSage is production-ready with **vLLM** for high-throughput, OpenAI-compatible serving.

Start a server:

```bash
uv pip install vllm --torch-backend=auto
vllm serve RISys-Lab/RedSage-Qwen3-8B-DPO --port 8000 --max-model-len 32768
# OpenAI-compatible API at http://localhost:8000/v1
```

Call the API:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "RISys-Lab/RedSage-Qwen3-8B-DPO",
    "messages": [
      {"role": "system", "content": "You are RedSage, a helpful cybersecurity assistant."},
      {"role": "user",   "content": "Explain AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H."}
    ],
    "temperature": 0.2,
    "max_tokens": 512
  }'
```

### Tips

* Use `--tensor-parallel-size` for multi-GPU, `--max-model-len` for long contexts.
* Prefer BF16/FP16 on recent GPUs; quantized weights will be linked in the collection if provided.
* Enable request batching in your gateway (nginx/Envoy) for best throughput.

For a comprehensive deployment guide, refer to [docs/deploy/vllm.md](docs/deploy/vllm.md).

## 🔧 Training

### Continued Pre-training, Fine-tuning, and Preference Optimization (Axolotl)

See **[`training/README.md`](training/README.md)** for:

* CPT, SFT, & DPO workflows (Axolotl)
* Config references under `training/configs/`
* Hardware/memory notes and troubleshooting
* Example run scripts in `scripts/`

## 🧪 Evaluation

See **[`eval/README.md`](eval/README.md)** for detailed instructions on:

* **RedSage-Bench:** 30K MCQs + 240 open-ended items with an LLM-as-judge rubric.
* **Cybersecurity Benchmarks:** **CTI-Bench**, **CyberMetric**, **SecBench**, **SecEval**, **SECURE**, **MMLU-CSec**.

### Quick Start

```bash
# List all available tasks
python eval/run_lighteval.py --list-tasks

# Run a single benchmark
python eval/run_lighteval.py vllm \
  --model RISys-Lab/RedSage-Qwen3-8B-DPO \
  --tasks cybermetrics:500

# Run multiple benchmarks
python eval/run_lighteval.py vllm \
  --model RISys-Lab/RedSage-Qwen3-8B-DPO \
  --tasks cybermetrics:500,mmlu:cs_security,secbench:mcq-en \
  --output-dir results/my_eval

# Run curated benchmarks (e.g, All RedSage-MCQs)
python eval/run_lighteval.py vllm \
  --model RISys-Lab/RedSage-Qwen3-8B-DPO \
  --tasks tasks/redsage_mcqs.txt \
  --output-dir results/redsage_mcq
```

## 🔐 Responsible Use

RedSage is released for **research and educational purposes only**. It contains offensive security knowledge that must be used ethically. Users are responsible for ensuring compliance with local laws.

## 📝 Citation

```bibtex
@inproceedings{suryanto2026redsage,
  title={RedSage: A Cybersecurity Generalist {LLM}},
  author={Suryanto, Naufal and Naseer, Muzammal and Li, Pengfei and Wasim, Syed Talal and Yi, Jinhui and Gall, Juergen and Ceravolo, Paolo and Damiani, Ernesto},
  booktitle={The Fourteenth International Conference on Learning Representations},
  year={2026},
  url={https://openreview.net/forum?id=W4FAenIrQ2},
}
```

## 📜 License

The code in this repository is licensed under the [Apache License 2.0](LICENSE). Datasets and model weights hosted on Hugging Face are covered by the terms on their own pages. The `eval/lighteval` submodule keeps its own license.

---

<p align="center">
  <a href="https://github.com/RISys-Lab"><img src="https://github.com/RISys-Lab.png?size=200" alt="RISys-Lab" width="40"></a><br>
  <sub>Developed at <a href="https://github.com/RISys-Lab"><b>Robust Intelligent Systems Lab (RISys-Lab)</b></a>, Khalifa University</sub>
</p>
