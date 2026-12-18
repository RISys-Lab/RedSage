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

- **2026-12-01:** Released the [RedSage-Dump](https://huggingface.co/datasets/RISys-Lab/RedSage-Dump) dataset and the [dialogue generation code](data/AgenticDataAugmentation/README.md) behind RedSage-Conv.
- **2026-08-24:** Released the [cybersecurity filtering code](data/FineWebSecurity/README.md) behind RedSage-CFW.
- **2026-04-24:** The RedSage-CFW, RedSage-Seed and RedSage-Conv [datasets](#-data) are on Hugging Face.
- **2026-01-30:** The RedSage [models](#-models) are on Hugging Face, and the paper is on [arXiv](https://arxiv.org/abs/2601.22159).
- **2026-01-26:** RedSage is accepted to ICLR 2026.
- **2026-01-14:** Released the inference, deployment and evaluation code.

**Coming next:** training configs, the RedSage-OpenQA benchmark and the RedSage-Qwen3-8B-Seed model.

## 🔍 Overview

RedSage is an open-source, 8B cybersecurity assistant that you can run on your own hardware, so sensitive security data never leaves your environment.

It is pretrained on **11.8B tokens** of cybersecurity text and fine-tuned on **266K multi-turn dialogues**. It outperforms baseline 8B models by up to **5.59 points** on cybersecurity benchmarks and **5.05 points** on the Open LLM Leaderboard.

### Start Here

| I want to… | Go to |
| --- | --- |
| Chat with RedSage | [Quick inference](#quick-inference) |
| Serve RedSage as an API | [vLLM guide](docs/deploy/vllm.md) |
| Download the models or data | [Models](#-models) · [Data](#-data) |
| Evaluate a model on cybersecurity tasks | [Evaluation guide](eval/README.md) |
| Build the training data | [Data guide](data/README.md) |

## 🧠 Models

| Model | Best for |
| --- | --- |
| [RedSage-Qwen3-8B-Ins](https://huggingface.co/RISys-Lab/RedSage-Qwen3-8B-Ins) | Multi-turn chat and step-by-step security explanations |
| [RedSage-Qwen3-8B-DPO](https://huggingface.co/RISys-Lab/RedSage-Qwen3-8B-DPO) | Production-ready assistants with aligned behavior |
| [RedSage-Qwen3-8B-Base](https://huggingface.co/RISys-Lab/RedSage-Qwen3-8B-Base) | Domain adaptation and further fine-tuning |
| [RedSage-Qwen3-8B-CFW](https://huggingface.co/RISys-Lab/RedSage-Qwen3-8B-CFW) | Ablation: pretrained on filtered web data only |

## 📂 Data

| Dataset | Size | Used for |
| --- | --- | --- |
| [RedSage-CFW](https://huggingface.co/datasets/RISys-Lab/RedSage-CFW) | ~13M documents, ~11.7B tokens | Continual pretraining on filtered web data |
| [RedSage-Seed](https://huggingface.co/datasets/RISys-Lab/RedSage-Seed) | 28,637 samples, ~150M tokens | Pretraining on curated resources, and seeding the dialogues |
| [RedSage-Dump](https://huggingface.co/datasets/RISys-Lab/RedSage-Dump) | 459,473 documents, ~700M tokens | Pretraining on technical standards, vulnerabilities and news |
| [RedSage-Conv](https://huggingface.co/datasets/RISys-Lab/RedSage-Conv) | 265,388 conversations | Supervised fine-tuning |

Our benchmarks are in the [RedSage benchmark collection](https://huggingface.co/collections/RISys-Lab/redsage-benchmarks). See the [data guide](data/README.md) for the code that builds the datasets.

## 🚀 Getting Started

### Quick Inference

Chat with **RedSage-Qwen3-8B-Ins** from the repository root:

```bash
pip install transformers torch accelerate
python inference/hf_chat.py
```

To serve an OpenAI-compatible API instead, use vLLM:

```bash
pip install vllm
vllm serve RISys-Lab/RedSage-Qwen3-8B-DPO --port 8000 --max-model-len 32768
```

See the [inference guide](inference/README.md) for more options and the [vLLM guide](docs/deploy/vllm.md) for multi-GPU serving and client examples.

## 🔧 Training

The models are trained in three steps with Axolotl: continual pretraining, supervised fine-tuning and preference optimization. The training configs are not released yet.

## 🧪 Evaluation

After the setup in the [evaluation guide](eval/README.md), run one benchmark with:

```bash
python eval/run_lighteval.py vllm \
  --model RISys-Lab/RedSage-Qwen3-8B-DPO \
  --tasks cybermetrics:500
```

The guide also covers RedSage-MCQ (30K questions), CTI-Bench, CyberMetric, SecBench, SecEval, SECURE and MMLU-CSec.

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
