<div align="center">

# CircuitFormer

### A Circuit Language Model for Analog Topology Design from Natural Language Prompt

*The 41st AAAI Conference on Artificial Intelligence (AAAI-27)*

[![arXiv](https://img.shields.io/badge/arXiv-2605.05773-b31b1b.svg?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2605.05773)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-CircuitFormer--0.5B-ffcc4d.svg)](https://huggingface.co/touhid314/circuitformer)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-CircuitFormer%20Dataset-ff9d00.svg)](https://huggingface.co/datasets/touhid314/cktformer-dataset)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

**Md Touhidul Islam, Sujan Kumar Saha, Farimah Farahmandi**

[📄 PDF](https://arxiv.org/pdf/2605.05773) | [📖 Citation](#-citation)

</div>

---

## 📰 News

- **[Dec 03, 2026]** 🤗 The **CircuitFormer 0.5B** model is now public on [Hugging Face](https://huggingface.co/touhid314/circuitformer).
- **[Nov 30, 2026]** 🎉 Our paper has been **accepted at AAAI 2027**, to be presented in **February 2027**.

---

## ✨ Overview

**CircuitFormer** is a circuit-native transformer that generates **SPICE netlists for analog circuits from a natural-language description**. Circuits are tokenized separately from natural language with **CKT (Circuit Tokenizer)**, a graph tokenizer that mines frequent subcircuits and turns them into tokens.

<p align="center">
  <img src="assets/architecture.png" width="360" alt="CircuitFormer architecture: an sBERT encoder reads the prompt, a decoder with cross-attention emits CKT tokens, and the CKT detokenizer turns them into a netlist">
</p>

```text
Prompt:  "Design a common-source amplifier with resistive load"

Output:  M1 1 2 0 0 model
         R1 3 1 1
         C1 1 0 1
         V1 3 0 1
         V2 2 0 1
```

```text
Prompt:  "Design a differential amplifier with an NMOS input pair, a PMOS
          current-mirror load and an NMOS tail current source"

Output:  M1 1 2 3 0 model
         M2 1 1 4 4 model
         M3 5 6 3 0 model
         M4 5 1 4 4 model
         M5 3 7 0 0 model
         V1 4 0 1
         V2 2 0 1
         V3 7 0 1
         V4 6 0 1
```

Here M1 and M3 form the NMOS input pair, sharing source node 3. M5 is the tail current source. M2 (diode-connected) and M4 form the PMOS current-mirror load. V1 is the supply, V2 and V4 drive the inputs, and V3 biases the tail.

### Highlights

- 🗂️ **Dataset:** 31,341 analog netlist / natural-language description pairs, extracted from 62 textbooks and checked with ngspice. It is the largest annotated analog netlist dataset to date.
- 🧩 **CKT tokenizer:** its vocabulary size doesn't grow with circuit size (O(1) instead of O(n<sub>max</sub>)). With 512 tokens it gives **57% shorter sequences** and a **2.3× better compression ratio** than BPE.
- 🎯 **CircuitFormer (0.5B):** **100% syntactic correctness** and an **83% functional success rate** on CircuitBench-100. That beats state-of-the-art open-source LLMs by 10 and 14 percentage points while using **240× fewer parameters**.

---

## 📊 Results

**CircuitBench-100** (100 text-to-circuit design requests)

| Model | Params | Success Rate ↑ | Valid Rate ↑ |
|---|:---:|:---:|:---:|
| GPT-OSS | 120B | 69% | 90% |
| Llama 3.3 | 70B | 31% | 60% |
| Mistral Large 2 | 123B | 32% | 85% |
| Gemma 3 | 27B | 23% | 64% |
| DeepSeek V3.2 | 685B | 63% | 94% |
| **CircuitFormer (ours)** | **0.5B** | **83%** | **100%** |

**Tokenizer compression** (topology-only netlists)

| Tokenizer | Vocab size | Compression ratio ↑ | Sequence length reduction vs. BPE ↑ |
|---|:---:|:---:|:---:|
| BPE (Tiktoken, GPT-4) | 200k | 1.09 | — |
| SentencePiece (Gemma 3) | 262k | 1.04 | — |
| CKT, min vocab | 92 | 1.94 | 43.8% |
| **CKT, optimal vocab** | **512** | **2.54** | **57.1%** |
| CKT, max vocab | 5139 | 3.16 | 65.5% |

See the [paper](https://arxiv.org/abs/2605.05773) for the full evaluation and ablations.

---

## 🧩 CKT: Circuit Tokenizer

CKT treats each netlist as a graph. It repeatedly merges the most frequent connected subcircuits into new vocabulary entries (grammar rules), so a whole circuit becomes a short sequence of component and subcircuit tokens plus the nodes they connect to. Decoding expands the rules back into a netlist.

<p align="center">
  <img src="assets/ckt_tokenizer.png" width="100%" alt="CKT mines frequent subcircuits from the circuit graphs and compresses each circuit into a short token sequence">
</p>

---

## 🚀 Quick start

### 1. Install

```bash
git clone https://github.com/touhid314/CircuitFormer.git
cd CircuitFormer
python3 -m venv .venv && source .venv/bin/activate

# Install the PyTorch build for your CUDA driver first (see pytorch.org), e.g.:
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Tested with Python 3.12, torch 2.9 and transformers 4.57.

### 2. Generate a circuit

Download the model from Hugging Face and run it:

```bash
hf download touhid314/circuitformer --local-dir checkpoints/circuitformer

python3 -m src.inference \
    --model_path checkpoints/circuitformer/model.safetensors \
    --instruction "Design a common-source amplifier with resistive load"
```

The model size, text encoder and CKT vocabulary are read from the files next to `model.safetensors`. Useful options:
- `--num_beams N` sets the beam search width (default 4).
- `--sample --temperature T --top_p P` turns on sampling.

---

## 🗂️ Dataset

The **CircuitFormer Dataset** is on Hugging Face: [touhid314/cktformer-dataset](https://huggingface.co/datasets/touhid314/cktformer-dataset). It has netlists, schematic images, descriptions and index files. Download it to `data/ckt_dataset/`:

```bash
hf download touhid314/cktformer-dataset --repo-type dataset --local-dir data/ckt_dataset
```

The models are trained on `sim_valid_filtered_index.jsonl`: 18,011 circuits that pass ngspice simulation and contain no subcircuit (`X`) instances.

The [CircuitBench-100 benchmark](data/circuitbench100/assertions/cktbench100_with_assertions.json) contains the 100 prompts, reference netlists, and structural assertions. See the [benchmark guide](data/circuitbench100/README.md) for evaluation commands.

### How the dataset was built

<p align="center">
  <img src="assets/dataset_pipeline.png" width="100%" alt="Dataset pipeline: PDF pages, YOLO figure extraction, a small VLM keeps circuit schematics, a VLM writes the netlist and description, and ngspice keeps only netlists that simulate">
</p>

1. Textbook pages are rendered to images.
2. **DocLayout-YOLO** crops every figure.
3. A small local VLM keeps only the circuit schematics.
4. A large VLM writes the netlist, a description and the circuit's names, using the crop and its full page.
5. **ngspice** keeps only the netlists that simulate.

The full pipeline is in [`dsmaker/`](dsmaker/README.md).

---

## 🏋️ Training

Training has two phases. Both run with one script.

1. **Decoder pre-training:** the GPT-2-style decoder learns to generate valid netlists in CKT tokens.
2. **Fine-tuning:** an [all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) encoder is connected through cross-attention, and the full model is trained on description → netlist pairs. For the first 25 epochs only cross-attention is trained.

```bash
# The defaults reproduce the released model (24 layers × 1020, CKT vocab 512, 100 + 100 epochs)
bash scripts/run_training.sh

# Every setting can be overridden through the environment
OUTPUT_ROOT=outputs/my_run EPOCHS_PHASE1=10 EPOCHS_PHASE2=10 bash scripts/run_training.sh

# BPE-tokenizer baseline
bash scripts/run_training_bpe.sh
```

To train your own CKT vocabulary (the released model uses `vocab_512`):

```bash
python3 src/tokenizer/CKT/CKT_train.py --vocab_size 512 --max_arity 4 --out_dir src/tokenizer/CKT/my_vocab
```

More detail is in [`docs/training.md`](docs/training.md).

---

## 📏 Evaluation

```bash
# 1. Generate a netlist for every CircuitBench-100 prompt
python3 -m src.evaluation.eval_warm_start \
    --model_path checkpoints/circuitformer/model.safetensors \
    --test_file data/circuitbench100/assertions/cktbench100_with_assertions.json \
    --output outputs/eval.txt

# 2. Functional success: grade the predictions with an LLM judge (needs GOOGLE_API_KEY in .env)
python3 -m src.evaluation.eval_grader --eval_file outputs/eval.txt

# 3. Syntactic validity: simulate every predicted netlist with ngspice
python3 -m src.evaluation.eval_validity outputs/eval.txt
```

- **API keys:** `cp .env.example .env` and fill in the keys you need. Keys for the baseline LLMs (`src/benchmark/`) go in the same file.
- **ngspice:** the validity check needs it (`sudo apt install ngspice`).

---

## 📁 Repository structure

```text
CircuitFormer/
├── src/
│   ├── models/          encoder-decoder model
│   ├── training/        phase 1 (decoder pre-training) and phase 2 (fine-tuning)
│   ├── tokenizer/       CKT tokenizer and trained vocabularies, BPE baseline
│   ├── evaluation/      CircuitBench evaluation, LLM judge, ngspice validity, MMD
│   ├── benchmark/       baseline LLMs on CircuitBench
│   ├── baselines/       AnalogGenie circuit serialization (tokenizer comparison)
│   ├── simulation/      ngspice runner and netlist validator
│   ├── data/            dataset loader and netlist preprocessing
│   ├── plotting/        paper plots
│   └── inference.py     generate a netlist from a prompt
├── dsmaker/             dataset construction pipeline (PDF → netlist + description)
├── data/circuitbench100/  CircuitBench test sets
├── scripts/             training and Hugging Face export scripts
└── docs/                training guide
```

---

## 📖 Citation

CircuitFormer has been accepted to AAAI 2027. Until the proceedings are published, please cite the arXiv preprint:

```bibtex
@misc{islam2026circuitformer,
  title         = {{CircuitFormer}: A Circuit Language Model for Analog Topology Design from Natural Language Prompt},
  author        = {Islam, Md Touhidul and Saha, Sujan Kumar and Farahmandi, Farimah and Tehranipoor, Mark},
  year          = {2026},
  eprint        = {2605.05773},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  doi           = {10.48550/arXiv.2605.05773},
  url           = {https://arxiv.org/abs/2605.05773}
}
```

## 📄 License

The code is released under the [Apache 2.0 License](LICENSE).
