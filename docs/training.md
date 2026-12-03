# CKT-Transformer Training Workflow 🚀

This document outlines the end-to-end process for training the CKT-Transformer model, from tokenizer generation to full fine-tuning.

## Overview
1.  **Tokenizer Training (`CKT_train.py`)**: Learn the circuit grammar (vocabulary and rules) from the netlist corpus.
2.  **Phase 1: Decoder Pre-Training (`train_phase1_decoder.py`)**: Train the Decoder-only model to generate valid topological structures (unconditional generation).
3.  **Phase 2: Full Fine-Tuning (`train_phase2_finetune.py`)**: Train the complete Encoder-Decoder architecture to generate circuits from natural language descriptions.

---

## 1. Train Tokenizer (CKT)
Before training the model, we must generate the vocabulary and context-free grammar rules from the dataset.

**Script:** `src/tokenizer/CKT/CKT_train.py`
**Input:** Dataset index JSONL (train split).
**Output:** `vocab.txt`, `rules.txt`, `vocab_ids.json` in `src/tokenizer/CKT/vocab`.

```bash
python3 src/tokenizer/CKT/CKT_train.py \
    --data data/ckt_dataset/sim_valid_filtered_index.jsonl \
    --vocab_size 1024 \
    --min_frequency 2 \
    --out_dir src/tokenizer/CKT/vocab \
    --include_ids
```

---

## 2. Phase 1: Decoder Pre-Training
We pre-train the Decoder (Autoregressive Transformer) on shuffled netlists. This teaches the model the "syntax" of circuits before it learns to condition on text.

**Script:** `src/training/train_phase1_decoder.py`
**Goal:** Minimize Negative Log Likelihood (NLL) of generating valid netlists.

### Command
```bash
python3 -m src.training.train_phase1_decoder \
    --data data/ckt_dataset/sim_valid_filtered_index.jsonl \
    --output_dir outputs/exp2_final1 \
    --layers 24 \
    --dim 1020 \
    --batch_size 16 \
    --epochs 100 \
    --lr 5e-4
```
**Key Arguments:**
- `--data`: Path to the index JSONL file (train split).
- `--layers`: Number of Transformer layers (must match Phase 2).
- `--dim`: Embedding dimension (must match Phase 2).
- `--base_path`: Root directory containing `ckt_dataset`.

---

## 3. Phase 2: Encoder-Decoder Fine-Tuning
Finally, we add the SBERT Encoder and fine-tune the entire sequence-to-sequence model (Text $\to$ Circuit). The Decoder is initialized with Phase 1 weights.

**Script:** `src/training/train_phase2_finetune.py`
**Input:** Pre-trained Phase 1 checkpoint (e.g., `phase1_decoder_best.pt`).

### Command
```bash
python3 -m src.training.train_phase2_finetune \
    --phase1_ckpt outputs/experiment2_phase1/phase1_decoder_best.pt \
    --data data/ckt_dataset/sim_valid_filtered_index.jsonl \
    --output_dir outputs/experiment2_phase2 \
    --layers 24 \
    --dim 1020 \
    --batch_size 32 \
    --epochs 100 \
    --unfreeze_epoch 5
```

**Key Arguments:**
- `--phase1_ckpt`: Path to the `.pt` file from Phase 1.
- `--unfreeze_encoder_epoch`: Epoch at which to unfreeze the BERT encoder (progressive training).
- `--freeze_decoder`: (Optional) Keep decoder frozen to train projection layer only initially.

---

## Verification & Monitoring
- **Logs:** Each script writes a `training_log.csv` and loss plots (`phaseX_loss.png`) to the output directory.
- **Evaluation:** Use `src/evaluation/eval_warm_start.py` to test the trained model.
