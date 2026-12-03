#!/bin/bash

# Run from the repo root no matter where the script is called from
cd "$(dirname "$0")/.." || exit 1
# run_training_bpe.sh
# Full pipeline using Tiktoken BPE (o200k_base) for Decoder

# Configuration
export CUDA_VISIBLE_DEVICES=0
EXP_NAME="experiment_bpe3"
OUTPUT_DIR="outputs/$EXP_NAME"

# Refuse to overwrite an existing run (a 1-epoch test once overwrote checkpoint6).
# Set OVERWRITE=1 to allow it.
if [ -e "${OUTPUT_DIR}/phase1_decoder_best.pt" ] && [ "${OVERWRITE:-0}" != "1" ]; then
    echo "ERROR: ${OUTPUT_DIR} already contains a trained model. Change the output dir or set OVERWRITE=1." >&2
    exit 1
fi
DATA_INDEX="data/ckt_dataset/sim_valid_filtered_index.jsonl" # Update this to your actual index path

# Augmentation
NO_SHUFFLE=false # Set to true to disable line shuffling augmentation

SHUFFLE_ARG=""
if [ "$NO_SHUFFLE" = "true" ]; then
    SHUFFLE_ARG="--no_shuffle"
fi

# Phase 1: Pre-train Decoder with BPE
echo "Starting Phase 1: Decoder Pre-training (BPE)..."
python3 -m src.training.train_phase1_decoder \
    --decoder_tokenizer src/tokenizer/BPE/vocab2000/tokenizer.json \
    --epochs 30 \
    --batch_size 8 \
    --output_dir "$OUTPUT_DIR" \
    --dim 1020 \
    --layers 24 \
    --lr 1e-4\
    --data "$DATA_INDEX" \
    ${SHUFFLE_ARG}

# Phase 2: Fine-tune Encoder-Decoder
# We point to the phase 1 output checkpoint
PHASE1_CKPT="$OUTPUT_DIR/phase1_decoder_best.pt"

echo "Starting Phase 2: Fine-tuning (BPE)..."
python3 -m src.training.train_phase2_finetune \
    --decoder_tokenizer src/tokenizer/BPE/vocab2000/tokenizer.json \
    --phase1_ckpt "$PHASE1_CKPT" \
    --epochs 100 \
    --batch_size 8 \
    --output_dir "$OUTPUT_DIR" \
    --dim 1020 \
    --layers 24 \
    --data "$DATA_INDEX" \
    --unfreeze_epoch 25 \
    ${SHUFFLE_ARG}

echo "Training Complete. Results in $OUTPUT_DIR"
