#!/bin/bash
# Train CircuitFormer: phase 1 (decoder pre-training on netlists) then
# phase 2 (encoder-decoder fine-tuning, text -> netlist).
#
# The defaults reproduce the paper's main model (outputs/checkpoint4_512):
#   24 x 1020 decoder, CKT vocab 512, all-mpnet-base-v2 encoder,
#   100 + 100 epochs, line-shuffle augmentation on.
# Every setting below can be overridden from the environment, e.g.
#   OUTPUT_ROOT=outputs/no_augment NO_SHUFFLE=true bash scripts/run_training.sh
#   (checkpoint6_noAugment used VOCAB_DIR=src/tokenizer/CKT/vocab_256,
#    EPOCHS_PHASE1=50 EPOCHS_PHASE2=50 NO_SHUFFLE=true)

# Run from the repo root no matter where the script is called from
cd "$(dirname "$0")/.." || exit 1
set -e

# --- Configuration ---
export CUDA_VISIBLE_DEVICES=${GPU_ID:-0}
DATA_INDEX=${DATA_INDEX:-"data/ckt_dataset/sim_valid_filtered_index.jsonl"}
OUTPUT_ROOT=${OUTPUT_ROOT:-"outputs/circuitformer_run"}
VOCAB_DIR=${VOCAB_DIR:-"src/tokenizer/CKT/vocab_512"}

# Refuse to overwrite an existing run (a 1-epoch test once overwrote checkpoint6).
# Set OVERWRITE=1 to allow it.
if [ -e "${OUTPUT_ROOT}/phase1_decoder_best.pt" ] && [ "${OVERWRITE:-0}" != "1" ]; then
    echo "ERROR: ${OUTPUT_ROOT} already contains a trained model. Change OUTPUT_ROOT or set OVERWRITE=1." >&2
    exit 1
fi

# Hyperparameters
LAYERS=${LAYERS:-24}
DIM=${DIM:-1020}
BATCH_SIZE=${BATCH_SIZE:-8}
EPOCHS_PHASE1=${EPOCHS_PHASE1:-100}
EPOCHS_PHASE2=${EPOCHS_PHASE2:-100}
UNFREEZE_EPOCH=${UNFREEZE_EPOCH:-25}
LR_PHASE1=${LR_PHASE1:-5e-5}
LR_PHASE2=${LR_PHASE2:-2e-5}
ENCODER_MODEL=${ENCODER_MODEL:-"sentence-transformers/all-mpnet-base-v2"}  # checkpoint5_512: BAAI/bge-large-en-v1.5

# Augmentation: true disables line shuffling (the "w/o Line Shuffle" ablation)
NO_SHUFFLE=${NO_SHUFFLE:-false}

SHUFFLE_ARG=""
if [ "$NO_SHUFFLE" = "true" ]; then
    SHUFFLE_ARG="--no_shuffle"
fi

# --- Phase 1: Decoder Pre-Training ---
echo "=================================================="
echo "Starting Phase 1: Decoder Pre-Training"
echo "Output: ${OUTPUT_ROOT}"
echo "Vocab: ${VOCAB_DIR}"
echo "=================================================="

python3 -m src.training.train_phase1_decoder \
    --data "${DATA_INDEX}" \
    --output_dir "${OUTPUT_ROOT}" \
    --vocab_dir "${VOCAB_DIR}" \
    --layers ${LAYERS} \
    --dim ${DIM} \
    --batch_size ${BATCH_SIZE} \
    --epochs ${EPOCHS_PHASE1} \
    --lr ${LR_PHASE1} \
    ${SHUFFLE_ARG}

echo "Phase 1 Complete. Best model saved at: ${OUTPUT_ROOT}/phase1_decoder_best.pt"

# --- Phase 2: Fine-Tuning ---
echo "=================================================="
echo "Starting Phase 2: Encoder-Decoder Fine-Tuning"
echo "Output: ${OUTPUT_ROOT}"
echo "=================================================="

python3 -m src.training.train_phase2_finetune \
    --phase1_ckpt "${OUTPUT_ROOT}/phase1_decoder_best.pt" \
    --data "${DATA_INDEX}" \
    --output_dir "${OUTPUT_ROOT}" \
    --vocab_dir "${VOCAB_DIR}" \
    --layers ${LAYERS} \
    --dim ${DIM} \
    --batch_size ${BATCH_SIZE} \
    --epochs ${EPOCHS_PHASE2} \
    --lr ${LR_PHASE2} \
    --unfreeze_epoch ${UNFREEZE_EPOCH} \
    --encoder_model "${ENCODER_MODEL}" \
    ${SHUFFLE_ARG}
echo "=================================================="
echo "Full Training Pipeline Complete!"
echo "Final model (used in the paper): ${OUTPUT_ROOT}/phase2_last.pt"
echo "=================================================="
