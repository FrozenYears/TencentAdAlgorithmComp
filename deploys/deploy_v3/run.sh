#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python3 -u "${SCRIPT_DIR}/train.py" \
    --d_model 64 \
    --emb_dim 24 \
    --num_cross_layers 3 \
    --batch_size 128 \
    --gradient_accumulation_steps 2 \
    --use_amp \
    --hash_threshold 1000000 \
    --hash_bucket_size 200000 \
    --lr 1e-4 \
    --sparse_lr 0.03 \
    --patience 4 \
    --cvr_loss_weight 1.0 \
    --ctcvr_loss_weight 1.5 \
    --max_pos_weight 20.0 \
    --num_workers 4 \
    --buffer_batches 10 \
    "$@"
