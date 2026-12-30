#!/bin/bash
# deploy_v4 训练入口
#
# 设计思路：
# - 完全沿用 deploy_example 的 PCVRHyFormer 架构，确保与 evaluation/ 端 state_dict 兼容
# - 修复 v1 的训练侧问题：BCE 替代反向 focal、batch=256 替代 64+accum=4、关 AMP
# - 新增 warmup + cosine LR 调度，前期防发散后期防欠拟合
# - 启用高基数 Embedding 重启（reinit_cardinality_threshold=100000）抑制超大 vocab 过拟合
# - eval_every_n_steps=3000 在大数据集上提早发现收敛信号

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"

# 显存碎片化缓解（PyTorch 2.7 + CUDA 12.6 推荐配置）
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python3 -u "${SCRIPT_DIR}/train.py" \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --ns_groups_json "${SCRIPT_DIR}/ns_groups.json" \
    --d_model 64 \
    --emb_dim 64 \
    --num_hyformer_blocks 2 \
    --num_heads 4 \
    --seq_encoder_type transformer \
    --hidden_mult 4 \
    --dropout_rate 0.05 \
    --rank_mixer_mode full \
    --seq_max_lens "seq_a:256,seq_b:256,seq_c:512,seq_d:512" \
    --batch_size 256 \
    --num_workers 4 \
    --buffer_batches 10 \
    --lr 2e-4 \
    --sparse_lr 0.05 \
    --num_epochs 10 \
    --patience 4 \
    --eval_every_n_steps 3000 \
    --warmup_steps 1000 \
    --min_lr_ratio 0.05 \
    --loss_type bce \
    --reinit_sparse_after_epoch 1 \
    --reinit_cardinality_threshold 100000 \
    --emb_skip_threshold 1000000 \
    --seq_id_threshold 10000 \
    "$@"
