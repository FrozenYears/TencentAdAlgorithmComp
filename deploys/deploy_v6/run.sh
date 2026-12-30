#!/bin/bash
# deploy_v6 训练入口 - 激进增强路线（目标 CUA ≥ 0.83）
#
# 相对 v5 的新增尝试：
# 1. 开启 RoPE，增强序列位置建模
# 2. 序列回退到 256/256/512/512，优先保证 19GiB 平台可跑
# 3. 稍微降低 dropout，避免过强正则压制容量
# 4. 关闭高基数 Embedding 重启，保留更完整的长尾记忆
# 5. 收敛更平滑：更短 warmup + 稍高 min_lr_ratio
#
# state_dict 兼容性：
#   evaluation_v5/model.py 必须用同样的 enable_esmm=True + 上述超参构造，
#   否则平台 strict load 会失败。配套使用 evaluation_v5/，不能用 evaluation/。
#
# d_model % T 整除验证：
#   num_queries=2, num_sequences=4, user_ns=5+user_dense_tok=1,
#   item_ns=2+item_dense=0 → num_ns=8, T = 2*4 + 8 = 16
#   d_model=96 % T=16 = 0 ✓

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python3 -u "${SCRIPT_DIR}/train.py" \
    --ns_tokenizer_type rankmixer \
    --user_ns_tokens 5 \
    --item_ns_tokens 2 \
    --num_queries 2 \
    --ns_groups_json "" \
    --d_model 96 \
    --emb_dim 64 \
    --num_hyformer_blocks 3 \
    --num_heads 8 \
    --seq_encoder_type transformer \
    --hidden_mult 4 \
    --dropout_rate 0.08 \
    --rank_mixer_mode full \
    --use_rope \
    --seq_max_lens "seq_a:256,seq_b:256,seq_c:512,seq_d:512" \
    --batch_size 96 \
    --num_workers 4 \
    --buffer_batches 10 \
    --lr 2e-4 \
    --sparse_lr 0.05 \
    --num_epochs 15 \
    --patience 5 \
    --eval_every_n_steps 3000 \
    --warmup_steps 1200 \
    --min_lr_ratio 0.03 \
    --loss_type bce \
    --reinit_sparse_after_epoch 1 \
    --reinit_cardinality_threshold 0 \
    --emb_skip_threshold 1000000 \
    --seq_id_threshold 10000 \
    --enable_esmm \
    --ctr_loss_weight 1.0 \
    --cvr_loss_weight 1.0 \
    --ctcvr_loss_weight 1.0 \
    --label_smoothing 0.01 \
    "$@"
