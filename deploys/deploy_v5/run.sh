#!/bin/bash
# deploy_v5 训练入口 - 激进路线（目标 CUA ≥ 0.83）
#
# 相对 v4 (AUC 0.797) 的核心改动：
# 1. ESMM 多任务双塔：CTR + CVR + CTCVR 联合监督，利用 label_type=1 的稀疏正样本
# 2. 适度扩容：d_model 64→128, num_heads 4→8, num_hyformer_blocks 2→3
# 3. 序列扩展：seq_max_lens 256/256/512/512 → 384/384/768/768
# 4. 更强正则：dropout 0.05→0.10, label_smoothing 0.02
# 5. 更长训练：num_epochs 10→15, warmup 1000→1500, min_lr_ratio 0.05→0.02
#
# state_dict 兼容性：
#   evaluation_v5/model.py 必须用同样的 enable_esmm=True + 上述超参构造，
#   否则平台 strict load 会失败。配套使用 evaluation_v5/，不能用 evaluation/。
#
# d_model % T 整除验证：
#   num_queries=2, num_sequences=4, user_ns=5+user_dense_tok=1,
#   item_ns=2+item_dense=0 → num_ns=8, T = 2*4 + 8 = 16
#   d_model=128 % T=16 = 0 ✓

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
    --d_model 128 \
    --emb_dim 64 \
    --num_hyformer_blocks 3 \
    --num_heads 8 \
    --seq_encoder_type transformer \
    --hidden_mult 4 \
    --dropout_rate 0.10 \
    --rank_mixer_mode full \
    --seq_max_lens "seq_a:384,seq_b:384,seq_c:768,seq_d:768" \
    --batch_size 256 \
    --num_workers 4 \
    --buffer_batches 10 \
    --lr 2e-4 \
    --sparse_lr 0.05 \
    --num_epochs 15 \
    --patience 5 \
    --eval_every_n_steps 3000 \
    --warmup_steps 1500 \
    --min_lr_ratio 0.02 \
    --loss_type bce \
    --reinit_sparse_after_epoch 1 \
    --reinit_cardinality_threshold 100000 \
    --emb_skip_threshold 1000000 \
    --seq_id_threshold 10000 \
    --enable_esmm \
    --ctr_loss_weight 1.0 \
    --cvr_loss_weight 1.0 \
    --ctcvr_loss_weight 1.0 \
    --label_smoothing 0.02 \
    "$@"
