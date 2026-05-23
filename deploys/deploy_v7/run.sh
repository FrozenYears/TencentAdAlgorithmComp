#!/bin/bash
# deploy_v7 训练入口 - 在 v5 (ESMM+扩容) 之上叠加 DIN + EMA + grad_accum
#
# 相对 v5 的核心改动：
# 1. DIN target attention 侧分支 (enable_din): 每个 seq domain 用 item NS Token
#    均值作 query，attention pooling → 4 域 concat → 投影到 D → 与 backbone
#    output concat 喂给 classifier。
# 2. Dense 参数 EMA (ema_decay=0.999, ema_start_step=2000): warmup 完后启动；
#    evaluate / save 时使用 EMA 权重。Embedding 不做 EMA（Adagrad 已自适应）。
# 3. Gradient accumulation = 2: effective batch = 512，更稳的梯度统计。
# 4. 更长训练: num_epochs 15→20, patience 5→6
# 5. 更深退火: warmup_steps 1500→2000, min_lr_ratio 0.02→0.01
# 6. 缩回 seq_max_lens 给 DIN 让显存: 384/384/768/768 → 256/256/512/512
#
# state_dict 影响：
# - 新增 keys: din_item_proj.*, din_attentions.seq_{a,b,c,d}.attention_mlp.*, din_proj.*
# - 形状变化: clsfier.0.weight [D,D] → [D, 2D], ctr_clsfier.0.weight 同
# - v5 ckpt 不能直接加载到 v7；必须配套 evaluation_v7/
#
# d_model % T 整除验证：
#   num_queries=2, num_sequences=4, user_ns=5+user_dense=1, item_ns=2+0 → num_ns=8
#   T = 2*4 + 8 = 16， d_model=128 % 16 = 0 ✓
#   （DIN 侧分支不参与 RankMixer token mixing，不影响 T）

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
    --seq_max_lens "seq_a:256,seq_b:256,seq_c:512,seq_d:512" \
    --batch_size 256 \
    --gradient_accumulation_steps 2 \
    --num_workers 4 \
    --buffer_batches 10 \
    --lr 2e-4 \
    --sparse_lr 0.05 \
    --num_epochs 20 \
    --patience 6 \
    --eval_every_n_steps 2500 \
    --warmup_steps 2000 \
    --min_lr_ratio 0.01 \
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
    --enable_din \
    --din_hidden_dim 64 \
    --ema_decay 0.999 \
    --ema_start_step 2000 \
    "$@"
