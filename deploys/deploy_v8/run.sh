#!/bin/bash
# deploy_v8: LongerEncoder + RoPE + AMP + BPR + R-Drop
#
# 相对 v7 的核心改动：
# 1. seq_encoder_type=longer: O(L*top_k) 替代 O(L²)，注意力内存降 20x
# 2. use_rope: 旋转位置编码，位置感知注意力
# 3. seq_max_lens 翻倍: 512/512/1024/1024（更多行为信号）
# 4. AMP 混合精度: float16 激活，内存减半
# 5. BPR pairwise loss: 直接优化排序质量（AUC 度量的是排序）
# 6. R-Drop: 两次前传 + KL 散度正则，减少过拟合
# 7. batch_size=64 + accum=8: effective batch=512，给 R-Drop 让内存
#
# model.py 与 v7 完全一致（LongerEncoder/RoPE 已内置，config 切换即可），
# state_dict 兼容性由 train_config.json 保证。
#
# 显存估算:
#   LongerEncoder(top_k=50) + AMP + batch=64 → ~12-14 GiB（19 GiB 限制内）
#   即使序列翻倍到 1024，仍远低于 v7 (batch=128 + Transformer) 的 OOM 线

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
    --seq_encoder_type longer \
    --seq_top_k 50 \
    --use_rope \
    --hidden_mult 4 \
    --dropout_rate 0.12 \
    --rank_mixer_mode full \
    --seq_max_lens "seq_a:512,seq_b:512,seq_c:1024,seq_d:1024" \
    --batch_size 64 \
    --gradient_accumulation_steps 8 \
    --num_workers 4 \
    --buffer_batches 10 \
    --lr 2e-4 \
    --sparse_lr 0.05 \
    --num_epochs 25 \
    --patience 8 \
    --eval_every_n_steps 2000 \
    --warmup_steps 3000 \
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
    --ema_start_step 3000 \
    --use_amp \
    --pairwise_weight 0.3 \
    --rdrop_alpha 0.5 \
    "$@"
