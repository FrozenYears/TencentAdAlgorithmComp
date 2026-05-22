# deploy_v5 — 激进路线：ESMM + 扩容 + 长序列（目标 CUA ≥ 0.83）

## 设计动机

v4 实测 CUA = **0.797519**，离复赛门槛 0.83 还有 +3.3% 的 gap。单纯调参做不到这个跨度，必须**架构层 + 监督层**一起发力。

## 与 v4 的核心差异

| 维度 | v4 | v5 |
|---|---|---|
| **监督信号** | 单 head CVR（`label_type==2`） | **ESMM 三任务**：CTR(all) + CVR(click 子集) + CTCVR(all) |
| **Backbone 容量** | d_model=64 / heads=4 / 2 blocks | d_model=128 / heads=8 / 3 blocks |
| **序列长度** | 256/256/512/512 | 384/384/768/768 |
| **正则** | dropout 0.05 | dropout 0.10 + label_smoothing 0.02 |
| **训练时长** | 10 epochs / warmup 1000 | 15 epochs / warmup 1500 |
| **LR 衰减深度** | min_lr_ratio 0.05 | min_lr_ratio 0.02 |
| **state_dict** | 与 evaluation/ 一致 | **不兼容 evaluation/**；必须配套 evaluation_v5/ |

## 关键技术：ESMM 多任务双塔

### 监督利用率提升
TAAC 数据中 `label_type=1`（**点击未转化**）占比远高于 `label_type=2`（转化）。v4 把 label_type=1 当作"负样本"丢掉，浪费了"用户感兴趣"的高密度信号。v5 引入：

- **CTR head**（`ctr_clsfier`）：监督 `(label_type >= 1)`，所有样本参与
- **CVR head**（`clsfier`）：监督 `(label_type == 2)`，仅点击子集参与
- **CTCVR**：`p_ctcvr = sigmoid(ctr) × sigmoid(cvr)`，监督 `(label_type == 2)`，所有样本参与

损失：`L = α·L_ctr + β·L_cvr + γ·L_ctcvr`（v5 默认 α=β=γ=1）

### state_dict 影响
v5 model 新增 `ctr_clsfier.*` 共 6 个参数（128→128 LayerNorm linear + 128→1 final）。**这意味着 evaluation 侧必须用同样的 `enable_esmm=True` 构造 model**，否则 strict load 抛 `unexpected key`。所以 v5 配套必须用 `evaluation_v5/`，**不能复用 `evaluation/`**。

### 推理输出
`model.predict(inp)` 在 ESMM 模式下返回 `(logit(p_ctcvr), backbone_emb)`。`logit(p_ctcvr)` 已经把 `sigmoid(ctr) × sigmoid(cvr)` 转回了 logit 空间，所以 `evaluation_v5/infer.py` 与 `evaluation/infer.py` 几乎无差异（只是 `_FALLBACK_MODEL_CFG` 默认值改成了 v5 配置）。

## d_model % T 整除约束验证

```
num_queries        = 2
num_sequences      = 4 (seq_a, seq_b, seq_c, seq_d)
num_user_ns_tokens = 5
user_dense_token   = 1  (user_dense_dim=10 > 0)
num_item_ns_tokens = 2
item_dense_token   = 0  (item_dense_dim=0)
num_ns             = 5 + 1 + 2 + 0 = 8
T                  = 2 * 4 + 8 = 16
d_model % T        = 128 % 16 = 0  ✓
```

如果未来要调 `num_queries / ns_tokens / d_model` 必须重算 T。

## 显存估算（19 GiB 限制）

- Embedding 表：千万级 vocab × 64 dim ≈ 600 MB（`emb_skip_threshold=1000000` 跳过超大）
- Backbone 中间激活：3 blocks × batch 256 × seq 768 × d=128 × 4B ≈ 300 MB peak
- ESMM 双 head：2 × (128² + 128) ≈ 微不足道
- 优化器状态：AdamW 2x 参数 ≈ 40 MB (dense)，Adagrad 1x 参数 ≈ 600 MB (sparse)
- 总计：< 2 GB（实际可能更高因 dataloader buffer 等）

**预估 19 GiB 显存充足**。若 OOM：先把 `seq_max_lens` 回退到 256/256/512/512，再考虑 batch 减半。

## 平台上传清单

### 训练阶段
上传 `deploys/deploy_v5/` 下**除 `README.md` 外**的 7 个文件：
```
run.sh, train.py, trainer.py, model.py, dataset.py, utils.py, ns_groups.json
```

### 评估阶段（必须用 evaluation_v5/，不能用 evaluation/）
上传 `evaluation_v5/` 全部 3 个文件：
```
infer.py, model.py, dataset.py
```

## Smoke Test 已通过

本地完整 smoke test 验证：
1. `PCVRHyFormer(enable_esmm=True)` 构造成功
2. `T=16, d_model=128, 128 % 16 == 0` ✓
3. `state_dict` 含 6 个 `ctr_clsfier.*` key + 6 个 `clsfier.*` key
4. `forward / forward_multitask / predict` 三种调用均正常
5. `predict` 返回的 logit 与 `logit(sigmoid(ctr) * sigmoid(cvr))` 完全一致（diff=0）
6. `_train_step` ESMM 三任务损失计算正确，梯度流正常，loss 有限
7. LR warmup scheduler 工作正常（step=1 时 lr=2e-5）
8. **deploy_v5/model.py 与 evaluation_v5/model.py 字节完全一致**
9. **train side 保存的 state_dict 可被 eval side strict load**，且 predict 输出完全一致

## 风险点

| 风险 | 缓解 |
|---|---|
| ESMM 三 loss 权重不当 → 某一任务主导 | 默认 α=β=γ=1 起步；若 CTR loss 过强可降至 0.5 |
| 显存 OOM | 缩短 seq_max_lens；缩小 d_model 到 96 |
| 训练时间过长 | num_epochs 已限 15，eval_every_n_steps=3000 提早收敛 |
| label_smoothing 过强 → 欠拟合 | 默认 0.02（弱），可关到 0 |
| ns_groups_json="" 的 fallback | 与 v4 一致，每特征单组，已验证可工作 |
| evaluation/ 误用 | **v5 必须配 evaluation_v5/**，否则 strict load 失败 |

## 性能预期

基于 v4=0.797 的基线，叠加 5 项改动的累计预期：

| 改动 | 预期增益 |
|---|---|
| ESMM 多任务 | +1.5 ~ +2.5% |
| 扩容 (d=128, 3 blocks) | +0.5 ~ +1.0% |
| 长序列 (768) | +0.2 ~ +0.5% |
| 强正则 (dropout 0.10, LS 0.02) | +0.2 ~ +0.5% |
| 训练策略（更长 warmup + 深退火） | +0.1 ~ +0.3% |
| **合计** | **+2.7 ~ +5.0%** |

目标：**0.797 → 0.82-0.85**，0.83 在合理范围内。
