# deploy_v4 — 当前主力训练版本

## 设计原则

1. **完全沿用平台官方 PCVRHyFormer + RankMixer 架构**，保证 `model.py` 与
   `evaluation/model.py` 二进制完全一致 → state_dict 严格兼容 → 不会再触发 v1
   的 `strict load` 失败。
2. **修复 v1 训练侧的所有已知超参 bug**：
   - `loss_type=bce`（替换 v1 的 `focal_alpha=0.25` 反向）
   - `batch_size=256`（替换 v1 的 `64 + grad_accum=4`）
   - 不开 AMP（避免 fp16 数值问题）
3. **新增轻量优化**：
   - `dense_optimizer` 加 warmup + cosine LR 调度（不影响 state_dict）
   - `reinit_cardinality_threshold=100000` 启用高基数 Embedding 重启（KuaiShou MultiEpoch trick）
   - 兜底 ckpt：训练结束若 EarlyStopping 从未确认 best，强制保存 `global_step*.last`
4. **不改 model.py / dataset.py / utils.py** —— 所有调整都在 train.py / trainer.py /
   run.sh / ns_groups.json，不破坏与 evaluation 端的契约。

## 与 deploy_example 的精确差异

| 文件 | 状态 |
|---|---|
| `model.py` | **完全一致**（diff 为空） |
| `dataset.py` | **完全一致** |
| `utils.py` | **完全一致** |
| `ns_groups.json` | **完全一致** |
| `train.py` | +18 行（新增 `--warmup_steps` / `--total_steps` / `--min_lr_ratio` CLI 与 trainer 注入） |
| `trainer.py` | +80 行（`_build_lr_scheduler` 静态方法、`_ensure_final_checkpoint` 兜底、`_train_step` 末尾 `scheduler.step()`） |
| `run.sh` | 全新（针对 v1 失败教训重写超参） |

## run.sh 关键超参

| 项 | v4 值 | deploy_example 默认 | 说明 |
|---|---|---|---|
| `loss_type` | `bce` | `bce` | v1 错误用 focal 反向 → v4 显式 BCE |
| `batch_size` | 256 | 256 | v1 用 64+accum=4 → v4 单 step 256 |
| `lr` | 2e-4 | 1e-4 | 配合 warmup 提高峰值 |
| `sparse_lr` | 0.05 | 0.05 | Adagrad 自适应 |
| `num_epochs` | 10 | 999 | 明确上限 |
| `patience` | 4 | 5 | 略紧 |
| `eval_every_n_steps` | 3000 | 0 (epoch 末) | 大数据集上提早发现收敛 |
| `warmup_steps` | 1000 | — | v4 新增 |
| `min_lr_ratio` | 0.05 | — | v4 新增 |
| `reinit_cardinality_threshold` | 100000 | 0（禁用） | 启用 cold-restart |
| `emb_skip_threshold` | 1000000 | 0（禁用） | 跳过超百万 vocab 的 fid |
| `dropout_rate` | 0.05 | 0.01 | 略强正则 |
| `num_workers` | 4 | 16 | 适配云端 9 核 |
| `buffer_batches` | 10 | 20 | 适配 55GiB 内存 |
| `ns_tokenizer_type` | `rankmixer` | `rankmixer` | 与官方一致 |
| `user_ns_tokens / item_ns_tokens` | 5 / 2 | 5 / 2 | 与官方一致 |
| `num_queries` | 2 | 1 (CLI default) / 2 (官方 run.sh) | 与官方 run.sh 一致 |

## 平台上传清单

```
deploys/deploy_v4/
├── run.sh          ← 平台入口（执行权限 +x）
├── train.py
├── trainer.py
├── model.py        ← 与 evaluation/model.py 完全一致
├── dataset.py      ← 与 evaluation/dataset.py 完全一致
├── utils.py
└── ns_groups.json
```

不需要上传 `__pycache__/`、不需要单独的 `requirements.txt`（平台已预装 torch 2.7.1+cu126 / pyarrow / sklearn / tqdm 等）。

## 评估上传清单

evaluation 侧用项目根目录的 `evaluation/` 三件套，**不需要修改**：

```
evaluation/
├── infer.py
├── model.py
└── dataset.py
```

可选搭配 `prepare.sh` 安装额外依赖（一般无需）。

## 训练 → 评估流程

1. 平台 → Model Training → 上传 `deploys/deploy_v4/` 全部 7 个文件
2. 等训练完成，进 Instances → Output，确认存在 `global_stepN.layer=2.head=4.hidden=64.best_model/`，目录内含 `model.pt + schema.json + train_config.json + ns_groups.json`
3. 点 Publish 发布模型
4. 进 Model Management → 选刚发的模型 → Model Evaluation → 上传 `evaluation/` 3 个文件 → Submit
5. 等评估完成，查看分数

## 风险点 / 已知风险

- **`d_model % T == 0` 约束**：当前配置 `num_queries=2, num_sequences=4, user_ns=5, user_dense=1, item_ns=2, item_dense=0` → `T=2*4+5+1+2+0=16`，`d_model=64 % 16 == 0 ✓`。如果未来改 `num_queries / ns_tokens / d_model` 必须重新核算。
- **schema.json 必须在云端 TRAIN_DATA_PATH 目录中**，否则训练会 FileNotFoundError 退出（train.py 强制检查）。
- **warmup_steps=1000 对小数据集偏大**：若实际数据 < 1000 batch，learning rate 在整个训练期间都没爬到峰值。如遇此情况，调小到 100-300。
- **eval_every_n_steps=3000**：太小数据集（< 3000 steps total）会完全不触发步级 eval，只做 epoch 末 eval；保持 patience=4 + num_epochs=10 兜底。

## 调试钩子

如果在云端训练后 CUA 还是低，可以快速排查：

1. 看 TRAIN_LOG_PATH/train.log 第一个 epoch 的 `loss` 是否在下降
2. 看 valid AUC 是否在第 1 个 eval（约 step 3000）就 > 0.55
3. 看 `train_config.json` 是否被正确写入 ckpt 目录
4. evaluation 端可以本地用 `python -c 'from model import PCVRHyFormer; ...'` 验证 import OK
