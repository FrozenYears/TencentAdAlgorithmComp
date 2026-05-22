# TAAC2026 — 腾讯广告算法大赛 2026 CVR 预测

> 项目目标：以"最大化获奖概率"为导向，在 Tencent Angel Machine Learning Platform 上完成 CVR 预测任务的端到端训练 + 评估提交。
>
> 本 README 是 agent 交接 / 新人接手时的第一入口，请先完整读一遍再动手。

---

## 1. 比赛背景

- **比赛**：2026 腾讯广告算法大赛（TAAC2026）与 KDD Cup 2026 联动
- **官方名**：TENCENT UNI-REC CHALLENGE — Towards Unifying Sequence Modeling and Feature Interaction for Large-scale Recommendation
- **赛道**：Academic Track（学术，限学生） / Industrial Track（工业，对所有人开放）—— 独立 leaderboard
- **官网**：https://algo.qq.com/    规则：https://algo.qq.com/rules
- **奖池**：88.5 万美元（约 600 万元）
- **第一轮**：2026/04/24 – 2026/05/23 23:59:59 **AOE**（= 北京时间 5/24 19:59:59）
- **第二轮**：2026/05/25 – 2026/06/24，第一轮 Top 50（学术）/ Top 20（工业）晋级
- **数据**：HuggingFace `TAAC2026/data_sample_1000`（demo 1000 行；正式集百万级 / 千万级）

### 评估指标（关键，曾误解）
- **唯一指标 = ROC-AUC**（sample-wise binary AUC）
- 用户口口相传的 "CUA score" 实际就是平台 UI 上的 ROC-AUC，没有 user-wise 平均、没有复合
- **AUC = 0.5 ≠ "模型差一点"，而是"分数与 ground truth 完全无相关"**（顺序随机 / 预测常数 / key 完全错位）

### 关键规则约束
| 项 | 限制 |
|---|---|
| 集成（ensembling） | **明确禁止**，违规 3 次取消资格 |
| 每日提交 | 学术 3 次 / 工业 4 次（每 24h 滚动，AOE 15:59:59 重置） |
| 推理单次 | 最长 30 分钟，超时自动 kill |
| 脚本上传 | 总大小 ≤ 100 MB |
| 外部数据 / 预训练模型 | 未明确禁止，但建议只用官方数据 |

---

## 2. 平台部署模式（最关键、最易混淆）

**训练与评估是两阶段独立提交**，互相之间通过 ckpt 目录传递权重。

```
[训练任务]  上传 deploys/deploy_v?/  → 平台执行 run.sh → 输出到 TRAIN_CKPT_PATH/global_step*.best_model/  （deploys/deploy_example是官方示例）
                                                                 ↓
                                              [发布模型] = 把这个目录注册为可评估 model
                                                                 ↓
[评估任务]  上传 evaluation/        → 平台执行 infer.py main()
                                    → 读 MODEL_OUTPUT_PATH 加载权重
                                    → 写 EVAL_RESULT_PATH/predictions.json
```

### 训练阶段（你上传的代码 = 训练侧）

**入口**：`run.sh`（必须存在，平台自动 chmod +x 并执行）

**环境变量**（平台注入，脚本内 `$XXX` 直接用）：
- `TRAIN_DATA_PATH` — 训练数据目录（含 `*.parquet` + `schema.json`）
- `TRAIN_CKPT_PATH` — 模型保存目录
- `TRAIN_TF_EVENTS_PATH` — TensorBoard 事件目录
- `TRAIN_LOG_PATH` — 日志目录
- `USER_CACHE_PATH` — 用户缓存（20GB 配额）

**Checkpoint 命名规范（强制）**：
- 子目录名必须以 `global_step` 开头
- 允许字符 `a-z A-Z 0-9 _ - = .`，最长 300 字符
- 例：`global_step2500.layer=2.head=4.hidden=64.best_model/`
- 目录内必须包含 `model.pt`（state_dict）
- **强烈推荐**伴随 `schema.json`、`train_config.json`、`ns_groups.json` 三个 sidecar 文件（evaluation 端会读取）

### 评估阶段（`evaluation/` 目录 = 评估侧）

**入口**：`infer.py` 中的 `main()` 函数，**无参数**

**环境变量**：
- `MODEL_OUTPUT_PATH` — 加载训练时保存的 ckpt 目录（含 model.pt + sidecar）
- `EVAL_DATA_PATH` — 测试数据目录（含 `*.parquet` + 可选 `schema.json`）
- `EVAL_RESULT_PATH` — 写出 `predictions.json` 的目录
- `EVAL_INFER_PATH` — 当前推理脚本所在目录
- `USER_CACHE_PATH` — 同训练阶段

**输出格式（必须严格遵守）**：

```json
{
  "predictions": {
    "user_001": 0.8732,
    "user_002": 0.1245
  }
}
```

- key 必须是 **string** 类型的 user_id（不是 int！）
- value 必须是 [0, 1] 的 float
- 必须覆盖测试集所有 user_id（多余 / 缺失都会显著影响分数）

**可选**：上传 `prepare.sh` 在推理前安装依赖（在已激活的 conda 环境内执行）

---

## 3. 数据格式

来自 HuggingFace `TAAC2026/data_sample_1000`，**120 列 flat parquet**，主要分 5 类：

| 类别 | 列前缀 | 数量 | 描述 |
|---|---|---|---|
| 用户标量 int | `user_int_feats_*` | 35 | 单值或 list，配合 `schema.user_int = [[fid, vocab_size, dim], ...]` |
| 用户列表 int | `user_int_feats_*` | 11 | list 类型 list_dim 可变 |
| 用户稠密 | `user_dense_feats_*` | 10 | float vector |
| 物品 int | `item_int_feats_*` | 14 | 标量 + 列表 |
| 域序列 | `domain_{a,b,c,d}_seq_*` | 45 | 4 个行为域的 item_id + side-info + timestamp 序列 |

**关键字段**：
- `user_id` — 训练时 int64，**推理输出 JSON 时必须 str 化**
- `item_id`、`timestamp`
- `label_type` — `0=未点击 / 1=点击未转化 / 2=转化`；**CVR 二分类正样本 = `label_type == 2`**

**schema.json 格式**（驱动 dataset 与 model 的"夫妻协议"）：

```json
{
  "user_int":   [[fid, vocab_size, dim], ...],
  "item_int":   [[fid, vocab_size, dim], ...],
  "user_dense": [[fid, dim], ...],
  "seq": {
    "seq_a": {"prefix": "domain_a_seq", "ts_fid": 90, "features": [[fid, vocab_size], ...]},
    "seq_b": {...}, "seq_c": {...}, "seq_d": {...}
  }
}
```

**时间桶**：`dataset.BUCKET_BOUNDARIES`（64 条边界，对数分布 5s→1y），`NUM_TIME_BUCKETS = 65`（含 padding=0）；模型侧 `nn.Embedding(num_time_buckets, d_model, padding_idx=0)`，二者必须严格一致。

---

## 4. 当前目录结构

```
TencentAdAlgorithmComp2026/
├── README.md                     ← 本文件
├── CLAUDE.md                     Claude Code 项目指令
├── Project_Highest_Prompts.md    项目最高指令（不入 git）
├── requirements.txt              本地依赖（torch>=2 / pandas / pyarrow ...）
├── Tencent Angel Machine Learning Platform User Guide.md  平台手册（不入 git）
│
├── deploys/                      训练侧代码（云端训练上传）
│   ├── deploy_example/           ★ 平台官方 baseline (PCVRHyFormer + RankMixer)
│   ├── deploy_v1/                第 1 版 (DIN+DCN 简化) — 云端 AUC=0.5 + 评估 Failed
│   ├── deploy_v3/                中间版 (含 infer.py，但 model 架构与 evaluation 不兼容)
│   ├── deploy_v4/                修复版 (PCVRHyFormer + warmup-cosine) — 云端 AUC=0.797519
│   ├── deploy_v5/                ★ 激进版 (ESMM 双塔 + d=128 + 长序列，目标 ≥ 0.83)
│   └── deploy_vx/                空（已清理）
│
├── evaluation/                   ★ 评估侧代码 v4 配套（PCVRHyFormer 单 head，无 ESMM）
│   ├── infer.py                  main() 入口
│   ├── model.py                  与 deploy_v4/model.py 字节一致
│   └── dataset.py                与 deploy_v4/dataset.py 字节一致
│
├── evaluation_v5/                ★ 评估侧代码 v5 配套（PCVRHyFormer + ESMM 双塔）
│   ├── infer.py                  main() 入口，_FALLBACK_MODEL_CFG 含 enable_esmm=True
│   ├── model.py                  与 deploy_v5/model.py 字节一致（含 ctr_clsfier）
│   └── dataset.py                与 deploy_v5/dataset.py 字节一致（含 ctr_label）
│
├── src/                          本地实验代码（不上云）
│   ├── baseline_cvr.py           最早 baseline
│   ├── lgbm_cvr.py / ensemble_cvr.py  树模型 / 集成 (集成已禁)
│   ├── esmm_din_model.py + train_esmm.py    v1 (ESMM+DIN+DCN, README 声称 AUC=0.7528)
│   ├── esmm_din_v2.py + train_v2.py + feature_engineering_v2.py
│   │                              v2 (增强版，含 DCN-V2 / Transformer / Focal / SSL)
│   │                              ⚠ checkpoint 实际只跑 1 epoch，多处 dead code/leakage
│   └── feature_engineering.py    v1 特征工程
│
├── data/                         数据缓存（被 .gitignore 忽略）
├── models/                       本地训练 ckpt（被忽略）
├── docs/                         部署文档
│   ├── 04_platform_deployment_guide.md
│   └── 05_platform_deployment_fix.md
├── research/                     赛前调研（9 份 md，无实验数据）
├── work_logs/                    工作日志（停留在 baseline 阶段）
├── baseline/                     ⚠ 2025 年 SASRec 比赛 baseline 的 clone，与本赛题无关
└── temp/                         临时与 git 历史导出参考（忽略）
```

---

## 5. 历史诊断（deploy_v1 失败根因）

deploy_v1 在云端**训练成功**（loss 收敛），但 **CUA=0.5 + 评估 Failed**。子 agent 调研后确认：

### 5.1 训练侧问题（导致 AUC=0.5）

| # | 问题 | 证据 | 修复 |
|---|---|---|---|
| 1 | **focal_alpha=0.25 反向** | `utils.py:280` 公式给正样本权重 0.25、负样本 0.75；CVR 正样本 <5% 本就稀少又被压制 → 输出趋近常数 | 改 `loss_type=bce`，或 `focal_alpha=0.75` |
| 2 | **AMP + Focal 下溢** | FP16 下 `(1-p_t)^γ` 在 p_t≈1 时下溢为 0 | 关 `--use_amp` 或换 BCE |
| 3 | **batch 太小** | `batch_size=64 + grad_accum=4`，每 batch 见到正样本 < 3 个 | batch_size ≥ 256 |
| 4 | **单塔伪 ESMM** | 类名 `ESMM_DIN_DCN` 但 forward 实际只输出 1 logit，无 CTR/CVR 双塔约束 | 改成真双塔 / 或正名 `DIN_DCN_CVR` |

### 5.2 评估侧问题（导致评估 Failed）⚠️ 最关键

**根因**：`evaluation/infer.py` 是**平台官方模板**，固定 `from model import PCVRHyFormer, ModelInput`，并用 `strict=True` 加载 state_dict。

deploy_v1 训练保存的是 `ESMM_DIN_DCN` 的 state_dict（370 行的简化模型），**与 PCVRHyFormer 架构完全不同** → `load_state_dict(strict=True)` 必然抛出 `RuntimeError: missing/unexpected keys` → 评估 Failed。

**核心约束**：**训练侧 model.py 必须导出与 `evaluation/model.py` 完全一致的 `PCVRHyFormer` 类**（state_dict key + 形状都要兼容），dataset.py 必须导出 `PCVRParquetDataset, FeatureSchema, NUM_TIME_BUCKETS`。

---

## 6. deploy_v4 设计约束

### 6.1 硬约束（违反 = 评估 Failed）

1. `model.py` 必须导出 `class PCVRHyFormer` 且 forward 接收 `ModelInput` NamedTuple
2. `dataset.py` 必须导出 `PCVRParquetDataset`, `FeatureSchema`, `NUM_TIME_BUCKETS`
3. state_dict 所有 key + 形状必须与 `evaluation/model.py` 中的 PCVRHyFormer 完全对齐
4. Ckpt 目录名以 `global_step` 开头，内含 `model.pt`
5. 必须把 `schema.json` + `train_config.json`（+ 可选 `ns_groups.json`）一起拷到 ckpt 目录里（infer.py 会从这里反射出模型超参）
6. 结构性超参（`d_model`、`emb_dim`、`num_queries`、`num_hyformer_blocks`、`num_heads`、`hidden_mult`、`ns_tokenizer_type`、`user_ns_tokens`、`item_ns_tokens`、`use_time_buckets` 等）通过 `train_config.json` 传递给评估端

### 6.2 软约束（可优化）

- 训练超参：`lr` / `sparse_lr` / `batch_size` / `num_epochs` / `patience` / `loss_type` / `seq_max_lens`
- NS 分组：`ns_groups.json` 调整 user / item 特征聚类
- 序列截断：`seq_max_lens` 可调大（注意显存 19 GiB 限制）
- 重初始化高基数 emb：`reinit_cardinality_threshold` 改为非 0（默认禁用）
- Dropout / weight decay

### 6.3 d_model 整除约束

`rank_mixer_mode='full'` 时要求 `d_model % T == 0`，其中 `T = num_queries * num_sequences + num_ns`。
- `num_sequences = 4`（4 个域）
- `num_ns = num_user_ns + (1 if user_dense else 0) + num_item_ns + (1 if item_dense else 0)`
- 默认 `user_ns_tokens=5, item_ns_tokens=2, user_dense=10维>0 → +1` → `num_ns = 8`
- `num_queries=2 → T = 16`，`d_model=64` (64%16=0 ✓)
- 若调整必须重新验证整除关系

---

## 7. 开发与提交命令

```bash
# 本地环境 (Windows)
.venv\Scripts\activate
pip install -r requirements.txt

# 下载 demo 数据
python -c "from datasets import load_dataset; ds = load_dataset('TAAC2026/data_sample_1000'); ds['train'].to_parquet('data/taac2026_demo.parquet')"

# 本地训练（src/ 下）
cd src && python train_esmm.py --epochs 10 --device cpu        # v1
cd src && python train_v2.py                                   # v2 (实验性)

# 本地试跑 deploy_example（需要平台 schema.json + parquet 数据）
cd deploys/deploy_example && bash run.sh
```

**提交平台**：
1. **训练任务**：登录 https://algo.qq.com → Model Training → 上传 `deploys/deploy_v4/` 全部文件 → Submit → Run
2. **发布模型**：训练完成 → Instances → Output → 选 ckpt → Publish → 填名称
3. **评估任务**：Model Management → 选模型 → Model Evaluation → 上传 `evaluation/` 全部文件（+ 可选 `prepare.sh`）→ Submit

---

## 8. 平台运行环境

| 资源 | 规格 |
|---|---|
| GPU | 20% 单 GPU 算力 / 19 GiB 显存（虚拟化分区） |
| CPU | 9 核 |
| 内存 | 55 GiB |
| OS | Ubuntu 22.04 |
| Python | 3.10.20 |
| CUDA | 12.6 |
| PyTorch | 2.7.1+cu126 |
| 预装包 | torch / pandas / pyarrow / scikit-learn / lightgbm / xgboost / catboost / torchrec / fbgemm-gpu / transformers / pytorch-lightning ... |

---

## 9. 关键资源链接

- [比赛官网](https://algo.qq.com/)
- [比赛规则](https://algo.qq.com/rules)
- [HuggingFace 数据集](https://huggingface.co/datasets/TAAC2026/data_sample_1000)
- [Tencent Angel Platform User Guide.md](./Tencent%20Angel%20Machine%20Learning%20Platform%20User%20Guide.md)（项目根目录手册）

---

## 10. 给下一位 agent / 接手者的提示

1. **不要再触碰 `evaluation/` 目录**，它是平台官方模板（与 `deploys/deploy_example/` 严格对齐）
2. **训练 model.py 必须导出 `PCVRHyFormer`**，否则评估 100% Failed（v1 教训）
3. **第一轮截止 = 北京时间 5/24 19:59:59 AOE**，提交次数每天上限 3-4 次，**单次失败的提交不计**
4. **集成禁止**，单模型即可
5. **predictions.json key 必须 str(user_id)**，覆盖所有测试集 user
6. README 里曾出现的 "v1 CVR AUC=0.7528"、"v2 CVR AUC=0.8159" **没有日志/checkpoint 佐证**，本地 v2 实际 ckpt 显示只跑了 1 个 epoch
7. **`baseline/` 是 2025 年 SASRec 比赛的代码，与本赛题无关**，别参考
8. work_logs / research 是赛前调研，没有实验复盘数据

---

*最后更新: 2026-05-22*
