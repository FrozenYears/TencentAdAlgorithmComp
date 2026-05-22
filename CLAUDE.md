# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

2026腾讯广告算法大赛(TAAC2026)参赛项目。赛题为大规模推荐场景下的CVR(转化率)预测，评估指标为AUC-ROC。数据来自HuggingFace `TAAC2026/data_sample_1000`，120列flat parquet格式。

- 比赛官网: https://algo.qq.com/
- 第一轮截止: 2026年5月23日，第二轮: 2026年6月24日

## Commands

```bash
# 环境激活 (Windows)
.venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt

# 下载数据
python -c "from datasets import load_dataset; ds = load_dataset('TAAC2026/data_sample_1000'); ds['train'].to_parquet('data/taac2026_demo.parquet')"

# 训练主模型 (ESMM+DIN, 推荐方案)
cd src && python train_esmm.py --epochs 10 --device cuda

# 训练V2模型 (ESMM+DIN+DCN+Transformer)
cd src && python train_v2.py

# CPU训练
cd src && python train_esmm.py --epochs 10 --device cpu
```

## Architecture

### Data Pipeline

数据为120列flat parquet，特征分5类:
- **用户标量int** (35个): `user_int_feats_*` 单值特征，低基数直接embedding，高基数hash到10000桶
- **用户列表int** (11个): `user_int_feats_*` 多值特征，mean pooling
- **用户稠密** (10个): `user_dense_feats_*` 浮点向量
- **物品int** (14个): `item_int_feats_*` 标量+列表
- **域序列** (45个): `domain_{a,b,c,d}_seq_*` 4个行为域的item_id序列

`feature_engineering.py` 中 `FeatureProcessor` 在训练集上fit统计基数，决定每个特征用直接映射还是hash编码。`TAACDataset` 在构造时将整个DataFrame预处理为numpy数组。

### Model (ESMM + DIN + DCN)

`esmm_din_model.py` 中 `ESMM_DIN` 类:
- **共享Embedding层**: 所有特征共用同一套embedding lookup
- **DIN Target Attention**: 4个行为域各一个attention模块，候选item为query，行为序列为key/value
- **DCN Cross Network**: 3层显式特征交叉
- **双塔**: CTR Tower和CVR Tower各自DNN+DCN融合后输出
- **ESMM约束**: `CTCVR = pCTR * pCVR`

### Training

`train_esmm.py` 训练循环:
- ESMM损失 = `L_ctr(全体)` + `L_cvr(仅点击样本)` + `L_ctcvr(全体)`
- Warmup + Cosine Annealing学习率
- Early Stopping监控CTCVR AUC
- 模型checkpoint保存到 `models/`

### V2 Evolution (实验中)

`*_v2.py` 文件是增强版，新增交叉特征、Transformer序列建模、Focal Loss等，尚在迭代中。

## Key Conventions

- 标签字段 `label_type`: 0=未点击, 1=点击未转化, 2=转化
- 序列hash编码返回 `[1, HASH_BUCKET_SIZE]`，0保留给padding
- 训练脚本需从 `src/` 目录下运行（相对路径依赖 `../data/`, `../models/`）
- 主指标是CTCVR AUC（模型保存依据），竞赛评估用CVR AUC
- 工作日志记录在 `work_logs/`，研究文档在 `research/`

## Hardware

- GPU: RTX 5070 Laptop 8GB, CUDA 12.8
- PyTorch 2.11.0+cu128
- Python 3.12.10
