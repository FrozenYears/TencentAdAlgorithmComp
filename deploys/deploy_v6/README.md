# deploy_v6 — v5 增强版（目标 CUA ≥ 0.83）

## 设计思路

v6 基于 `deploy_v5/`，保留 ESMM + 扩容主线，并按平台显存回退到更稳的训练配置：

- 开启 RoPE，补足序列位置信息
- 序列回退到 256/256/512/512，优先保证云端可跑
- 适度降低 dropout，避免过强正则压制容量
- 关闭高基数 embedding 重启，保留长尾记忆
- 缩短 warmup，略抬高 `min_lr_ratio`，让后期更新更充分

## 与 v5 的差异

| 项 | v5 | v6 |
|---|---|---|
| `use_rope` | False | True |
| `d_model` | 128 | 96 |
| `seq_a/seq_b` | 384 | 256 |
| `seq_c/seq_d` | 768 | 512 |
| `dropout_rate` | 0.10 | 0.08 |
| `reinit_cardinality_threshold` | 100000 | 0 |
| `warmup_steps` | 1500 | 1200 |
| `min_lr_ratio` | 0.02 | 0.03 |
| `label_smoothing` | 0.02 | 0.01 |

## 说明

当前版本已经按仓库里的 OOM 回退建议收缩过，适合直接上传云端训练。

## 兼容性

- 训练侧仍保持与 `evaluation_v5/` 的 strict-load 兼容
- 不修改 `evaluation/`
- 不做集成
