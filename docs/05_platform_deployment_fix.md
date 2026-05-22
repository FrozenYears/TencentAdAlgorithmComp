# 腾讯Angel平台部署指南（修正版）

## 核心问题

经过对比官方示例代码，发现我们的脚本存在以下问题：

### 1. 缺少schema.json

官方数据集需要一个`schema.json`文件来定义特征布局，格式如下：

```json
{
  "user_int": [[fid, vocab_size, dim], ...],
  "item_int": [[fid, vocab_size, dim], ...],
  "user_dense": [[fid, dim], ...],
  "seq": {
    "seq_a": {
      "prefix": "domain_a_seq",
      "ts_fid": 38,
      "features": [[fid, vocab_size], ...]
    },
    ...
  }
}
```

### 2. 数据读取方式

官方使用`IterableDataset`直接读取Parquet文件，而不是用pandas加载到内存。

### 3. 检查点命名

官方格式：`global_step{N}.best_model/model.pt`

---

## 两种部署方案

### 方案A：使用官方baseline代码（推荐）

直接使用`deploy_example/`目录下的官方代码，只需修改超参数：

```bash
# 1. 上传deploy_example/目录下的所有文件
# 2. 修改run.sh中的超参数
# 3. 提交训练任务
```

**优点**：
- 代码完全兼容平台
- 数据读取高效（IterableDataset）
- 检查点格式正确

**缺点**：
- 使用官方baseline模型，不是我们的优化版

### 方案B：适配我们的代码到官方格式

需要修改我们的代码以兼容官方数据格式：

1. 创建`schema.json`生成脚本
2. 修改数据读取为IterableDataset
3. 修改检查点保存格式

---

## 推荐方案

**第一轮提交**：使用方案A（官方baseline）快速出分

**第二轮提交**：在方案A基础上集成我们的优化（DCN、Focal Loss等）

---

## 操作步骤

### 步骤1：使用官方baseline快速出分

1. 登录 https://algo.qq.com/
2. 上传`deploy_example/`目录下的所有文件
3. 修改`run.sh`中的超参数（可选）
4. 提交训练任务
5. 等待训练完成
6. 发布模型并运行评估

### 步骤2：集成优化（第二轮）

1. 基于官方代码添加DCN层
2. 添加Focal Loss
3. 添加Warmup学习率调度
4. 重新训练并提交

---

*更新时间: 2026年5月19日*
