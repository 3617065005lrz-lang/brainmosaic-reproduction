# 数据说明

本仓库不包含任何数据。需要自行准备下面两部分。

## 1. EEG 原始数据

- 数据集：ZuCo 1.0，任务 1（SR，正常阅读影评句子），从 [OSF](https://osf.io/q3zws/) 下载，使用前请阅读其许可条款
- 只用到一个文件：被试 ZAB 的 `resultsZAB_SR.mat`（约 846 MB）
- 放到：`data/raw/resultsZAB_SR.mat`

运行 `python src/preprocess.py --step eeg`，它会：

1. 读取每句话的 `rawData`（105 通道）。
2. 剔除没有 EEG 的 8 句（从 0 数，序号为 27、69、172、182、204、205、250、349），剩 392 句。
3. 在右侧补零，统一到最长的 5969 个时间点。不做滤波、归一化等其他处理。
4. 用随机种子 42 按句子划分为训练集 313 句、验证集 79 句，写入 `data/processed/`。

## 2. 文本标签

论文没有公开完整的文本标注流程，本项目的标签是自制的替代品：先用 spaCy 提取内容词，再用本地 Qwen3-8B 生成释义和句子属性，最后做规则清洗与复核。这一步含人工修正，**不能一键重做，标签文件也没有放进仓库**。

需要放入 `data/processed/text_labels/` 的两个 CSV：

| 文件 | 必需的列 |
|---|---|
| `segmentation_final.csv` | `sentence`，`words1`、`words2`……（每列一个语义单元），`sentence_mode`，`subjectivity`，`semantic_focus` |
| `semantic_explanations_reviewed.csv` | `key`（语义单元），`explanation`（英文释义） |

- `sentence` 必须与 EEG 文件里的句子完全一致。
- `sentence_mode` 取 `statement`、`question`、`negative`、`imperative`。
- `subjectivity` 取 `objective`、`subjective`。
- `semantic_focus` 取 `I/we`、`you`、`others`、`thing`、`event`。

运行 `python src/preprocess.py --step text`，它会用 Qwen3-Embedding-8B 计算向量（截取前 256 维），再把相似度不低于 0.78 的语义单元聚成词簇。本项目的标签得到 434 个词簇。

## 处理后的目录

```
data/processed/
├── train.pt, val.pt
├── text_labels/            两个 CSV
├── text_assets_qwen3_8b/   sentence_embeddings.pt, word_embeddings.pt
└── token_bank_qwen3_8b/    embeddings.pt, map.json, info.json
```
