# Data

This repository contains no data. You need to prepare the two parts below yourself.

## 1. Raw EEG

- Dataset: ZuCo 1.0, Task 1 (SR, normal reading of movie-review sentences), available from [OSF](https://osf.io/q3zws/). Read its licence terms before use.
- Only one file is used: `resultsZAB_SR.mat` for subject ZAB (about 846 MB).
- Save it as `data/raw/resultsZAB_SR.mat`.

Then run `python src/preprocess.py --step eeg`, which:

1. Reads `rawData` (105 channels) for each sentence.
2. Drops the 8 sentences without EEG (zero-based indices 27, 69, 172, 182, 204, 205, 250 and 349), leaving 392.
3. Zero-pads each recording on the right to the longest length, 5969 time points. No filtering, normalisation or other processing is applied.
4. Splits the sentences at random (seed 42) into 313 for training and 79 for validation, and writes them to `data/processed/`.

## 2. Text labels

The paper does not publish its full text-labelling procedure, so I made substitute labels. I extracted content words with spaCy, generated definitions and sentence attributes with a local Qwen3-8B, then cleaned the results with rules and reviewed them. This included manual corrections, so **it cannot be repeated with one command, and the label files are not included in this repository**.

Two CSV files are needed in `data/processed/text_labels/`:

| File | Required columns |
|---|---|
| `segmentation_final.csv` | `sentence`; `words1`, `words2`, ... (one semantic unit per column); `sentence_mode`; `subjectivity`; `semantic_focus` |
| `semantic_explanations_reviewed.csv` | `key` (semantic unit); `explanation` (English definition) |

- `sentence` must match the sentence in the EEG file exactly.
- `sentence_mode` is one of `statement`, `question`, `negative`, `imperative`.
- `subjectivity` is one of `objective`, `subjective`.
- `semantic_focus` is one of `I/we`, `you`, `others`, `thing`, `event`.

Then run `python src/preprocess.py --step text`. It computes embeddings with Qwen3-Embedding-8B (keeping the first 256 dimensions) and groups semantic units with a similarity of at least 0.78 into clusters. My labels give 434 clusters.

## Layout after processing

```
data/processed/
├── train.pt, val.pt
├── text_labels/            the two CSV files
├── text_assets_qwen3_8b/   sentence_embeddings.pt, word_embeddings.pt
└── token_bank_qwen3_8b/    embeddings.pt, map.json, info.json
```
