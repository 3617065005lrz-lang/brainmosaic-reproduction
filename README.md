# Reproducing BrainMosaic on ZuCo: a constant output beats the trained model

I ran the official code of [BrainMosaic](https://arxiv.org/abs/2601.20447) (ICLR 2026), which decodes sentence meaning from EEG, on one ZuCo 1.0 subject. My score looked as good as the paper's. Then I found that a baseline that never sees the EEG scores higher.

## What I reproduced

The model predicts a set of "semantic units" (word-meaning vectors) for each sentence. The main metric, UMA, is the share of true units matched by a prediction with cosine similarity above 0.82, the threshold in the official code.

I trained on subject ZAB (sentiment reading task): 313 training and 79 validation sentences, split at random. The paper's text labels are not public, so I built my own and embedded them with Qwen3-Embedding-8B.

## First result

The best validation UMA was **0.7631**, against **0.7506 ± 0.0248** in the paper. Two retrainings with the same seed reached 0.7604 and 0.7645.

These are best-epoch scores, chosen on the same validation set they are reported on, so they are optimistic.

![Training curves](results/figures/loss_curves.png)

## Why I became suspicious

My score was slightly higher than the paper's, which made me doubt it. The predictions also barely changed between sentences. Only 30 of my 434 word clusters were ever predicted, and 7 of them appeared for all 79 sentences. The model might be giving nearly the same answer whatever the EEG. I tested this in two ways:

1. **Constant output:** predict the average training-set unit for every sentence, without using EEG.
2. **Shuffled EEG:** pair each sentence with another sentence's EEG, 10,000 times.

## What I found

| Condition | Uses EEG | UMA |
|---|---|---:|
| Constant output | No | **0.7752** |
| Trained model* | Yes | 0.7618 |
| EEG shuffled among recordings of similar length | Mismatched | 0.7608 |
| EEG shuffled among all sentences | Mismatched | 0.7565 |

*The saved checkpoint, re-evaluated. It differs from 0.7631 by one unit out of 743.

![UMA comparison](results/figures/uma_comparison.png)

The all-zero bar is an input the model never saw in training. Its score was unstable across runs (0.40 and 0.66), so I draw no conclusion from it.

**The constant output beats all three training runs.** It also wins at the paper's stated threshold of 0.80 (0.7873 vs 0.7752).

The correct EEG pairing is slightly better than a random one (p = 0.03; p = 0.0003 for the second retrained model). When I shuffle only among recordings of similar length, the advantage shrinks and is no longer significant (p = 0.45 and p = 0.07). Much of it may therefore reflect reading time rather than meaning, although a small EEG effect cannot be ruled out.

The constant output does well because many common units lie close to the average: 167 of the 434 clusters are within the 0.82 threshold of it.

## Conclusion

In my setup, a high UMA is not evidence that meaning was decoded from EEG. UMA should be reported next to constant-output and shuffled-EEG baselines.

This does **not** show that the paper's result is wrong. The paper reports a similar baseline, the most frequent units, at only 0.1559 on this dataset; mine scores 0.7456. My labels and embeddings probably make the metric much easier.

## Limitations

- One subject and one random seed. The paper averages over subjects.
- No separate test set.
- My labels, embedding model and clustering threshold differ from the paper's, so 0.7631 and 0.7506 are not directly comparable.
- I tested the full script with existing text embeddings. The embedding step itself was not re-run.

## Running it

Requires Python 3.11 and an NVIDIA GPU (I used an RTX 4060, 8 GB).

```bash
pip install -r requirements.txt
bash scripts/run_all.sh
```

Prepare the data first: see [data/README.md](data/README.md). ZuCo data and my labels are not included, so you will need your own labels and your numbers will differ. The main results are in [results/metrics.csv](results/metrics.csv).

The official code has no licence, so it is downloaded at setup rather than copied here. My fixes are listed in [UPSTREAM_CHANGES.md](UPSTREAM_CHANGES.md). My own code is under the [MIT License](LICENSE).
