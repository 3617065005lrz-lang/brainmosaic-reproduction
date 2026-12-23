"""Score a checkpoint on the validation set: UMA, MUS and attribute accuracy.

UMA = matched units with cosine > threshold / all gold units.
MUS = mean cosine of the matched units.
Matching uses the upstream Hungarian matcher, including its rule that slot 0
(the sentence slot) is only used when every other slot is taken.
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from model import ROOT, add_common_args, load_config, load_datasets, load_model

ATTRIBUTES = ("sentence_mode", "subjectivity", "semantic_focus")
FIELDS = ["experiment", "metric", "value", "ci_low", "ci_high", "source"]


@torch.no_grad()
def predict(model, dataset, device, batch_size=16, zero_eeg=False):
    """Run the model and return its outputs for the whole split, on the CPU."""
    from util.misc import NestedTensor

    chunks = []
    for start in range(0, len(dataset), batch_size):
        eeg = torch.stack([dataset[i][0] for i in range(start, min(start + batch_size, len(dataset)))])
        if zero_eeg:
            eeg = torch.zeros_like(eeg)
        chunks.append({k: v.cpu() for k, v in model(NestedTensor(eeg.to(device), None)).items()})
    return {k: torch.cat([c[k] for c in chunks]) for k in chunks[0]}


def match_one(matcher, embeddings, logits, gold, threshold):
    """Match one set of slots to one sentence. Returns (hits, cosine sum, matched)."""
    out = {"pred_embeddings": embeddings[None], "pred_logits": logits[None]}
    (slots, units), = matcher(out, None, [{"word_embeddings": gold}])
    cos = F.cosine_similarity(embeddings[slots], gold[units], dim=-1)
    return (cos > threshold).sum().item(), cos.sum().item(), len(cos)


def score(matcher, embeddings, logits, golds, threshold):
    stats = [match_one(matcher, e, l, g, threshold) for e, l, g in zip(embeddings, logits, golds)]
    hits, cos, matched = map(sum, zip(*stats))
    return {"UMA": hits / sum(len(g) for g in golds), "MUS": cos / matched}


def gold_units(dataset):
    return [target["word_embeddings"] for _, target in dataset]


def save_metrics(experiment, metrics, source, path=ROOT / "results/metrics.csv"):
    """Replace the rows of one experiment. A value is a number or (value, low, high)."""
    path, rows = Path(path), []
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["experiment"] != experiment]
    for name, value in metrics.items():
        cells = [f"{v:.4f}" for v in (value if isinstance(value, tuple) else (value,))]
        rows.append(dict(zip(FIELDS, [experiment, name, *(cells + ["", ""])[:3], source])))
        print(f"{experiment:22s} {name:28s} {' '.join(cells)}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def add_eval_args(parser):
    add_common_args(parser)
    parser.add_argument("--checkpoint", help="default: best checkpoint in runtime.output_dir")
    parser.add_argument("--metrics", default=str(ROOT / "results/metrics.csv"))
    return parser


def checkpoint_path(cfg, given):
    return given or Path(cfg["runtime"]["output_dir"]) / "eval_embeddings/best_by_matching_acc.pth"


def main():
    a = add_eval_args(argparse.ArgumentParser(description=__doc__)).parse_args()
    cfg = load_config(a.config, a.set)
    args, bank, train, val = load_datasets(cfg)
    model, matcher, epoch = load_model(args, bank, checkpoint_path(cfg, a.checkpoint))
    out = predict(model, val, args.device)
    golds = gold_units(val)

    metrics = score(matcher, out["pred_embeddings"], out["pred_logits"], golds,
                    cfg["evaluation"]["uma_threshold"])
    metrics["UMA_ceiling"] = (sum(min(len(g), args.num_queries) for g in golds)
                              / sum(len(g) for g in golds))
    for name in ATTRIBUTES:
        truth = torch.tensor([t[name] for _, t in val])
        metrics[f"{name}_acc"] = (out[name].argmax(-1) == truth).float().mean().item()
        # Majority class is chosen on the training split.
        majority = Counter(t[name] for _, t in train).most_common(1)[0][0]
        metrics[f"{name}_majority_acc"] = (truth == majority).float().mean().item()
    save_metrics("model", metrics, f"src/evaluate.py, checkpoint epoch {epoch}", a.metrics)


if __name__ == "__main__":
    main()
