"""Draw results/figures/ from results/metrics.csv and results/epoch_history.csv.

With --history, first refresh epoch_history.csv from a training run's JSON log.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
BLUE, ORANGE, GRAY, INK, MUTED, GRID = "#257de0", "#f47230", "#b4b4b4", "#191919", "#666666", "#e7e7e7"
LABELS = {
    "constant_mean": "Constant: mean training unit (no EEG)",
    "model": "Trained model, real EEG",
    "shuffled_same_length": "EEG shuffled within similar length",
    "shuffled_eeg": "EEG shuffled across all sentences",
    "constant_top10": "Constant: 10 most frequent clusters (no EEG)",
    "zero_eeg": "Trained model, all-zero EEG",
}
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 11})


def convert_history(source):
    rows = [{"epoch": r["epoch"], "train_loss": r["train"]["loss"], "val_loss": r["val"]["loss"],
             "val_UMA": r["val"]["matching_accuracy"], "val_MUS": r["val"]["mean_cosine"]}
            for r in json.loads(Path(source).read_text(encoding="utf-8"))]
    pd.DataFrame(rows).round(4).to_csv(RESULTS / "epoch_history.csv", index=False, lineterminator="\n")


def plot_uma(metrics):
    uma = metrics[metrics.metric == "UMA"].set_index("experiment").loc[list(LABELS)]
    uma = uma.sort_values("value")
    ceiling = metrics[metrics.metric == "UMA_ceiling"].value.iloc[0]
    fig, ax = plt.subplots(figsize=(8.5, 3.8), layout="constrained")
    ax.barh([LABELS[e] for e in uma.index], uma.value, height=0.55,
            color=[BLUE if e == "model" else GRAY for e in uma.index])
    for y, row in enumerate(uma.itertuples()):
        if pd.notna(row.ci_low):
            ax.plot([row.ci_low, row.ci_high], [y, y], color=INK, lw=1.5)
        ax.text(ceiling + 0.015, y, f"{row.value:.3f}", va="center", color=INK)
    ax.axvline(ceiling, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.text(ceiling - 0.008, len(uma) - 0.45, f"10-slot ceiling {ceiling:.3f}", ha="right", color=MUTED, fontsize=9)
    ax.set(xlim=(0, 0.92), ylim=(-0.5, len(uma) - 0.1), xlabel="UMA (black line: 95% range of random pairings)")
    ax.set_title("The trained model scores no higher than a constant output", pad=10)
    ax.tick_params(length=0)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.spines["bottom"].set_visible(False)
    fig.savefig(RESULTS / "figures/uma_comparison.png", dpi=160)


def plot_curves(history, metrics):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 3.6), layout="constrained")
    left.plot(history.epoch, history.train_loss, color=BLUE, lw=2, label="Training")
    left.plot(history.epoch, history.val_loss, color=ORANGE, lw=2, label="Validation")
    left.legend(frameon=False)
    left.set(xlabel="Epoch", ylabel="Total loss")
    left.set_title("Loss")
    constant = metrics[(metrics.experiment == "constant_mean") & (metrics.metric == "UMA")].value.iloc[0]
    right.plot(history.epoch, history.val_UMA, color=BLUE, lw=2)
    right.axhline(constant, color=MUTED, lw=1, ls=(0, (4, 3)))
    right.text(history.epoch.max(), constant + 0.015, f"Constant output, no EEG: {constant:.3f}",
               ha="right", color=MUTED, fontsize=9)
    best = history.loc[history.val_UMA.idxmax()]
    right.plot(best.epoch, best.val_UMA, "o", color=BLUE, ms=8, mec="white", mew=2)
    right.annotate(f"Best: epoch {best.epoch:.0f}, {best.val_UMA:.3f}", (best.epoch, best.val_UMA),
                   xytext=(0, -26), textcoords="offset points", color=INK, fontsize=9)
    right.set(xlabel="Epoch", ylabel="Validation UMA", ylim=(0, 0.9))
    right.set_title("Validation UMA")
    for ax in (left, right):
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(length=0)
    fig.savefig(RESULTS / "figures/loss_curves.png", dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", help="epoch_history.json from a training run")
    a = parser.parse_args()
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    if a.history:
        convert_history(a.history)
    table = pd.read_csv(RESULTS / "metrics.csv")
    plot_uma(table)
    plot_curves(pd.read_csv(RESULTS / "epoch_history.csv"), table)
