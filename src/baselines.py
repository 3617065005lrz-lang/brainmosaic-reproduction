"""Controls that show how much of UMA/MUS actually depends on the EEG.

constant_mean    every slot outputs the mean training unit; no EEG used
constant_top10   the 10 most frequent training clusters; no EEG used
zero_eeg         the trained model with an all-zero EEG input
shuffled_eeg     the trained model with EEG and sentences re-paired at random
shuffled_same_length  as above, but only among recordings of similar length

Recordings are zero-padded to one length, so the model can see how long a
sentence took to read. The last control keeps that cue and removes the rest.
"""
import argparse
from collections import Counter

import numpy as np
import torch

from evaluate import (add_eval_args, checkpoint_path, gold_units, match_one, predict,
                      save_metrics, score)
from model import load_config, load_datasets, load_model


def constant_slots(train, bank, n_slots):
    """Two fixed slot sets, both estimated on the training split only."""
    mean = torch.cat(gold_units(train)).mean(0, keepdim=True).repeat(n_slots, 1)
    counts = Counter(c for _, target in train for c in target["word_cluster_ids"])
    top = [c for c, _ in counts.most_common(n_slots)]
    # Slot 0 is rarely matched, so it gets the least frequent of the ten.
    return {"constant_mean": mean, "constant_top10": bank["emb"][top[-1:] + top[:-1]]}


def pair_table(matcher, out, golds, threshold):
    """Hits, cosine sum and match count for every (EEG i, sentence j) pair."""
    n = len(golds)
    return np.array([[match_one(matcher, out["pred_embeddings"][i], out["pred_logits"][i], golds[j], threshold)
                      for j in range(n)] for i in range(n)])


def permutation_test(table, total, groups, n_perm, seed):
    """Compare the true pairing with random re-pairings inside each group.

    The model treats sentences independently at test time, so permuting its
    outputs is the same as permuting the EEG inputs.
    """
    n = len(table)

    def summarise(order):
        hits, cos, matched = table[order, np.arange(n)].sum(0)
        return hits / total, cos / matched

    def shuffle():
        order = np.arange(n)
        for group in groups:
            order[group] = rng.permutation(group)
        return order

    rng = np.random.default_rng(seed)
    null = np.array([summarise(shuffle()) for _ in range(n_perm)])
    result = {}
    for k, name in enumerate(("UMA", "MUS")):
        real = summarise(np.arange(n))[k]
        low, high = np.percentile(null[:, k], [2.5, 97.5])
        result[name] = (null[:, k].mean(), low, high)
        # One-sided: how often does a random pairing do at least as well?
        result[f"{name}_p_value"] = (1 + (null[:, k] >= real - 1e-9).sum()) / (n_perm + 1)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = add_eval_args(parser).parse_args()
    cfg = load_config(a.config, a.set)
    ev = cfg["evaluation"]
    args, bank, train, val = load_datasets(cfg)
    model, matcher, _ = load_model(args, bank, checkpoint_path(cfg, a.checkpoint))
    golds, source = gold_units(val), "src/baselines.py"

    for name, slots in constant_slots(train, bank, args.num_queries).items():
        logits = torch.zeros(args.num_queries, 2)
        save_metrics(name, score(matcher, [slots] * len(golds), [logits] * len(golds), golds,
                                 ev["uma_threshold"]), source, a.metrics)

    zero = predict(model, val, args.device, zero_eeg=True)
    save_metrics("zero_eeg", score(matcher, zero["pred_embeddings"], zero["pred_logits"], golds,
                                   ev["uma_threshold"]), source, a.metrics)

    out = predict(model, val, args.device)
    table, total = pair_table(matcher, out, golds, ev["uma_threshold"]), sum(map(len, golds))
    # Recording length = last time step that is not padding.
    lengths = np.array([int(eeg.abs().sum(0).nonzero().max()) + 1 for eeg, _ in val])
    controls = {"shuffled_eeg": [np.arange(len(golds))],
                "shuffled_same_length": np.array_split(np.argsort(lengths), ev["length_groups"])}
    for name, groups in controls.items():
        save_metrics(name, permutation_test(table, total, groups, ev["n_permutations"], ev["permutation_seed"]),
                     f"{source}, {ev['n_permutations']} permutations", a.metrics)


if __name__ == "__main__":
    main()
