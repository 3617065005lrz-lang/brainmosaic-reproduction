"""ZuCo .mat -> train/val EEG tensors, then text embeddings and the token bank.

  python src/preprocess.py --step eeg    # raw .mat  -> train.pt, val.pt
  python src/preprocess.py --step text   # label CSVs -> embeddings, token bank

The text step needs the label CSVs described in data/README.md.
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

from model import add_common_args, load_config


def split_positions(n, val_ratio, seed):
    """Random sentence split. Returns sorted (train, val) positions."""
    order = np.random.default_rng(seed).permutation(n)
    n_val = math.ceil(n * val_ratio)
    return sorted(order[n_val:].tolist()), sorted(order[:n_val].tolist())


def convert_eeg(cfg):
    import scipy.io
    import torch

    p, out = cfg["preprocess"], Path(cfg["data"]["eeg_path"])
    channels = cfg["data"]["in_channels"]
    mat = scipy.io.loadmat(cfg["paths"]["raw_mat"], squeeze_me=True, struct_as_record=False,
                           variable_names=["sentenceData"])
    valid, excluded = [], []
    for i, rec in enumerate(mat["sentenceData"]):
        eeg = getattr(rec, p["raw_field"])
        # Sentences without a recording hold a scalar NaN instead of a matrix.
        ok = isinstance(eeg, np.ndarray) and eeg.ndim == 2 and eeg.shape[0] == channels
        (valid if ok else excluded).append(i)
        if ok:
            valid[-1] = (i, str(rec.content).strip(), eeg.astype(np.float32))

    length = max(eeg.shape[1] for _, _, eeg in valid)
    records = []
    for i, sentence, eeg in valid:
        padded = np.zeros((channels, length), dtype=np.float32)
        padded[:, :eeg.shape[1]] = eeg  # right zero-padding
        records.append({"eeg": torch.from_numpy(padded), "sentence": sentence,
                        "source_index": i, "original_length": eeg.shape[1]})

    train, val = split_positions(len(records), p["val_ratio"], p["split_seed"])
    out.mkdir(parents=True, exist_ok=True)
    torch.save([records[i] for i in train], out / "train.pt")
    torch.save([records[i] for i in val], out / "val.pt")
    print(f"valid={len(records)} excluded={excluded} length={length} train={len(train)} val={len(val)}")


def build_text_assets(cfg):
    """Run the upstream embedding and clustering scripts with our settings."""
    p, data = cfg["preprocess"], cfg["data"]
    labels = Path(data["segmentation_path"]).parent
    assets = Path(data["sent_emb_path"]).parent
    assets.mkdir(parents=True, exist_ok=True)
    jobs = {
        "gen_embedding.py": {
            "model": {"name_or_path": p["embedding_model"]},
            "runtime": {"device": cfg["runtime"]["device"], "batch_size": p["embedding_batch_size"],
                        "max_length": p["embedding_max_length"], "truncate_dim": p["truncate_dim"]},
            "inputs": {"sentences_file": data["segmentation_path"], "sentence_col": "sentence",
                       "tokens_file": (labels / "semantic_explanations_reviewed.csv").as_posix(),
                       "token_key_col": "key", "token_explanation_col": "explanation",
                       "use_expansion_text": True},
            "output_dir": assets.as_posix()},
        "emb_preprocessing.py": {
            "input": {"word_embeddings_pt": (assets / "word_embeddings.pt").as_posix()},
            "output": {"token_bank_dir": data["token_path"]},
            "truncate_dim": p["truncate_dim"],
            "cluster_sim_threshold": p["cluster_sim_threshold"]},
    }
    for script, job in jobs.items():
        job_file = assets / f"{Path(script).stem}.json"
        job_file.write_text(json.dumps(job, indent=2), encoding="utf-8")
        subprocess.run([sys.executable, f"labels/{script}", "--config", str(job_file)],
                       cwd=cfg["paths"]["upstream_dir"], check=True)


if __name__ == "__main__":
    parser = add_common_args(argparse.ArgumentParser(description=__doc__,
                             formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--step", choices=["eeg", "text", "all"], default="all")
    a = parser.parse_args()
    config = load_config(a.config, a.set)
    if a.step in ("eeg", "all"):
        convert_eeg(config)
    if a.step in ("text", "all"):
        build_text_assets(config)
