"""Model access, plus the config helpers shared by the other scripts.

The network itself (ModernTCN encoder + DETR-style transformer) is the official
BrainMosaic code. That repository has no licence, so its code is not copied
here: `python src/model.py --setup` clones it at a pinned commit into
third_party/ and applies the three small fixes listed in PATCHES.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_URL = "https://github.com/Erikaqvq/BrainMosaic_ICLR26.git"
UPSTREAM_COMMIT = "398ac25"

# (file, original text, replacement)
PATCHES = [
    # `nn` is used but never imported, so the module cannot be loaded.
    ("models/backbone.py", "import torch\nimport torch.nn.functional as F",
     "import torch\nimport torch.nn as nn\nimport torch.nn.functional as F"),
    # A float ffn ratio gives a float layer width, which nn.Conv1d rejects.
    ("models/ModernTCN.py", "d_ffn = dmodel * ffn_ratio", "d_ffn = int(dmodel * ffn_ratio)"),
    # evaluate() looks for criterion.weight_dict, which does not exist, so the
    # validation loss is always logged as 0. The losses are already weighted.
    ("engine.py", "metric_logger.update(loss=sum(loss_scaled.values()) if loss_scaled else 0.0,",
     "metric_logger.update(loss=sum(loss_dict_reduced.values()),"),
]


def add_common_args(parser):
    parser.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override config values, e.g. --set train.epochs=1")
    return parser


def load_config(path, overrides=()):
    """Read the YAML config, apply KEY=VALUE overrides and make paths absolute."""
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for item in overrides:
        key, value = item.split("=", 1)
        section, name = key.split(".", 1)
        if name not in cfg.get(section, {}):
            raise KeyError(f"Unknown config key: {key}")
        cfg[section][name] = yaml.safe_load(value)
    for section, name in [("paths", "upstream_dir"), ("paths", "raw_mat"),
                          ("data", "eeg_path"), ("data", "segmentation_path"),
                          ("data", "sent_emb_path"), ("data", "token_path"),
                          ("runtime", "output_dir")]:
        cfg[section][name] = (ROOT / cfg[section][name]).as_posix()
    return cfg


def write_upstream_config(cfg):
    """Write the sections upstream understands as the JSON file it expects."""
    out = Path(cfg["runtime"]["output_dir"]) / "upstream_config.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    sections = ("data", "runtime", "train", "model", "retrieval", "loss")
    out.write_text(json.dumps({s: cfg[s] for s in sections}, indent=2), encoding="utf-8")
    return out


def setup_upstream(target, source=UPSTREAM_URL):
    target = Path(target)
    if not target.exists():
        subprocess.run(["git", "clone", source, str(target)], check=True)
        subprocess.run(["git", "-C", str(target), "checkout", "--detach", UPSTREAM_COMMIT], check=True)
    for name, old, new in PATCHES:
        path = target / name
        text = path.read_text(encoding="utf-8")
        if new in text:
            continue
        if text.count(old) != 1:
            raise RuntimeError(f"Cannot patch {name}: unexpected upstream content")
        path.write_text(text.replace(old, new), encoding="utf-8")
    print(f"Upstream code ready: {target}")


def import_upstream(cfg):
    """Put the upstream checkout on sys.path and return its parsed arguments."""
    upstream = Path(cfg["paths"]["upstream_dir"])
    if not (upstream / "main.py").exists():
        raise FileNotFoundError("Upstream code missing. Run: python src/model.py --setup")
    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))
    from config_args import parse_args

    argv, sys.argv = sys.argv, ["main.py", "--config", str(write_upstream_config(cfg))]
    try:
        return parse_args()
    finally:
        sys.argv = argv


def load_datasets(cfg):
    args = import_upstream(cfg)
    from datasets import build_dataset, load_token_bank

    bank = load_token_bank(args.token_path, dim=args.hidden_dim, normalize=args.normalize_token_emb)
    train = build_dataset(split="train", args=args, token_bank=bank)
    val = build_dataset(split="val", args=args, token_bank=bank)
    return args, bank, train, val


def load_model(args, bank, checkpoint):
    import torch
    from models import build_model

    model, criterion, _ = build_model(args, bank)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    return model.eval(), criterion.matcher, state["epoch"]


if __name__ == "__main__":
    parser = add_common_args(argparse.ArgumentParser(description="Fetch and patch the upstream code"))
    parser.add_argument("--setup", action="store_true", required=True)
    parser.add_argument("--source", default=UPSTREAM_URL, help="git URL or local clone")
    a = parser.parse_args()
    setup_upstream(load_config(a.config, a.set)["paths"]["upstream_dir"], a.source)
