"""Train the semantic retriever with the upstream training loop."""
import argparse
import subprocess
import sys

from model import add_common_args, load_config, write_upstream_config

if __name__ == "__main__":
    a = add_common_args(argparse.ArgumentParser(description=__doc__)).parse_args()
    cfg = load_config(a.config, a.set)
    subprocess.run([sys.executable, "main.py", "--config", str(write_upstream_config(cfg))],
                   cwd=cfg["paths"]["upstream_dir"], check=True)
