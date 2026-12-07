"""Command-line options, output folders, plotting style and markdown tables shared by the steps."""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import get_config
from .data import load_adult

COLORS = {"LR": "#2a6fdb", "LinSVM": "#e0632b", "RBF-SVM": "#2a9d55",
          "priv": "#2a6fdb", "prot": "#c2185b"}


def parse_args(description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--data-dir", default="data", help="folder with adult.data/adult.test or adult.csv")
    ap.add_argument("--synthetic", action="store_true", help="fake data, only to test that the code runs")
    ap.add_argument("--quick", action="store_true", help="fewer seeds and smaller sweeps")
    ap.add_argument("--out", default=".", help="where results/ and figures/ are written")
    return ap.parse_args()


def setup(description):
    args = parse_args(description)
    cfg = get_config(args.quick)
    X, y = load_adult(args.data_dir, args.synthetic)
    res, fig = os.path.join(args.out, "results"), os.path.join(args.out, "figures")
    os.makedirs(res, exist_ok=True)
    os.makedirs(fig, exist_ok=True)
    return args, cfg, X, y, res, fig


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def md_table(df, cols, digits=4):
    """Markdown table (no extra dependency)."""
    out = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for _, r in df.iterrows():
        cells = [f"{r[c]:.{digits}f}" if isinstance(r[c], (float, np.floating)) else str(r[c]) for c in cols]
        out += "| " + " | ".join(cells) + " |\n"
    return out


def mean_std_table(df, keys, cols, digits=4):
    """Markdown table of mean ± std over seeds."""
    g = df.groupby(keys, sort=False)[cols].agg(["mean", "std"])
    rows = []
    for idx, r in g.iterrows():
        idx = idx if isinstance(idx, tuple) else (idx,)
        rows.append(list(idx) + [f"{r[(c, 'mean')]:.{digits}f} ± {0 if np.isnan(r[(c, 'std')]) else r[(c, 'std')]:.{digits}f}" for c in cols])
    out = "| " + " | ".join(list(keys) + cols) + " |\n|" + "---|" * (len(keys) + len(cols)) + "\n"
    for row in rows:
        out += "| " + " | ".join(map(str, row)) + " |\n"
    return out


def write_md(path, title, body, synthetic):
    with open(path, "w") as f:
        f.write(f"# {title}\n\n")
        if synthetic:
            f.write("> **Synthetic data: pipeline test only. Do not report these numbers.**\n\n")
        f.write(body)
