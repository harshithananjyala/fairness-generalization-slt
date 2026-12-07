"""STEP 3 - Fairness audit of the baseline models.

Do the baseline predictions differ across groups? For sex (Female vs. Male) and race
(Non-white vs. White) we report, on the TEST set:
  selection rate  P(yhat = 1 | group)
  TPR / FPR per group, error per group
  demographic parity difference |sel_priv - sel_prot|
  disparate impact ratio        min(sel) / max(sel)     (the "80% rule" flags < 0.8)
  equalized odds difference     max(|dTPR|, |dFPR|)

Outputs: results/step3_audit.csv, results/step3_audit.md, figures/step3_group_rates.png
Run:     python steps/step3_fairness_audit.py [--synthetic] [--quick]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import SENSITIVE, prepare_split
from src.metrics import evaluate
from src.models import MODELS, make_model
from src.utils import COLORS, mean_std_table, save, setup, style, write_md


def main():
    args, cfg, X, y, res, fig = setup(__doc__)
    rows = []
    for attr in SENSITIVE:
        for seed in cfg["seeds"]:
            d = prepare_split(X, y, seed, attr, cfg["test_size"])
            for name in MODELS:
                m = make_model(name, C=cfg["C"]).fit(d["Xtr"], d["ytr"])
                r = evaluate(m.decision_function(d["Xtr"]), d["ytr"], d["atr"],
                             m.decision_function(d["Xte"]), d["yte"], d["ate"])
                r.update(seed=seed, attr=attr, model=name)
                rows.append(r)
        print(f"  {attr} done")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(res, "step3_audit.csv"), index=False)

    cols = ["test_sel_priv", "test_sel_prot", "test_tpr_priv", "test_tpr_prot", "test_fpr_priv",
            "test_fpr_prot", "test_err_priv", "test_err_prot", "test_dp_diff", "test_di_ratio", "test_eo_diff"]
    body = ""
    for attr, (_, _, names) in SENSITIVE.items():
        body += (f"## {attr}: privileged = {names[0]}, protected = {names[1]}\n\n"
                 + mean_std_table(df[df.attr == attr], ["model"], cols, digits=3) + "\n")
    body += ("A disparate-impact ratio below 0.8 fails the common \"80% rule\". Differences in TPR/FPR mean "
             "the model makes different kinds of mistakes for each group.\n")
    write_md(os.path.join(res, "step3_audit.md"), "Step 3 - Fairness audit of the baseline", body, args.synthetic)

    f, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, attr in zip(axes, SENSITIVE):
        names = SENSITIVE[attr][2]
        g = df[df.attr == attr].groupby("model").mean(numeric_only=True)
        labels, pv, pt = [], [], []
        for mname in MODELS:
            for metric in ("sel", "tpr", "fpr"):
                labels.append(f"{mname}\n{metric.upper()}")
                pv.append(g.loc[mname, f"test_{metric}_priv"])
                pt.append(g.loc[mname, f"test_{metric}_prot"])
        x = np.arange(len(labels))
        ax.bar(x - 0.2, pv, 0.4, color=COLORS["priv"], label=names[0])
        ax.bar(x + 0.2, pt, 0.4, color=COLORS["prot"], label=names[1])
        ax.set_xticks(x, labels, fontsize=8)
        ax.legend(frameon=False)
        style(ax, f"Baseline rates by {attr} (test set)", "", "rate")
    save(f, os.path.join(fig, "step3_group_rates.png"))
    print(body[:2000])


if __name__ == "__main__":
    main()
