"""STEP 2 - Baseline models: empirical risk, test risk and the generalization gap.

Trains logistic regression and a linear SVM (C = 1) on 70% of the data and evaluates
on the held-out 30%, repeated over several random splits.
  empirical risk  = training 0-1 error
  test risk       = held-out 0-1 error (estimate of the true risk)
  generalization gap = test risk - empirical risk

Outputs: results/step2_baseline.csv, results/step2_baseline.md, figures/step2_baseline.png
Run:     python steps/step2_baseline_models.py [--synthetic] [--quick]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import prepare_split
from src.metrics import evaluate, model_row
from src.models import MODELS, make_model
from src.utils import COLORS, mean_std_table, save, setup, style, write_md


def main():
    args, cfg, X, y, res, fig = setup(__doc__)
    rows = []
    for seed in cfg["seeds"]:
        d = prepare_split(X, y, seed, "sex", cfg["test_size"])
        for name in MODELS:
            m = make_model(name, C=cfg["C"]).fit(d["Xtr"], d["ytr"])
            s_tr, s_te = m.decision_function(d["Xtr"]), m.decision_function(d["Xte"])
            r = evaluate(s_tr, d["ytr"], d["atr"], s_te, d["yte"], d["ate"])
            r.update(model_row(m, name, s_tr, d["ytr"], s_te, d["yte"], d["Xtr"]))
            r.update(seed=seed, model=name, train_acc=1 - r["train_err"], test_acc=1 - r["test_err"])
            rows.append(r)
        print(f"  seed {seed} done")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(res, "step2_baseline.csv"), index=False)

    cols = ["train_acc", "test_acc", "train_err", "test_err", "gen_gap", "surrogate_gap", "w_norm"]
    body = ("Mean ± std over seeds " + str(cfg["seeds"]) + ".\n\n" + mean_std_table(df, ["model"], cols) +
            "\n`gen_gap` = test error − training error. `surrogate_gap` is the same gap for the training "
            "loss (logistic loss for LR, hinge loss for the SVM). A small gap means the empirical risk is a "
            "good estimate of the true risk.\n")
    write_md(os.path.join(res, "step2_baseline.md"), "Step 2 - Baseline models", body, args.synthetic)

    g = df.groupby("model")[["train_err", "test_err"]].agg(["mean", "std"])
    f, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(g))
    for k, (col, lab) in enumerate([("train_err", "training error (empirical risk)"), ("test_err", "test error")]):
        ax.bar(x + (k - 0.5) * 0.35, g[(col, "mean")], 0.35, yerr=g[(col, "std")],
               color=[COLORS[m] for m in g.index], alpha=0.55 if k == 0 else 1.0, label=lab, capsize=3)
    ax.set_xticks(x, g.index)
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=8)
    ax.set_ylim(0, None)
    style(ax, "Baseline: training vs. test error", "", "0-1 error")
    save(f, os.path.join(fig, "step2_baseline.png"))
    print(mean_std_table(df, ["model"], cols))


if __name__ == "__main__":
    main()
