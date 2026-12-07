"""STEP 4 - Apply fairness-aware methods and compare BEFORE vs. AFTER.

Methods (all compared with the same splits):
  baseline        no fairness intervention                                 (before)
  unaware         drop the sensitive column ("fairness through unawareness")
  reweighing      pre-processing: reweight training examples (Kamiran & Calders, 2012)
  fair-reg        in-processing: ERM + mu * Cov(a, score)^2 (Zafar et al., 2017 style);
                  mu = smallest value with TRAINING demographic-parity difference <= 0.05
  postproc-DP     post-processing: per-group thresholds equalizing selection rates on train
  postproc-EOpp   post-processing: per-group thresholds equalizing TPR on train (Hardt et al., 2016)

For each we report accuracy, the generalization gap, fairness on the test set, and whether
fairness achieved on the training set holds on unseen data (dp_gen_gap).

Outputs: results/step4_mitigation.csv, results/step4_mitigation.md, figures/step4_before_after.png
Run:     python steps/step4_fairness_mitigation.py [--synthetic] [--quick]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import SENSITIVE, prepare_split
from src.metrics import evaluate, model_row
from src.models import MODELS, SURROGATE, choose_mu, group_thresholds, make_model, reweighing_weights
from src.utils import COLORS, mean_std_table, save, setup, style, write_md

METHODS = ["baseline", "unaware", "reweighing", "fair-reg", "postproc-DP", "postproc-EOpp"]
MARK = dict(zip(METHODS, ["o", "v", "s", "D", "^", "P"]))


def main():
    args, cfg, X, y, res, fig = setup(__doc__)
    rows = []
    for attr in SENSITIVE:
        for seed in cfg["seeds"]:
            d = prepare_split(X, y, seed, attr, cfg["test_size"])
            du = prepare_split(X, y, seed, attr, cfg["test_size"], drop_sensitive=True)
            Xtr, Xte, ytr, yte, atr, ate = d["Xtr"], d["Xte"], d["ytr"], d["yte"], d["atr"], d["ate"]
            sw = reweighing_weights(ytr, atr)
            for name in MODELS:
                def add(method, model, s_tr, s_te, th=0.0, Xfit=Xtr, extra=None):
                    r = evaluate(s_tr, ytr, atr, s_te, yte, ate, th)
                    r.update(model_row(model, name, s_tr, ytr, s_te, yte, Xfit))
                    r.update(seed=seed, attr=attr, model=name, method=method, test_acc=1 - r["test_err"])
                    r.update(extra or {})
                    rows.append(r)

                base = make_model(name, C=cfg["C"]).fit(Xtr, ytr)
                s_tr, s_te = base.decision_function(Xtr), base.decision_function(Xte)
                add("baseline", base, s_tr, s_te)
                add("postproc-DP", base, s_tr, s_te, group_thresholds(s_tr, ytr, atr, "dp"))
                add("postproc-EOpp", base, s_tr, s_te, group_thresholds(s_tr, ytr, atr, "eopp"))

                un = make_model(name, C=cfg["C"]).fit(du["Xtr"], ytr)
                add("unaware", un, un.decision_function(du["Xtr"]), un.decision_function(du["Xte"]), Xfit=du["Xtr"])

                rw = make_model(name, C=cfg["C"]).fit(Xtr, ytr, sample_weight=sw)
                add("reweighing", rw, rw.decision_function(Xtr), rw.decision_function(Xte))

                mu, fm = choose_mu(Xtr, ytr, atr, SURROGATE[name], cfg["C"], cfg["mu_grid"], cfg["dp_target"])
                add("fair-reg", fm, fm.decision_function(Xtr), fm.decision_function(Xte), extra={"mu": mu})
            print(f"  {attr} seed {seed} done")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(res, "step4_mitigation.csv"), index=False)

    cols = ["test_acc", "train_err", "test_err", "gen_gap", "test_dp_diff", "test_di_ratio",
            "test_eo_diff", "train_dp_diff", "dp_gen_gap"]
    body = ""
    for attr in SENSITIVE:
        body += f"## Sensitive attribute: {attr}\n\n" + mean_std_table(df[df.attr == attr], ["model", "method"], cols, 3) + "\n"
    body += ("Read each row against `baseline` (before). Did unfairness (`test_dp_diff`, `test_eo_diff`) go down? "
             "What did it cost in `test_acc`? Did `gen_gap` change? `dp_gen_gap` > 0 means the fairness "
             "reached on the training set was partly lost on unseen data.\n")
    write_md(os.path.join(res, "step4_mitigation.md"), "Step 4 - Before vs. after fairness methods", body, args.synthetic)

    m = df[df.attr == "sex"].groupby(["model", "method"]).mean(numeric_only=True).reset_index()
    f, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for _, r in m.iterrows():
        axes[0].scatter(r.test_dp_diff, r.test_acc, color=COLORS[r.model], marker=MARK[r.method],
                        s=60, edgecolor="k", linewidth=0.5)
    handles = [plt.Line2D([], [], marker=v, ls="", color="grey", markeredgecolor="k", label=k) for k, v in MARK.items()]
    handles += [plt.Line2D([], [], marker="o", ls="", color=COLORS[k], label=k) for k in MODELS]
    axes[0].legend(handles=handles, fontsize=8, frameon=False)
    style(axes[0], "Accuracy vs. unfairness (sex, test set)", "demographic parity difference (lower = fairer)", "test accuracy")
    x = np.arange(len(METHODS))
    for k, name in enumerate(MODELS):
        d = m[m.model == name].set_index("method").reindex(METHODS)
        axes[1].bar(x + (k - 0.5) * 0.38, d.gen_gap, 0.38, color=COLORS[name], label=name)
        axes[2].bar(x + (k - 0.5) * 0.38, d.test_dp_diff, 0.38, color=COLORS[name], label=f"{name} test")
        axes[2].scatter(x + (k - 0.5) * 0.38, d.train_dp_diff, color="k", marker="_", s=200, zorder=3)
    for ax in axes[1:]:
        ax.set_xticks(x, METHODS, rotation=25, fontsize=8)
        ax.legend(frameon=False, fontsize=8)
    style(axes[1], "Generalization gap by method", "", "test − train 0-1 error")
    style(axes[2], "Demographic parity: test (bars) vs. train (—)", "", "DP difference")
    save(f, os.path.join(fig, "step4_before_after.png"))
    print(body[:2500])


if __name__ == "__main__":
    main()
