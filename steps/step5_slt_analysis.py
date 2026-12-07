"""STEP 5 - Statistical learning theory analysis.

5a  Model complexity: sweep C (linear models) and gamma (RBF-SVM). Track empirical risk,
    test risk, the generalization gap, ||w|| and the Rademacher term 2||w||sqrt(E||x||^2)/sqrt(n).
5b  Sample size: learning curves of the gap vs. n, overall and per group, against c/sqrt(n).
    Smaller groups (e.g. Female, Non-white) have fewer samples -> larger per-group gap.
5c  Fairness vs. complexity: sweep the fairness penalty mu. A fairness constraint restricts the
    hypothesis class: accuracy may drop (approximation error up) while ||w||, the Rademacher term
    and the gap may shrink (estimation error down). Also: does train-set fairness hold on test data?

Outputs: results/step5_*.csv, results/step5_slt.md, figures/step5_*.png
Run:     python steps/step5_slt_analysis.py [--synthetic] [--quick]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import prepare_split
from src.metrics import evaluate, model_row, rademacher_term
from src.models import MODELS, SURROGATE, FairLinear, make_model
from src.utils import COLORS, md_table, save, setup, style, write_md


def complexity(X, y, cfg):
    rows = []
    for seed in cfg["sweep_seeds"]:
        d = prepare_split(X, y, seed, "sex", cfg["test_size"])
        for name in MODELS:
            for C in cfg["C_grid"]:
                m = make_model(name, C=C).fit(d["Xtr"], d["ytr"])
                s_tr, s_te = m.decision_function(d["Xtr"]), m.decision_function(d["Xte"])
                r = evaluate(s_tr, d["ytr"], d["atr"], s_te, d["yte"], d["ate"])
                r.update(model_row(m, name, s_tr, d["ytr"], s_te, d["yte"], d["Xtr"]))
                r.update(seed=seed, model=name, C=C)
                rows.append(r)
        idx = np.random.default_rng(seed).choice(len(d["ytr"]), min(cfg["rbf_n"], len(d["ytr"])), replace=False)
        for gm in cfg["gamma_grid"]:
            m = make_model("RBF-SVM", C=1.0, gamma=gm).fit(d["Xtr"][idx], d["ytr"][idx])
            r = evaluate(m.decision_function(d["Xtr"][idx]), d["ytr"][idx], d["atr"][idx],
                         m.decision_function(d["Xte"]), d["yte"], d["ate"])
            r.update(seed=seed, model="RBF-SVM", gamma=gm, n_sv=int(m.n_support_.sum()))
            rows.append(r)
        print(f"  5a seed {seed} done")
    return pd.DataFrame(rows)


def learning_curve(X, y, cfg):
    rows = []
    for seed in cfg["sweep_seeds"]:
        d = prepare_split(X, y, seed, "sex", cfg["test_size"])
        perm = np.random.default_rng(seed).permutation(len(d["ytr"]))
        for n in cfg["n_grid"]:
            if n > len(d["ytr"]):
                continue
            i = perm[:n]
            m = make_model("LR", C=cfg["C"]).fit(d["Xtr"][i], d["ytr"][i])
            r = evaluate(m.decision_function(d["Xtr"][i]), d["ytr"][i], d["atr"][i],
                         m.decision_function(d["Xte"]), d["yte"], d["ate"])
            r.update(seed=seed, n=n, n_priv=int((d["atr"][i] == 0).sum()), n_prot=int((d["atr"][i] == 1).sum()))
            rows.append(r)
        print(f"  5b seed {seed} done")
    return pd.DataFrame(rows)


def fairness_sweep(X, y, cfg):
    rows = []
    for seed in cfg["sweep_seeds"]:
        d = prepare_split(X, y, seed, "sex", cfg["test_size"])
        for name in MODELS:
            for mu in cfg["mu_sweep"]:
                m = FairLinear(SURROGATE[name], C=cfg["C"], mu=mu).fit(d["Xtr"], d["ytr"], d["atr"])
                r = evaluate(m.decision_function(d["Xtr"]), d["ytr"], d["atr"],
                             m.decision_function(d["Xte"]), d["yte"], d["ate"])
                r.update(seed=seed, model=name, mu=mu, w_norm=np.linalg.norm(m.coef_),
                         rademacher_term=rademacher_term(m.coef_, d["Xtr"]))
                rows.append(r)
        print(f"  5c seed {seed} done")
    return pd.DataFrame(rows)


def main():
    args, cfg, X, y, res, fig = setup(__doc__)
    comp, lc, fs = complexity(X, y, cfg), learning_curve(X, y, cfg), fairness_sweep(X, y, cfg)
    comp.to_csv(os.path.join(res, "step5_complexity.csv"), index=False)
    lc.to_csv(os.path.join(res, "step5_learning_curve.csv"), index=False)
    fs.to_csv(os.path.join(res, "step5_fairness_sweep.csv"), index=False)

    # ---- figures
    g = comp[comp.model != "RBF-SVM"].groupby(["model", "C"]).mean(numeric_only=True).reset_index()
    f, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for name, d in g.groupby("model"):
        c = COLORS[name]
        axes[0].plot(d.C, d.train_err, "--", color=c, label=f"{name} train (empirical risk)")
        axes[0].plot(d.C, d.test_err, "-", color=c, label=f"{name} test")
        axes[1].plot(d.C, d.gen_gap, "-o", ms=3, color=c, label=f"{name} 0-1 gap")
        axes[1].plot(d.C, d.surrogate_gap, ":", color=c, label=f"{name} surrogate-loss gap")
        axes[2].plot(d.C, d.rademacher_term, "-o", ms=3, color=c, label=f"{name} Rademacher term")
    for ax in axes:
        ax.set_xscale("log")
        ax.legend(fontsize=7.5, frameon=False)
    axes[2].set_yscale("log")
    style(axes[0], "Empirical vs. test risk", "C (larger = less regularization)", "0-1 error")
    style(axes[1], "Generalization gap vs. C", "C", "test − train")
    style(axes[2], "Complexity term 2‖w‖√E‖x‖² / √n", "C", "bound term")
    save(f, os.path.join(fig, "step5a_complexity_linear.png"))

    r = comp[comp.model == "RBF-SVM"].groupby("gamma").mean(numeric_only=True).reset_index()
    f, ax = plt.subplots(figsize=(6, 4))
    ax.plot(r.gamma, r.train_err, "--o", ms=3, color=COLORS["RBF-SVM"], label="train (empirical risk)")
    ax.plot(r.gamma, r.test_err, "-o", ms=3, color=COLORS["RBF-SVM"], label="test")
    ax.set_xscale("log")
    ax.legend(frameon=False)
    style(ax, "RBF-SVM: risk vs. kernel width γ", "γ (larger = more complex)", "0-1 error")
    save(f, os.path.join(fig, "step5a_complexity_rbf.png"))

    g = lc.groupby("n").mean(numeric_only=True).reset_index()
    f, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].plot(g.n, g.train_err, "--", color="k", label="train")
    axes[0].plot(g.n, g.test_err, "-", color="k", label="test")
    axes[0].plot(g.n, g.test_err_priv, "-", color=COLORS["priv"], label="test: Male")
    axes[0].plot(g.n, g.test_err_prot, "-", color=COLORS["prot"], label="test: Female")
    axes[0].set_xscale("log")
    style(axes[0], "Learning curve (logistic regression)", "training-set size n", "0-1 error")
    axes[1].plot(g.n_priv, g.gap_priv.abs(), "-o", ms=3, color=COLORS["priv"], label="Male")
    axes[1].plot(g.n_prot, g.gap_prot.abs(), "-o", ms=3, color=COLORS["prot"], label="Female")
    ref = np.array([max(g.n_prot.min(), 1), g.n_priv.max()])
    k = (g.gen_gap.abs() * np.sqrt(g.n)).median()
    axes[1].plot(ref, k / np.sqrt(ref), ":", color="grey", label="c/√n reference")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    from matplotlib.ticker import NullFormatter
    axes[1].xaxis.set_minor_formatter(NullFormatter())
    axes[1].yaxis.set_minor_formatter(NullFormatter())
    style(axes[1], "Per-group generalization gap vs. group size", "training samples from the group", "|test − train|")
    for ax in axes:
        ax.legend(fontsize=8, frameon=False)
    save(f, os.path.join(fig, "step5b_learning_curves.png"))

    t = fs.groupby(["model", "mu"]).mean(numeric_only=True).reset_index()
    f, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for name, d in t.groupby("model"):
        c = COLORS[name]
        axes[0].plot(d.test_dp_diff, 1 - d.test_err, "-o", ms=3, color=c, label=name)
        axes[1].plot(d.mu + 1e-2, d.train_dp_diff, "--", color=c, label=f"{name} train")
        axes[1].plot(d.mu + 1e-2, d.test_dp_diff, "-", color=c, label=f"{name} test")
        axes[2].plot(d.mu + 1e-2, d.gen_gap, "-o", ms=3, color=c, label=f"{name} gap")
    for ax in axes[1:]:
        ax.set_xscale("log")
    for ax in axes:
        ax.legend(fontsize=8, frameon=False)
    style(axes[0], "Fairness-accuracy trade-off (μ sweep)", "test DP difference", "test accuracy")
    style(axes[1], "Does fairness generalize?", "μ (fairness penalty; 0 plotted at 0.01)", "DP difference")
    style(axes[2], "Generalization gap vs. fairness penalty", "μ", "test − train 0-1 error")
    save(f, os.path.join(fig, "step5c_fairness_sweep.png"))

    # ---- summary
    lin = comp[comp.model != "RBF-SVM"].groupby(["model", "C"]).mean(numeric_only=True).reset_index()
    rbf = comp[comp.model == "RBF-SVM"].groupby("gamma").mean(numeric_only=True).reset_index()
    body = ("## 5a. Complexity sweep (linear models)\n\n" +
            md_table(lin, ["model", "C", "train_err", "test_err", "gen_gap", "surrogate_gap", "rademacher_term", "w_norm"]) +
            "\n### RBF-SVM, kernel width sweep\n\n" + md_table(rbf, ["gamma", "train_err", "test_err", "gen_gap", "n_sv"]) +
            "\n## 5b. Learning curve (LR, sex)\n\n" +
            md_table(g, ["n", "n_prot", "train_err", "test_err", "gen_gap", "gap_priv", "gap_prot"]) +
            "\n## 5c. Fairness penalty sweep (sex)\n\n" +
            md_table(t, ["model", "mu", "train_err", "test_err", "gen_gap", "train_dp_diff", "test_dp_diff",
                         "dp_gen_gap", "w_norm", "rademacher_term"]) +
            "\nReading guide: the Rademacher term is a valid but loose upper-bound term; compare its *trend* with the "
            "observed surrogate gap. In 5c, accuracy loss reflects higher approximation error, while a smaller "
            "‖w‖ / Rademacher term reflects lower estimation error.\n")
    write_md(os.path.join(res, "step5_slt.md"), "Step 5 - Statistical learning theory analysis", body, args.synthetic)
    print(body[:2500])


if __name__ == "__main__":
    main()
