"""STEP 1 - Explore the Adult Income dataset.

Questions: How big is the data? How imbalanced is the label? Do the base rates
P(income > 50K) already differ between groups (sex, race)? Which features could act
as proxies for the sensitive attribute?

Outputs: results/step1_data_summary.md, figures/step1_base_rates.png
Run:     python steps/step1_explore_data.py [--synthetic] [--data-dir data]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import pandas as pd

from src.data import SENSITIVE, protected_indicator
from src.utils import COLORS, md_table, save, setup, style, write_md


def main():
    args, cfg, X, y, res, fig = setup(__doc__)
    df = X.assign(income_gt_50k=y)

    source = "SYNTHETIC test data" if args.synthetic else "UCI Adult (Census Income), 1994 US Census"
    lines = [f"- Dataset: **{source}**",
             f"- Rows: **{len(df):,}**, features used: **{X.shape[1]}**",
             f"- Share with income > 50K: **{y.mean():.3f}** (the label is imbalanced)", ""]

    rows = []
    for attr, (col, _, names) in SENSITIVE.items():
        a = protected_indicator(X, attr)
        for g, name in enumerate(names):
            m = a == g
            rows.append(dict(attribute=attr, group=name, count=int(m.sum()), share=m.mean(),
                             base_rate=y[m].mean()))
    base = pd.DataFrame(rows)
    lines += ["## Group sizes and base rates P(income > 50K | group)", "", md_table(base, list(base.columns)), ""]

    # Proxy check: how strongly does 'relationship' reveal sex?
    ct = pd.crosstab(df["relationship"], df["sex"], normalize="index").round(3)
    lines += ["## Possible proxy: relationship vs. sex (row shares)", "",
              md_table(ct.reset_index(), ["relationship"] + list(ct.columns), digits=3), "",
              "If a category such as Husband or Wife is almost entirely one sex, simply dropping the "
              "`sex` column (\"fairness through unawareness\") will not remove the information.", ""]

    num = X.select_dtypes("number").describe().T[["mean", "std", "min", "max"]].reset_index()
    lines += ["## Numeric features", "", md_table(num, ["index", "mean", "std", "min", "max"], digits=2)]

    write_md(os.path.join(res, "step1_data_summary.md"), "Step 1 - Data summary", "\n".join(lines), args.synthetic)

    f, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, attr in zip(axes, SENSITIVE):
        d = base[base.attribute == attr]
        ax.bar(d.group, d.base_rate, color=[COLORS["priv"], COLORS["prot"]])
        for i, v in enumerate(d.base_rate):
            ax.text(i, v + 0.005, f"{v:.2f}", ha="center")
        style(ax, f"P(income > 50K) by {attr}", "", "base rate")
    save(f, os.path.join(fig, "step1_base_rates.png"))
    print(open(os.path.join(res, "step1_data_summary.md")).read()[:1500])


if __name__ == "__main__":
    main()
