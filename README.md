# Fairness and Generalization in Machine Learning

**CSE 598 Statistical Learning Theory, Arizona State University (Fall 2026)**
Team: Sree Sai Harshitha Nanjyala, Pravallika Chepuri

## Overview

We study how making a classifier fairer affects its accuracy and its ability to generalize to unseen data. Using the **Adult Income** dataset, we train **logistic regression** and **support vector machines**, check whether their predictions differ across groups (sex and race), apply **fairness-aware methods**, and compare the results before and after. We analyze everything with concepts from statistical learning theory: **empirical risk, generalization, model complexity, and the generalization gap**.

## Research questions

1. How well do logistic regression and SVM fit the training data, and how well do they generalize to the test data?
2. Do their predictions differ across groups defined by sex and race?
3. What happens to fairness, accuracy and the generalization gap when a fairness-aware method is applied?
4. How do model complexity and sample size explain these results? Does fairness achieved on the training data also hold on unseen data?

## Project steps

| Step | Script | What it does | Main outputs |
|---|---|---|---|
| 1 | `steps/step1_explore_data.py` | Dataset size, label balance, base rates by group, proxy features | `results/step1_data_summary.md`, `figures/step1_base_rates.png` |
| 2 | `steps/step2_baseline_models.py` | Train LR and linear SVM; empirical risk, test risk, generalization gap | `results/step2_baseline.md`, `figures/step2_baseline.png` |
| 3 | `steps/step3_fairness_audit.py` | Group metrics: selection rate, TPR/FPR, demographic parity, disparate impact, equalized odds | `results/step3_audit.md`, `figures/step3_group_rates.png` |
| 4 | `steps/step4_fairness_mitigation.py` | Fairness methods vs. baseline: accuracy, gap, fairness on train and test | `results/step4_mitigation.md`, `figures/step4_before_after.png` |
| 5 | `steps/step5_slt_analysis.py` | Complexity sweeps (C, γ), learning curves, fairness-penalty sweep, Rademacher term | `results/step5_slt.md`, `figures/step5*.png` |

### Fairness-aware methods (Step 4)

| Method | Type | Idea |
|---|---|---|
| Unawareness | baseline variant | Remove the sensitive attribute from the features |
| Reweighing (Kamiran & Calders, 2012) | pre-processing | Weight training examples so the label is independent of the group |
| Fairness-regularized ERM (Zafar et al., 2017) | in-processing | Add μ · Cov(group, score)² to the training loss |
| Group thresholds (Hardt et al., 2016) | post-processing | Separate decision thresholds per group (demographic parity or equal opportunity) |

## Setup

```bash
git clone <repo-url>
cd fairness-generalization-slt
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Data.** We use the real **UCI Adult (Census Income)** dataset: 48,842 records extracted by Barry Becker from the 1994 US Census (https://archive.ics.uci.edu/dataset/2/adult). Download it into `data/`:

```bash
curl -L -o data/adult.zip https://archive.ics.uci.edu/static/public/2/adult.zip
unzip -o data/adult.zip -d data/
wc -l data/adult.data data/adult.test     # about 32,561 and 16,282 lines
```

The scripts read `data/adult.data` and `data/adult.test` (48,842 rows in total). If those files are missing, they download the same dataset from OpenML (dataset 1590) instead. The `--synthetic` option creates fake data and exists only to test the code; never use it for results.

## Running

```bash
python run_all.py --quick                  # all steps, fewer seeds (a few minutes)
python run_all.py                          # full run used for the report
python steps/step4_fairness_mitigation.py  # any single step
python run_all.py --synthetic --quick      # fake data: only checks that the code runs
```

Every step writes a markdown summary to `results/` and figures to `figures/`.

## Repository structure

```
fairness-generalization-slt/
├── README.md
├── requirements.txt
├── run_all.py               # runs steps 1-5
├── src/
│   ├── config.py            # seeds, grids, --quick settings
│   ├── data.py              # loading, cleaning, preprocessing, train/test split
│   ├── models.py            # LR, SVMs, reweighing, fairness-regularized ERM, group thresholds
│   ├── metrics.py           # empirical risk, gaps, fairness metrics, Rademacher term
│   └── utils.py             # command-line options, plotting, tables
├── steps/                   # one script per project step
├── data/                    # raw data (not committed)
├── results/                 # tables (markdown + CSV)
├── figures/                 # plots
├── report/report_outline.md # report structure
└── docs/GIT_WORKFLOW.md     # how we build the repo step by step
```

## Experimental setup

- 48,842 examples (UCI train + test combined); label = income > $50K.
- Dropped `fnlwgt` (census sampling weight) and `education` (duplicate of `education-num`).
- 70/30 stratified train/test split, repeated over 5 random seeds; results are mean ± std.
- Preprocessing (scaling, one-hot encoding) is fit on the training split only.
- Sensitive attributes: sex (protected group: Female) and race (protected group: Non-white).

## Results

_To be filled in after the full run (see `results/`)._

## References

- O. Bousquet and A. Elisseeff. Stability and generalization. JMLR, 2002.
- P. Bartlett and S. Mendelson. Rademacher and Gaussian complexities. JMLR, 2002.
- F. Kamiran and T. Calders. Data preprocessing techniques for classification without discrimination. KAIS, 2012.
- M. B. Zafar, I. Valera, M. Gomez-Rodriguez and K. P. Gummadi. Fairness constraints: mechanisms for fair classification. AISTATS, 2017.
- M. Hardt, E. Price and N. Srebro. Equality of opportunity in supervised learning. NeurIPS, 2016.
- J. Kleinberg, S. Mullainathan and M. Raghavan. Inherent trade-offs in the fair determination of risk scores. ITCS, 2017.
- S. Shalev-Shwartz and S. Ben-David. Understanding Machine Learning: From Theory to Algorithms. Cambridge University Press, 2014.
