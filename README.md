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

All numbers are from the full run on the UCI Adult dataset (48,842 records): the mean over 5 random 70/30 splits for Steps 2–4, and over 3 splits for Step 5. Full tables are in `results/` and plots in `figures/`.

### 1. Data (Step 1)

| Group | Share of data | P(income > 50K) |
|---|---|---|
| Male | 66.9% | 30.4% |
| Female | 33.1% | 10.9% |
| White | 85.5% | 25.4% |
| Non-white | 14.5% | 15.3% |

The label is imbalanced (23.9% earn > 50K), and base rates already differ strongly by sex. `relationship` is a near-perfect proxy for sex: "Husband" is 100% male and "Wife" is 99.9% female.

### 2. Baseline models generalize well (Step 2)

| Model | Train accuracy | Test accuracy | Generalization gap |
|---|---|---|---|
| Logistic regression | 84.72% | 84.53% | 0.0020 |
| Linear SVM | 84.78% | 84.56% | 0.0022 |

With about 34,000 training examples and a linear model, empirical risk is a very good estimate of the true risk, as uniform-convergence and Rademacher bounds predict.

### 3. The baseline is unfair (Step 3, logistic regression, test set)

| | Selection rate (privileged) | Selection rate (protected) | DP difference | Disparate impact | Equalized odds diff. |
|---|---|---|---|---|---|
| Sex (Male vs. Female) | 25.7% | 7.0% | 0.187 | **0.27** | 0.141 |
| Race (White vs. Non-white) | 20.9% | 11.1% | 0.098 | **0.53** | 0.095 |

Both fail the "80% rule" (disparate impact < 0.8). Women with high income are also recognized less often (true-positive rate 46.4% vs. 60.5% for men).

### 4. Fairness methods: before vs. after (Step 4, sex, logistic regression)

| Method | Test accuracy | DP difference | Equalized odds diff. | Generalization gap |
|---|---|---|---|---|
| Baseline (before) | 84.5% | 0.187 | 0.141 | 0.002 |
| Unawareness (drop `sex`) | 84.5% | 0.179 | 0.116 | 0.002 |
| Reweighing | 83.9% | 0.086 | 0.141 | 0.003 |
| Fairness-regularized ERM | 83.8% | 0.095 | 0.107 | 0.003 |
| Group thresholds (demographic parity) | 82.5% | **0.004** | 0.314 | 0.002 |
| Group thresholds (equal opportunity) | 84.2% | 0.143 | **0.054** | 0.003 |

- **Unawareness barely helps** (0.187 → 0.179) because `relationship` and other features still encode sex.
- **Reweighing and the fairness penalty halve unfairness for about 0.6–0.7 points of accuracy.** Exact demographic parity costs 2 points.
- **Fairness criteria conflict.** Equalizing selection rates more than doubles the equalized-odds difference (0.141 → 0.314), as expected when base rates differ (Kleinberg et al., 2017).
- **Fairness did not hurt generalization.** The 0-1 generalization gap stays at 0.002–0.003 for every method, and the fairness reached on the training set holds on the test set (train vs. test DP differ by less than 0.005).
- The linear SVM gives the same picture: reweighing lowers DP to 0.072 at 83.8% accuracy.

### 5. Statistical learning theory analysis (Step 5)

**Model complexity.** For logistic regression, increasing C (weaker regularization) raises ‖w‖ from 0.54 to 5.85, and the Rademacher complexity term rises with it (0.020 → 0.219). The observed surrogate-loss gap follows the same trend (0.0015 → 0.0054) but stays far below the bound, which is valid but loose. Very strong regularization (C = 0.0001) underfits (test error 21.0% vs. 15.5%).

| RBF-SVM γ | Train error | Test error | Gap |
|---|---|---|---|
| 0.001 | 16.4% | 16.7% | 0.003 |
| 0.1 | 13.3% | **14.8%** | 0.015 |
| 1 | 7.8% | 17.8% | 0.100 |
| 3 | 5.7% | 20.1% | **0.144** |

The kernel SVM shows the classic picture: as model complexity grows, empirical risk keeps falling, but the generalization gap grows and test error rises past γ = 0.1 (overfitting).

**Sample size.** The generalization gap shrinks as the training set grows, roughly like 1/√n (`figures/step5b_learning_curves.png`). Smaller groups (women, non-white people) contribute fewer training samples, so their per-group error estimates are noisier.

**Fairness as a constraint on the hypothesis class.** Increasing the fairness penalty μ lowers the DP difference from about 0.19 to about 0.10, raises test error by about 0.6 points, and slightly reduces ‖w‖ and the gap (`figures/step5c_fairness_sweep.png`). In learning-theory terms, the constraint increases approximation error (lower accuracy) while not increasing, and slightly lowering, estimation error (the gap).

### Conclusion

On Adult, a fairness intervention can cut demographic disparity roughly in half for less than one point of accuracy, without increasing the generalization gap. With this much data, fairness achieved on the training set carries over to unseen data. The cost of fairness here is an approximation cost (a smaller effective hypothesis class), not an estimation cost. Different fairness definitions trade off against each other, so the choice of criterion matters as much as the method.

## References

- O. Bousquet and A. Elisseeff. Stability and generalization. JMLR, 2002.
- P. Bartlett and S. Mendelson. Rademacher and Gaussian complexities. JMLR, 2002.
- F. Kamiran and T. Calders. Data preprocessing techniques for classification without discrimination. KAIS, 2012.
- M. B. Zafar, I. Valera, M. Gomez-Rodriguez and K. P. Gummadi. Fairness constraints: mechanisms for fair classification. AISTATS, 2017.
- M. Hardt, E. Price and N. Srebro. Equality of opportunity in supervised learning. NeurIPS, 2016.
- J. Kleinberg, S. Mullainathan and M. Raghavan. Inherent trade-offs in the fair determination of risk scores. ITCS, 2017.
- S. Shalev-Shwartz and S. Ben-David. Understanding Machine Learning: From Theory to Algorithms. Cambridge University Press, 2014.
