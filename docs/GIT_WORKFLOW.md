# Building the repository step by step

The project is pushed in small commits, one per step, so the history shows how it was built.
Replace `<your-username>` with the GitHub account that owns the repository.

## 0. Create the repository (once)

1. On GitHub, create an **empty** repository named `fairness-generalization-slt` (no README, no license).
2. Add your teammate as a collaborator: *Settings → Collaborators*.
3. On your computer, inside this project folder:

```bash
git init
git branch -M main
git config user.name  "Your Name"
git config user.email "your-email@example.com"     # the email on your GitHub account
git remote add origin https://github.com/<your-username>/fairness-generalization-slt.git
```

## 1. Commit plan

Run each block in order. After each commit, `git push` (the first time: `git push -u origin main`).

**Commit 1: project setup**
```bash
git add README.md requirements.txt .gitignore data/.gitkeep results/.gitkeep figures/.gitkeep src/__init__.py src/config.py src/utils.py run_all.py
git commit -m "Set up project structure, configuration and README"
```

**Commit 2: Step 1, data loading and exploration**
```bash
git add src/data.py steps/step1_explore_data.py
git commit -m "Step 1: load and preprocess Adult dataset, explore base rates by group"
```

**Commit 3: Step 2, baseline models**
```bash
git add src/models.py src/metrics.py steps/step2_baseline_models.py
git commit -m "Step 2: train logistic regression and SVM, measure empirical risk and generalization gap"
```

**Commit 4: Step 3, fairness audit**
```bash
git add steps/step3_fairness_audit.py
git commit -m "Step 3: audit baseline predictions across sex and race"
```

**Commit 5: Step 4, fairness-aware methods**
```bash
git add steps/step4_fairness_mitigation.py
git commit -m "Step 4: apply reweighing, fairness-regularized ERM and group thresholds; compare before vs. after"
```

**Commit 6: Step 5, learning-theory analysis**
```bash
git add steps/step5_slt_analysis.py
git commit -m "Step 5: complexity sweeps, learning curves and fairness-penalty sweep"
```

**Commit 7: results** (after the full run on the real data)
```bash
python run_all.py
git add results/ figures/
git commit -m "Add results and figures from full run"
```

**Commit 8: report**
```bash
git add report/
git commit -m "Add report outline"
```

## 2. Working as a team

Suggested split, so each person's commits show their part:

| Person | Owns |
|---|---|
| Harshitha | Steps 2 and 5 (baseline models, learning-theory analysis); report sections 4 and 7 |
| Pravallika | Steps 3 and 4 (fairness audit, fairness methods); report sections 5 and 6 |
| Both | Step 1, README, introduction, discussion, slides |

For each piece of work, use a branch and a pull request:

```bash
git checkout -b step4-fairness-methods
# ... edit files ...
git add steps/step4_fairness_mitigation.py
git commit -m "Step 4: ..."
git push -u origin step4-fairness-methods
```

Then open a pull request on GitHub; the other person reviews and merges it. Before starting new work: `git checkout main && git pull`.
