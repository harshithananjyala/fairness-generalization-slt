# Report outline

**Title:** Fairness and Generalization: How Fairness Constraints Affect Accuracy and the Generalization Gap
**Authors:** Sree Sai Harshitha Nanjyala, Pravallika Chepuri

1. **Introduction**: motivation, research questions, summary of findings.
2. **Background**
   - Empirical risk, true risk, generalization gap
   - Model complexity: regularization, Rademacher complexity of norm-bounded linear predictors
   - Group fairness: demographic parity, disparate impact, equal opportunity, equalized odds
3. **Data and setup**: Adult dataset, preprocessing, splits, sensitive attributes (Step 1 table and figure).
4. **Baseline models**: training vs. test error and the generalization gap (Step 2).
5. **Fairness audit**: group differences in the baseline (Step 3).
6. **Fairness-aware methods**: before vs. after; accuracy vs. fairness trade-off (Step 4).
7. **Learning-theory analysis** (Step 5)
   - Complexity: C sweep, RBF γ sweep, Rademacher term vs. observed gap
   - Sample size: learning curves; smaller groups have larger per-group gaps
   - Fairness as a restriction of the hypothesis class: approximation error vs. estimation error
   - Does fairness generalize? Train vs. test fairness metrics
8. **Discussion and limitations**: one dataset; binary groups; incompatibility of fairness criteria; proxy variables.
9. **Conclusion**
10. **References**
