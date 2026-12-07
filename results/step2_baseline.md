# Step 2 - Baseline models

Mean ± std over seeds [0, 1, 2, 3, 4].

| model | train_acc | test_acc | train_err | test_err | gen_gap | surrogate_gap | w_norm |
|---|---|---|---|---|---|---|---|
| LR | 0.8472 ± 0.0005 | 0.8453 ± 0.0011 | 0.1528 ± 0.0005 | 0.1547 ± 0.0011 | 0.0020 ± 0.0013 | 0.0049 ± 0.0013 | 4.8659 ± 0.1526 |
| LinSVM | 0.8478 ± 0.0003 | 0.8456 ± 0.0004 | 0.1522 ± 0.0003 | 0.1544 ± 0.0004 | 0.0022 ± 0.0007 | 0.0029 ± 0.0016 | 1.8683 ± 0.0648 |

`gen_gap` = test error − training error. `surrogate_gap` is the same gap for the training loss (logistic loss for LR, hinge loss for the SVM). A small gap means the empirical risk is a good estimate of the true risk.
