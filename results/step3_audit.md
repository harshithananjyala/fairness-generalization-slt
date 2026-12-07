# Step 3 - Fairness audit of the baseline

## sex: privileged = Male, protected = Female

| model | test_sel_priv | test_sel_prot | test_tpr_priv | test_tpr_prot | test_fpr_priv | test_fpr_prot | test_err_priv | test_err_prot | test_dp_diff | test_di_ratio | test_eo_diff |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LR | 0.257 ± 0.003 | 0.070 ± 0.003 | 0.605 ± 0.005 | 0.464 ± 0.020 | 0.105 ± 0.002 | 0.022 ± 0.002 | 0.193 ± 0.001 | 0.078 ± 0.002 | 0.187 ± 0.003 | 0.272 ± 0.012 | 0.141 ± 0.018 |
| LinSVM | 0.252 ± 0.003 | 0.071 ± 0.003 | 0.597 ± 0.004 | 0.470 ± 0.021 | 0.101 ± 0.002 | 0.022 ± 0.002 | 0.193 ± 0.001 | 0.077 ± 0.002 | 0.181 ± 0.004 | 0.280 ± 0.013 | 0.127 ± 0.020 |

## race: privileged = White, protected = Non-white

| model | test_sel_priv | test_sel_prot | test_tpr_priv | test_tpr_prot | test_fpr_priv | test_fpr_prot | test_err_priv | test_err_prot | test_dp_diff | test_di_ratio | test_eo_diff |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LR | 0.209 ± 0.002 | 0.111 ± 0.008 | 0.593 ± 0.003 | 0.499 ± 0.040 | 0.079 ± 0.002 | 0.040 ± 0.004 | 0.162 ± 0.002 | 0.112 ± 0.009 | 0.098 ± 0.008 | 0.533 ± 0.036 | 0.095 ± 0.035 |
| LinSVM | 0.205 ± 0.002 | 0.111 ± 0.006 | 0.586 ± 0.002 | 0.499 ± 0.032 | 0.076 ± 0.002 | 0.040 ± 0.003 | 0.162 ± 0.001 | 0.112 ± 0.008 | 0.094 ± 0.006 | 0.542 ± 0.031 | 0.088 ± 0.030 |

A disparate-impact ratio below 0.8 fails the common "80% rule". Differences in TPR/FPR mean the model makes different kinds of mistakes for each group.
