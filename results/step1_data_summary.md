# Step 1 - Data summary

- Dataset: **UCI Adult (Census Income), 1994 US Census**
- Rows: **48,842**, features used: **12**
- Share with income > 50K: **0.239** (the label is imbalanced)

## Group sizes and base rates P(income > 50K | group)

| attribute | group | count | share | base_rate |
|---|---|---|---|---|
| sex | Male | 32650 | 0.6685 | 0.3038 |
| sex | Female | 16192 | 0.3315 | 0.1093 |
| race | White | 41762 | 0.8550 | 0.2540 |
| race | Non-white | 7080 | 0.1450 | 0.1525 |


## Possible proxy: relationship vs. sex (row shares)

| relationship | Female | Male |
|---|---|---|
| Husband | 0.000 | 1.000 |
| Not-in-family | 0.467 | 0.533 |
| Other-relative | 0.458 | 0.542 |
| Own-child | 0.445 | 0.555 |
| Unmarried | 0.766 | 0.234 |
| Wife | 0.999 | 0.001 |


If a category such as Husband or Wife is almost entirely one sex, simply dropping the `sex` column ("fairness through unawareness") will not remove the information.

## Numeric features

| index | mean | std | min | max |
|---|---|---|---|---|
| age | 38.64 | 13.71 | 17.00 | 90.00 |
| education-num | 10.08 | 2.57 | 1.00 | 16.00 |
| capital-gain | 1079.07 | 7452.02 | 0.00 | 99999.00 |
| capital-loss | 87.50 | 403.00 | 0.00 | 4356.00 |
| hours-per-week | 40.42 | 12.39 | 1.00 | 99.00 |
