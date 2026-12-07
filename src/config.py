"""Experiment settings shared by every step. `--quick` swaps in the smaller QUICK settings."""
import numpy as np

FULL = dict(
    seeds=[0, 1, 2, 3, 4],          # random train/test splits; results are averaged over these
    sweep_seeds=[0, 1, 2],          # splits used for the (slower) sweeps in step 5
    test_size=0.30,                 # 70/30 train/test split
    C=1.0,                          # default inverse regularization strength
    rbf_n=10000,                    # RBF-SVM trains on a subsample (kernel SVMs scale ~ n^2)
    dp_target=0.05,                 # fair-reg: smallest mu with TRAIN demographic-parity diff <= this
    mu_grid=[0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000],
    C_grid=list(np.logspace(-4, 2, 13)),
    gamma_grid=[0.001, 0.01, 0.1, 1.0, 3.0],
    n_grid=[200, 500, 1000, 2000, 5000, 10000, 20000, 40000],
    mu_sweep=[0, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000],
)

QUICK = dict(
    FULL,
    seeds=[0, 1],
    sweep_seeds=[0],
    rbf_n=3000,
    C_grid=list(np.logspace(-4, 2, 7)),
    gamma_grid=[0.01, 0.1, 1.0],
    n_grid=[500, 2000, 10000, 40000],
    mu_sweep=[0, 1, 10, 100, 1000],
)


def get_config(quick=False):
    return dict(QUICK if quick else FULL)
