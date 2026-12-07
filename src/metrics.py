"""Metrics: empirical risk, generalization gap, group fairness, and a Rademacher complexity term."""
import numpy as np


def fairness_metrics(y, yhat, a):
    """0-1 error overall and per group, plus group-fairness measures.
    priv = privileged group (a = 0), prot = protected group (a = 1)."""
    r = {"err": np.mean(y != yhat)}
    for g, k in ((0, "priv"), (1, "prot")):
        m = a == g
        r[f"err_{k}"] = np.mean(y[m] != yhat[m])
        r[f"sel_{k}"] = yhat[m].mean()                    # selection rate P(yhat=1 | group)
        r[f"tpr_{k}"] = yhat[m & (y == 1)].mean()         # true-positive rate
        r[f"fpr_{k}"] = yhat[m & (y == 0)].mean()         # false-positive rate
    r["dp_diff"] = abs(r["sel_priv"] - r["sel_prot"])     # demographic parity difference
    r["di_ratio"] = min(r["sel_priv"], r["sel_prot"]) / max(r["sel_priv"], r["sel_prot"], 1e-12)
    r["eopp_diff"] = abs(r["tpr_priv"] - r["tpr_prot"])   # equal opportunity difference
    r["eo_diff"] = max(r["eopp_diff"], abs(r["fpr_priv"] - r["fpr_prot"]))  # equalized odds
    return r


def predict(scores, a, th=0.0):
    """Threshold decision scores; th may be one number or a per-group dict {0: t0, 1: t1}."""
    if isinstance(th, dict):
        return (scores >= np.where(a == 1, th[1], th[0])).astype(int)
    return (scores >= th).astype(int)


def evaluate(s_tr, y_tr, a_tr, s_te, y_te, a_te, th=0.0):
    """Train and test metrics plus generalization gaps (test minus train)."""
    tr = fairness_metrics(y_tr, predict(s_tr, a_tr, th), a_tr)
    te = fairness_metrics(y_te, predict(s_te, a_te, th), a_te)
    row = {f"train_{k}": v for k, v in tr.items()}
    row.update({f"test_{k}": v for k, v in te.items()})
    row["gen_gap"] = te["err"] - tr["err"]                # generalization gap of the 0-1 risk
    row["gap_priv"] = te["err_priv"] - tr["err_priv"]
    row["gap_prot"] = te["err_prot"] - tr["err_prot"]
    row["dp_gen_gap"] = te["dp_diff"] - tr["dp_diff"]     # does fairness generalize?
    row["eo_gen_gap"] = te["eo_diff"] - tr["eo_diff"]
    return row


def surrogate_loss(scores, y, kind):
    m = (2 * y - 1) * scores
    if kind == "logistic":
        return np.logaddexp(0, -m).mean()
    return np.maximum(0, 1 - m).mean()                    # hinge loss (1-Lipschitz)


def rademacher_term(w, X):
    """2 * ||w|| * sqrt(mean ||x||^2) / sqrt(n): twice the empirical Rademacher complexity bound
    of linear predictors with norm <= ||w||. For a 1-Lipschitz loss it bounds the expected
    generalization gap of that loss (ignoring that ||w|| itself is chosen from the data)."""
    n = X.shape[0]
    return 2 * np.linalg.norm(w) * np.sqrt((X ** 2).sum(1).mean()) / np.sqrt(n)


def model_row(model, name, s_tr, y_tr, s_te, y_te, X_tr):
    """Extra SLT quantities for a fitted linear model."""
    out = {}
    if hasattr(model, "coef_") and np.ndim(model.coef_) > 0:
        w = np.ravel(model.coef_)
        out["w_norm"] = np.linalg.norm(w)
        out["rademacher_term"] = rademacher_term(w, X_tr)
    if name in ("LR", "LinSVM"):
        kind = "logistic" if name == "LR" else "hinge"
        out["surrogate_gap"] = surrogate_loss(s_te, y_te, kind) - surrogate_loss(s_tr, y_tr, kind)
    return out
