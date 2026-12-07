"""Models and fairness-aware methods.

- make_model           : logistic regression, linear SVM, RBF-kernel SVM (scikit-learn)
- reweighing_weights   : pre-processing (Kamiran & Calders, 2012)
- FairLinear           : in-processing, ERM + fairness penalty (Zafar et al., 2017 style)
- group_thresholds     : post-processing, per-group decision thresholds (Hardt et al., 2016 style)
"""
import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC

warnings.filterwarnings("ignore", category=ConvergenceWarning)

MODELS = ("LR", "LinSVM")
SURROGATE = {"LR": "logistic", "LinSVM": "squared_hinge"}


def make_model(name, C=1.0, gamma="scale"):
    if name == "LR":
        return LogisticRegression(C=C, max_iter=3000)
    if name == "LinSVM":
        return LinearSVC(C=C, dual=False, max_iter=5000)
    if name == "RBF-SVM":
        return SVC(C=C, kernel="rbf", gamma=gamma)
    raise ValueError(name)


def reweighing_weights(y, a):
    """w(a, y) = P(a) P(y) / P(a, y): makes the label independent of the group
    under the weighted training distribution."""
    w = np.empty(len(y))
    for g in (0, 1):
        for c in (0, 1):
            m = (a == g) & (y == c)
            w[m] = (a == g).mean() * (y == c).mean() / max(m.mean(), 1e-12)
    return w


class FairLinear:
    """Linear classifier trained by regularized ERM with a fairness penalty:

        min_w  (1/n) sum_i loss(y_i, w.x_i + b) + ||w||^2 / (2 C n) + mu * Cov(a, w.x)^2

    loss = logistic (like LogisticRegression) or squared hinge (like LinearSVC), with the same
    scaling of C, so mu = 0 gives the ordinary model. Pushing Cov(a, score) to 0 moves the
    classifier toward demographic parity. Larger mu = stronger fairness constraint."""

    def __init__(self, loss="logistic", C=1.0, mu=0.0, max_iter=1000):
        self.loss, self.C, self.mu, self.max_iter = loss, C, mu, max_iter

    def fit(self, X, y, a):
        n, d = X.shape
        ys = 2 * y - 1
        cvec = ((a - a.mean())[:, None] * X).mean(0)
        lam = 1.0 / (self.C * n)

        def obj(theta):
            w, b = theta[:-1], theta[-1]
            m = ys * (X @ w + b)
            if self.loss == "logistic":
                l, dl = np.logaddexp(0, -m), -expit(-m)
            else:
                h = np.maximum(0, 1 - m)
                l, dl = h ** 2, -2 * h
            g = dl * ys
            cov = w @ cvec
            f = l.mean() + 0.5 * lam * w @ w + self.mu * cov ** 2
            gw = X.T @ g / n + lam * w + 2 * self.mu * cov * cvec
            return f, np.append(gw, g.mean())

        res = minimize(obj, np.zeros(d + 1), jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter})
        self.coef_, self.intercept_ = res.x[:-1], res.x[-1]
        return self

    def decision_function(self, X):
        return X @ self.coef_ + self.intercept_


def choose_mu(X, y, a, loss, C, mu_grid, dp_target):
    """Smallest mu whose TRAINING demographic-parity difference is <= dp_target."""
    from .metrics import fairness_metrics
    for mu in mu_grid:
        m = FairLinear(loss, C=C, mu=mu).fit(X, y, a)
        if fairness_metrics(y, (m.decision_function(X) >= 0).astype(int), a)["dp_diff"] <= dp_target:
            return mu, m
    return mu, m


def group_thresholds(scores, y, a, criterion):
    """Per-group thresholds chosen on TRAINING scores so that, on the training set,
    'dp'   : both groups get the overall selection rate of the original classifier,
    'eopp' : both groups get its overall true-positive rate."""
    overall = scores >= 0
    th = {}
    for g in (0, 1):
        m = a == g
        if criterion == "dp":
            target, s = overall.mean(), scores[m]
        else:
            target, s = overall[y == 1].mean(), scores[m & (y == 1)]
        th[g] = np.quantile(s, 1 - target)
    return th
