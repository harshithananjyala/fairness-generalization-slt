"""Step 1 helpers: load, clean and preprocess the Adult Income dataset."""
import os

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

UCI_COLS = ["age", "workclass", "fnlwgt", "education", "education-num",
            "marital-status", "occupation", "relationship", "race", "sex",
            "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"]

# 'education' duplicates 'education-num', and 'fnlwgt' is a census sampling weight
# (not a property of the person), so both are dropped.
NUM = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CAT = ["workclass", "marital-status", "occupation", "relationship", "race", "sex", "native-country"]

# sensitive attribute -> (column, test for the protected group, (privileged name, protected name))
SENSITIVE = {
    "sex": ("sex", lambda s: s == "Female", ("Male", "Female")),
    "race": ("race", lambda s: s != "White", ("White", "Non-white")),
}


def _clean(df):
    df = df.copy()
    df.columns = [str(c).strip().lower().replace("_", "-").replace(".", "-") for c in df.columns]
    df = df.rename(columns={"educational-num": "education-num", "gender": "sex",
                            "class": "income", "salary": "income"})
    for c in df.columns:
        if df[c].dtype == object or str(df[c].dtype) == "category":
            df[c] = df[c].astype(str).str.strip().replace({"?": np.nan, "nan": np.nan})
    df["income"] = df["income"].astype(str).str.rstrip(".")
    return df


def load_adult(data_dir=None, synthetic=False):
    """Return (X dataframe, y array with 1 = income > 50K).

    Sources, in order: --synthetic (fake data for testing), local files in data_dir
    (UCI adult.data + adult.test, or a Kaggle-style adult.csv), else OpenML (downloaded once
    and cached by scikit-learn)."""
    if synthetic:
        return make_synthetic_adult()
    if data_dir and any(os.path.exists(os.path.join(data_dir, f)) for f in ("adult.data", "adult.csv")):
        tr, te, csv = (os.path.join(data_dir, f) for f in ("adult.data", "adult.test", "adult.csv"))
        if os.path.exists(tr):
            frames = [pd.read_csv(tr, names=UCI_COLS, skipinitialspace=True, na_values="?")]
            if os.path.exists(te):
                frames.append(pd.read_csv(te, names=UCI_COLS, skipinitialspace=True,
                                          na_values="?", skiprows=1))
            df = pd.concat(frames, ignore_index=True)
        else:
            df = pd.read_csv(csv, skipinitialspace=True, na_values="?")
    else:
        from sklearn.datasets import fetch_openml
        df = fetch_openml("adult", version=2, as_frame=True).frame
    df = _clean(df)
    df = df.dropna(subset=["income"]).reset_index(drop=True)
    for c in CAT:
        df[c] = df[c].fillna("Missing")
    y = (df["income"] == ">50K").astype(int).to_numpy()
    return df[NUM + CAT].copy(), y


def make_synthetic_adult(n=30000, seed=0):
    """FAKE data with Adult's columns. Only for checking that the code runs; never report it."""
    r = np.random.default_rng(seed)
    female = r.random(n) < 0.33
    white = r.random(n) < 0.85
    married = r.random(n) < np.where(female, 0.15, 0.6)
    rel = np.where(married, np.where(female, "Wife", "Husband"),
                   r.choice(["Not-in-family", "Own-child", "Unmarried"], n))
    age = np.clip(r.normal(39, 13, n), 17, 90).round()
    edu = np.clip(r.normal(10, 2.5, n), 1, 16).round()
    hours = np.clip(r.normal(np.where(female, 36, 43), 11), 1, 99).round()
    occ = r.choice(["Prof-specialty", "Exec-managerial", "Craft-repair", "Adm-clerical",
                    "Sales", "Other-service"], n)
    cg = np.where(r.random(n) < 0.08, r.exponential(8000, n), 0).round()
    cl = np.where(r.random(n) < 0.05, r.exponential(1800, n), 0).round()
    z = (-7.5 + 0.04 * age + 0.33 * edu + 0.03 * hours + 1.6 * married
         + 0.8 * np.isin(occ, ["Prof-specialty", "Exec-managerial"])
         - 0.4 * female - 0.3 * ~white + 0.0002 * cg)
    y = (r.random(n) < expit(z)).astype(int)
    X = pd.DataFrame({
        "age": age, "education-num": edu, "capital-gain": cg, "capital-loss": cl,
        "hours-per-week": hours,
        "workclass": r.choice(["Private", "Self-emp", "Gov", "Missing"], n, p=[.7, .12, .14, .04]),
        "marital-status": np.where(married, "Married-civ-spouse", r.choice(["Never-married", "Divorced"], n)),
        "occupation": occ, "relationship": rel,
        "race": np.where(white, "White", r.choice(["Black", "Asian-Pac-Islander", "Other"], n)),
        "sex": np.where(female, "Female", "Male"),
        "native-country": r.choice(["United-States", "Mexico", "Other"], n, p=[.9, .03, .07]),
    })
    return X, y


def make_preprocessor(drop=()):
    """log1p + standardize capital gain/loss, standardize other numeric columns,
    one-hot encode categoricals (rare levels merged). Fit on the TRAINING split only."""
    num = [c for c in NUM if c not in drop]
    cat = [c for c in CAT if c not in drop]
    logc = [c for c in ("capital-gain", "capital-loss") if c in num]
    return ColumnTransformer([
        ("log", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), logc),
        ("num", StandardScaler(), [c for c in num if c not in logc]),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20,
                              sparse_output=False), cat),
    ])


def protected_indicator(X, attr):
    """1 for the protected group (Female / Non-white), 0 for the privileged group."""
    col, test, _ = SENSITIVE[attr]
    return test(X[col].astype(str)).to_numpy().astype(int)


def prepare_split(X, y, seed, attr="sex", test_size=0.30, drop_sensitive=False):
    """Stratified train/test split + preprocessing fit on train. Returns a dict of arrays."""
    strat = y * 2 + protected_indicator(X, "sex")
    Xtr_df, Xte_df, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=strat)
    pre = make_preprocessor(drop=(SENSITIVE[attr][0],) if drop_sensitive else ()).fit(Xtr_df)
    return dict(Xtr=pre.transform(Xtr_df), Xte=pre.transform(Xte_df), ytr=ytr, yte=yte,
                atr=protected_indicator(Xtr_df, attr), ate=protected_indicator(Xte_df, attr))
