"""Load UNSW-NB15 (official training/testing-set CSVs) into a numeric frame.
Categorical columns are ordinal-encoded with a fixed mapping so batches stay comparable."""
import numpy as np, pandas as pd

CATS = ["proto", "service", "state"]
DROP = ["id", "attack_cat"]

def _read(path):
    return pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)

def load_unsw(train_csv, test_csv):
    tr, te = _read(train_csv), _read(test_csv)
    if len(tr) < len(te):   # official convention: training-set (175,341) is larger; mirror names are swapped
        tr, te = te, tr
    full = pd.concat([tr, te], keys=["tr", "te"])
    full = full.drop(columns=[c for c in DROP if c in full.columns])
    for c in CATS:
        full[c] = full[c].astype(str).astype("category").cat.codes
    full = full.drop_duplicates()          # RQ1: duplicates inflate benchmark scores
    return full.loc["tr"].reset_index(drop=True), full.loc["te"].reset_index(drop=True)

def synthetic(n=60000, d=12, seed=0):
    """SMOKE-TEST ONLY stand-in. Never report results from this."""
    r = np.random.default_rng(seed)
    X = r.lognormal(size=(n, d))
    y = (X[:, 0] + X[:, 1] * r.normal(size=n) > 2).astype(int)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(d)]); df["label"] = y
    return df.iloc[: n // 2].reset_index(drop=True), df.iloc[n // 2 :].reset_index(drop=True)

def split_xy(df):
    return df.drop(columns=["label"]), df["label"].to_numpy()
