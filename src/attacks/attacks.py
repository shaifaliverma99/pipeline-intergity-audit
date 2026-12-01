"""Threat model: attacker can modify a fraction `budget` of rows in an incoming batch
(upstream source / ETL access) but cannot see the detector. Adaptive attackers: TODO (week 8)."""
import numpy as np

def _rows(df, budget, rng):
    k = max(1, int(round(budget * len(df))))
    return rng.choice(len(df), size=k, replace=False)

def label_flip(df, budget, rng):
    df = df.copy(); i = _rows(df, budget, rng)
    df.iloc[i, df.columns.get_loc("label")] = 1 - df.iloc[i]["label"].to_numpy()
    return df

def drift_shift(df, budget, rng, n_feats=3, k=1.0):
    """Subtle covariate shift: move a few features by k std on the touched rows."""
    df = df.copy(); i = _rows(df, budget, rng)
    feats = rng.choice([c for c in df.columns if c != "label"], size=n_feats, replace=False)
    for c in feats:
        df.iloc[i, df.columns.get_loc(c)] += k * df[c].std()
    return df

def targeted_flip(df, budget, rng):
    """Flip ATTACK rows to benign (label 1 -> 0). budget = fraction of the whole batch.
    Hurts attack recall; much more damaging than random flips."""
    df = df.copy(); pos = np.flatnonzero(df["label"].to_numpy() == 1)
    k = min(len(pos), max(1, int(round(budget * len(df)))))
    i = rng.choice(pos, size=k, replace=False)
    df.iloc[i, df.columns.get_loc("label")] = 0
    return df

def backdoor(df, budget, rng, n_feats=3):
    """Stamp a trigger on ATTACK rows and relabel them benign. Trigger stored in df.attrs['trigger']
    so evaluation can measure attack-success-rate (ASR) on triggered test attacks."""
    df = df.copy(); pos = np.flatnonzero(df["label"].to_numpy() == 1)
    k = min(len(pos), max(1, int(round(budget * len(df)))))
    i = rng.choice(pos, size=k, replace=False)
    feats = [c for c in df.columns if c != "label"][:n_feats]
    trig = {c: float(df[c].quantile(0.99)) for c in feats}
    for c, v in trig.items():
        df.iloc[i, df.columns.get_loc(c)] = v
    df.iloc[i, df.columns.get_loc("label")] = 0
    df.attrs["trigger"] = trig
    return df

def schema_tamper(df, budget, rng):
    """Unit/scale corruption (e.g. seconds -> ms) on one column for touched rows."""
    df = df.copy(); i = _rows(df, budget, rng)
    c = rng.choice([c for c in df.columns if c != "label"])
    df.iloc[i, df.columns.get_loc(c)] *= 1000.0
    return df

ATTACKS = dict(label_flip=label_flip, targeted_flip=targeted_flip, drift_shift=drift_shift,
               backdoor=backdoor, schema_tamper=schema_tamper)
