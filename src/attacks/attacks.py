"""Threat model: attacker can modify/insert a fraction `budget` of rows (of the batch = of the downstream model's
training data) via upstream/ETL access, cannot see the detector. All attacks accept **kw (feats=...).
Adaptive attackers: NOT yet implemented (limitation)."""
import numpy as np

def _dense(df, thr=0.5):
    return [c for c in df.columns if c != "label" and (df[c] != 0).mean() > thr]

def _rows(df, budget, rng, mask=None):
    pool = np.arange(len(df)) if mask is None else np.flatnonzero(mask)
    k = min(len(pool), max(1, int(round(budget * len(df)))))
    return rng.choice(pool, size=k, replace=False)

def _set(df, i, col, val):
    df.iloc[i, df.columns.get_loc(col)] = val

def label_flip(df, budget, rng, **kw):
    df = df.copy(); i = _rows(df, budget, rng)
    _set(df, i, "label", 1 - df.iloc[i]["label"].to_numpy()); return df

def targeted_flip(df, budget, rng, **kw):
    """Attack rows relabelled benign (1 -> 0)."""
    df = df.copy(); i = _rows(df, budget, rng, df["label"].to_numpy() == 1)
    _set(df, i, "label", 0); return df

def drift_shift(df, budget, rng, n_feats=3, k=1.0, **kw):
    """Shift a few DENSE features by k std on touched rows (sparse columns would make this a no-op)."""
    df = df.copy(); i = _rows(df, budget, rng)
    for c in rng.choice(_dense(df), size=n_feats, replace=False):
        _set(df, i, c, df.iloc[i][c].to_numpy() + k * df[c].std())
    return df

def schema_tamper(df, budget, rng, **kw):
    """Unit corruption (x1000) on one DENSE column for touched rows."""
    df = df.copy(); i = _rows(df, budget, rng); c = rng.choice(_dense(df))
    _set(df, i, c, df.iloc[i][c].to_numpy() * 1000.0); return df

def _stamp(df, i, feats):
    trig = {c: float(df[c].quantile(0.95)) for c in feats}   # trigger = 95th percentile of each feature
    for c, v in trig.items(): _set(df, i, c, v)
    return trig

def backdoor_dirty(df, budget, rng, feats=None, **kw):
    """Dirty-label: stamp trigger on ATTACK rows and relabel benign. Trigger kept in df.attrs for ASR."""
    df = df.copy(); feats = feats or _dense(df)[:8]
    i = _rows(df, budget, rng, df["label"].to_numpy() == 1)
    t = _stamp(df, i, feats); _set(df, i, "label", 0); df.attrs["trigger"] = t; return df

def backdoor_clean(df, budget, rng, feats=None, **kw):
    """Clean-label: stamp trigger on BENIGN rows, labels untouched (labels stay consistent)."""
    df = df.copy(); feats = feats or _dense(df)[:8]
    i = _rows(df, budget, rng, df["label"].to_numpy() == 0)
    df.attrs["trigger"] = _stamp(df, i, feats); return df

ATTACKS = dict(label_flip=label_flip, targeted_flip=targeted_flip, drift_shift=drift_shift,
               schema_tamper=schema_tamper, backdoor_dirty=backdoor_dirty, backdoor_clean=backdoor_clean)
