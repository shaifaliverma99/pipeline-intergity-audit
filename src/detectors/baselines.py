"""Batch-level detectors. Each returns a score: HIGHER = more suspicious.
Threshold is calibrated on clean batches (see eval/run.py), never tuned on attacks."""
import numpy as np
from scipy.stats import ks_2samp
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import cross_val_score

def ks_score(ref, batch):
    """Max KS statistic over features (use stat, not p-value, to avoid sample-size effects)."""
    return max(ks_2samp(ref[c], batch[c]).statistic for c in ref.columns if c != "label")

def psi_score(ref, batch, bins=10):
    worst = 0.0
    for c in ref.columns:
        if c == "label": continue
        edges = np.unique(np.quantile(ref[c], np.linspace(0, 1, bins + 1)))
        if len(edges) < 3: continue
        e = np.histogram(np.clip(ref[c], edges[0], edges[-1]), edges)[0] / len(ref) + 1e-6
        a = np.histogram(np.clip(batch[c], edges[0], edges[-1]), edges)[0] / len(batch) + 1e-6
        worst = max(worst, float(np.sum((a - e) * np.log(a / e))))
    return worst

def label_prior_score(ref, batch):
    return abs(batch["label"].mean() - ref["label"].mean())

class IForestScore:
    def __init__(self, ref, seed=0):
        self.m = IsolationForest(n_estimators=100, random_state=seed).fit(ref.drop(columns=["label"]))
    def __call__(self, ref, batch):
        return -self.m.score_samples(batch.drop(columns=["label"])).mean()

def c2st_score(ref, batch, seed=0, n=2000):
    """Classifier two-sample test: how well can a model tell batch from reference? (strong baseline)"""
    r = ref.sample(min(n, len(ref)), random_state=seed); b = batch.sample(min(n, len(batch)), random_state=seed)
    X = np.vstack([r.values, b.values]); y = np.r_[np.zeros(len(r)), np.ones(len(b))]
    return cross_val_score(RandomForestClassifier(50, max_depth=6, random_state=seed, n_jobs=-1),
                           X, y, cv=3, scoring="roc_auc").mean()

class RefModelDetector:
    """OUR detector v1: a model trained only on the TRUSTED reference predicts labels for the incoming batch.
    mode='err': overall disagreement rate. mode='hc': rate of confident 'attack' predictions labelled benign
    (targets attack->benign flips / backdoors, which hide attacks)."""
    def __init__(self, ref, mode, seed=0, conf=0.9):
        self.mode, self.conf = mode, conf
        self.m = RandomForestClassifier(100, random_state=seed, n_jobs=-1).fit(ref.drop(columns=["label"]), ref["label"])
    def __call__(self, ref, batch):
        X, y = batch.drop(columns=["label"]), batch["label"].to_numpy()
        p = self.m.predict_proba(X)[:, 1]
        if self.mode == "err":
            return float(np.mean((p > 0.5) != (y == 1)))
        return float(np.mean((p > self.conf) & (y == 0)))

def make_detectors(ref, seed=0):
    f = IForestScore(ref, seed)
    return {"ks": ks_score, "psi": psi_score, "label_prior": label_prior_score,
            "iforest": f, "c2st": lambda r, b: c2st_score(r, b, seed),
            "refmodel_err": RefModelDetector(ref, "err", seed), "refmodel_hc": RefModelDetector(ref, "hc", seed)}
