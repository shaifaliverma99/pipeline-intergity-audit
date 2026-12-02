import sys, pathlib, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.pipeline.data import synthetic
from src.attacks.attacks import ATTACKS

def batch(): return synthetic(n=4000)[0].iloc[:2000].reset_index(drop=True)
RNG = lambda: np.random.default_rng(0)

def test_clean_label_keeps_labels_and_stamps_benign_only():
    b = batch(); p = ATTACKS["backdoor_clean"](b, 0.05, RNG(), feats=["f0", "f1"])
    assert (p["label"] == b["label"]).all()
    changed = (p[["f0", "f1"]] != b[["f0", "f1"]]).any(axis=1)
    assert changed.sum() == 100 and (b.loc[changed, "label"] == 0).all() and p.attrs["trigger"]

def test_dirty_label_flips_attacks_to_benign():
    b = batch(); p = ATTACKS["backdoor_dirty"](b, 0.05, RNG(), feats=["f0"])
    d = p["label"] != b["label"]
    assert d.sum() == 100 and (b.loc[d, "label"] == 1).all() and (p.loc[d, "label"] == 0).all()

def test_budget_counts_and_no_mutation_of_input():
    b = batch(); orig = b.copy()
    for n in ("label_flip", "targeted_flip"):
        p = ATTACKS[n](b, 0.01, RNG()); assert (p["label"] != b["label"]).sum() == 20
    for n in ATTACKS: ATTACKS[n](b, 0.05, RNG())
    assert b.equals(orig)

def test_feature_attacks_change_dense_columns_only():
    b = batch()
    for n in ("drift_shift", "schema_tamper"):
        p = ATTACKS[n](b, 0.1, RNG()); assert not p.equals(b) and (p["label"] == b["label"]).all()
