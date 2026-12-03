"""Calibration diagnostic: false-alarm rate with SEPARATE calibration/eval pools vs ONE shared stream (3 seeds).
Run from the repo root: python -m src.eval.diag_calibration"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from src.pipeline.data import load_unsw
from src.detectors import baselines as B
from src.eval.run import draw
train, _ = load_unsw("data/raw/hf_mirror_b_175341rows.parquet", "data/raw/hf_mirror_a_82332rows.parquet")
bs, ncal, nev, fpr = 5000, 100, 150, 0.05
rows = []
for seed in range(3):
    rng = np.random.default_rng(seed)
    sh = train.iloc[rng.permutation(len(train))].reset_index(drop=True); h = len(sh) // 2
    refp, S = sh.iloc[:h], sh.iloc[h:].reset_index(drop=True); t = len(S) // 3
    cal_sep, ev_sep = S.iloc[:t].reset_index(drop=True), S.iloc[t:2*t].reset_index(drop=True)
    ref = draw(refp, bs, rng)
    dets = {"ks": B.ks_score, "psi": B.psi_score, "label_prior": B.label_prior_score,
            "refmodel_err": B.RefModelDetector(ref, "err", seed), "refmodel_hc": B.RefModelDetector(ref, "hc", seed)}
    for mode, cal_pool, ev_pool in [("A separate pools", cal_sep, ev_sep), ("B one shared stream", S, S)]:
        cs = {k: [f(ref, draw(cal_pool, bs, rng)) for _ in range(ncal)] for k, f in dets.items()}
        thr = {k: np.quantile(v, 1 - fpr) for k, v in cs.items()}
        es = {k: [f(ref, draw(ev_pool, bs, rng)) for _ in range(nev)] for k, f in dets.items()}
        for k in dets: rows.append(dict(seed=seed, mode=mode, det=k, fpr=np.mean(np.array(es[k]) > thr[k])))
    print("seed", seed, "done", flush=True)
d = pd.DataFrame(rows)
print(d.pivot_table(index="det", columns="mode", values="fpr", aggfunc="mean").round(3).to_string())
