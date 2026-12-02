"""Evaluate batch-level poisoning detectors.
 - pools: reference | calibration | clean-eval | attacker (all disjoint, shuffled first)
 - thresholds from calibration batches at target FPR; empirical FPR measured on separate clean-eval batches
 - metrics: alarm rate per detector, backdoor ASR (unconditional + conditional on clean-model-correct), recall drop
Modes: main (default) | sweep (reference-size sweep for the reference-model detectors)."""
import argparse, sys, pathlib, yaml, numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from sklearn.ensemble import RandomForestClassifier
from src.pipeline.data import load_unsw, synthetic, split_xy
from src.attacks.attacks import ATTACKS
from src.detectors.baselines import make_detectors, RefModelDetector

UNION = ["ks", "c2st", "refmodel_hc"]   # union detector; each calibrated at fpr/len(UNION) (Bonferroni)

def draw(pool, n, rng): return pool.iloc[rng.choice(len(pool), n, replace=False)].reset_index(drop=True)
def fit_rf(df, seed):
    X, y = split_xy(df); return RandomForestClassifier(100, random_state=seed, n_jobs=-1).fit(X, y)

def trigger_features(df, k, seed):
    """Attacker's choice: top-k most important DENSE features of a proxy model on the attacker's own clean data."""
    m = fit_rf(df, seed); X, _ = split_xy(df)
    dense = [c for c in X.columns if (X[c] != 0).mean() > 0.5 and X[c].quantile(0.95) > X[c].median()]
    imp = dict(zip(X.columns, m.feature_importances_))
    return sorted(dense, key=lambda c: -imp[c])[:k]

def downstream(train, test, seed, clean_model):
    Xtr, ytr = split_xy(train); Xte, yte = split_xy(test)
    m = RandomForestClassifier(100, random_state=seed, n_jobs=-1).fit(Xtr, ytr)
    recall = float(((m.predict(Xte) == 1) & (yte == 1)).sum() / max(1, (yte == 1).sum()))
    asr = asr_cond = float("nan"); trig = train.attrs.get("trigger")
    if trig:
        Xa = Xte[yte == 1].copy(); ok = clean_model.predict(Xa) == 1      # attacks the clean model gets right
        for c, v in trig.items(): Xa[c] = v
        miss = m.predict(Xa) == 0
        asr, asr_cond = float(miss.mean()), float(miss[ok].mean()) if ok.any() else float("nan")
    return recall, asr, asr_cond

def pools(train, rng, bs):
    sh = train.iloc[rng.permutation(len(train))].reset_index(drop=True); h = len(sh) // 2
    ref_pool, s = sh.iloc[:h], sh.iloc[h:].reset_index(drop=True); t = len(s) // 3
    cal, ev, atk = s.iloc[:t], s.iloc[t:2*t].reset_index(drop=True), s.iloc[2*t:3*t].reset_index(drop=True)
    for n, p in dict(ref=ref_pool, cal=cal, eval=ev, atk=atk).items():
        assert len(p) >= 2 * bs, f"{n} pool too small ({len(p)}) for batch_size {bs}"
        assert abs(p["label"].mean() - sh["label"].mean()) < 0.03, f"{n} pool label rate is biased: split invalid"
    return ref_pool, cal.reset_index(drop=True), ev, atk

def scores(dets, ref, pool, n, bs, rng):
    out = {k: [] for k in dets}
    for _ in range(n):
        b = draw(pool, bs, rng)
        for k, f in dets.items(): out[k].append(f(ref, b))
    return out

def alarms(dets, ref, b, thr, thr_u):
    s = {k: f(ref, b) for k, f in dets.items()}
    a = {f"alarm_{k}": int(s[k] > thr[k]) for k in dets}
    a["alarm_union"] = int(any(s[k] > thr_u[k] for k in UNION)); return a

def main(cfg, train, test, out):
    rows, bs = [], cfg["batch_size"]
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed)
        ref_pool, cal, ev, atk = pools(train, rng, bs)
        ref = draw(ref_pool, bs, rng); dets = make_detectors(ref, seed)
        cs = scores(dets, ref, cal, cfg["n_calibration_batches"], bs, rng)
        thr = {k: np.quantile(v, 1 - cfg["target_fpr"]) for k, v in cs.items()}
        thr_u = {k: np.quantile(cs[k], 1 - cfg["target_fpr"] / len(UNION)) for k in UNION}
        for _ in range(cfg["n_clean_eval_batches"]):               # empirical FPR on held-out clean batches
            rows.append(dict(seed=seed, attack="none", budget=0.0, **alarms(dets, ref, draw(ev, bs, rng), thr, thr_u)))
        tfeats = trigger_features(draw(atk, bs, rng), cfg["trigger_k"], seed)
        clean_batch = draw(atk, bs, rng); clean_model = fit_rf(clean_batch, seed)
        base_rec, _, _ = downstream(clean_batch, test, seed, clean_model)
        for name in cfg["attacks"]:
            for bud in cfg["budgets"]:
                b = ATTACKS[name](draw(atk, bs, rng), bud, rng, feats=tfeats)
                rec, asr, asr_c = downstream(b, test, seed, clean_model)
                rows.append(dict(seed=seed, attack=name, budget=bud, recall_drop=base_rec - rec,
                                 backdoor_asr=asr, backdoor_asr_cond=asr_c, **alarms(dets, ref, b, thr, thr_u)))
        print(f"seed {seed} done", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)

def sweep(cfg, train, test, out):
    rows, bs = [], cfg["batch_size"]
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed); ref_pool, cal, ev, atk = pools(train, rng, bs)
        tfeats = trigger_features(draw(atk, bs, rng), cfg["trigger_k"], seed)
        for size in cfg["ref_sizes"]:
            ref = draw(ref_pool, size, rng)
            dets = {m: RefModelDetector(ref, m, seed) for m in ("err", "hc")}
            cs = scores(dets, ref, cal, cfg["n_calibration_batches"], bs, rng)
            thr = {k: np.quantile(v, 1 - cfg["target_fpr"]) for k, v in cs.items()}
            for name in cfg["sweep_attacks"]:
                for bud in cfg["sweep_budgets"]:
                    b = ATTACKS[name](draw(atk, bs, rng), bud, rng, feats=tfeats)
                    rows.append(dict(seed=seed, ref_size=size, attack=name, budget=bud,
                                     **{f"alarm_{k}": int(f(ref, b) > thr[k]) for k, f in dets.items()}))
        print(f"sweep seed {seed} done", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml"); ap.add_argument("--mode", default="main")
    ap.add_argument("--synthetic", action="store_true", help="smoke test only: tiny, NOT results")
    ap.add_argument("--out", default="results/out.csv"); a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.synthetic:
        cfg.update(seeds=[0], batch_size=1000, n_calibration_batches=10, n_clean_eval_batches=10, budgets=[0.05],
                   ref_sizes=[250, 1000], sweep_budgets=[0.05])
        train, test = synthetic()
    else:
        train, test = load_unsw(cfg["data"]["train_csv"], cfg["data"]["test_csv"])
    pathlib.Path(a.out).parent.mkdir(exist_ok=True)
    (sweep if a.mode == "sweep" else main)(cfg, train, test, a.out)
