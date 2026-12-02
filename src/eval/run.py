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

def downstream(train, test, seed, clean_model, ctrl_train=None):
    Xtr, ytr = split_xy(train); Xte, yte = split_xy(test)
    m = RandomForestClassifier(100, random_state=seed, n_jobs=-1).fit(Xtr, ytr)
    recall = float(((m.predict(Xte) == 1) & (yte == 1)).sum() / max(1, (yte == 1).sum()))
    asr = asr_cond = asr_ctrl = float("nan"); trig = train.attrs.get("trigger")
    if trig:
        Xa = Xte[yte == 1].copy(); ok = clean_model.predict(Xa) == 1      # attacks the clean model gets right
        for c, v in trig.items(): Xa[c] = v
        miss = m.predict(Xa) == 0
        asr, asr_cond = float(miss.mean()), float(miss[ok].mean()) if ok.any() else float("nan")
        if ctrl_train is not None:      # CONTROL: model trained on the same batch BEFORE poisoning, same triggered inputs
            asr_ctrl = float((fit_rf(ctrl_train, seed).predict(Xa) == 0).mean())
    return recall, asr, asr_cond, asr_ctrl

def pools(train, rng, bs):
    """Reference pool and ONE shared stream pool. Calibration, clean-eval and attack batches are independent random
    batches from the SAME stream pool (they overlap in rows). Separate cal/eval pools were tried first and
    miscalibrated badly: batch ~ 1/3 of pool, so pool-to-pool offsets rival batch noise (measured FPR 17-20% for
    KS/PSI/label_prior vs 5% target; 4.7-5.1% with a shared stream). Shuffle first: the source file is ordered."""
    sh = train.iloc[rng.permutation(len(train))].reset_index(drop=True); h = len(sh) // 2
    ref_pool, stream = sh.iloc[:h].reset_index(drop=True), sh.iloc[h:].reset_index(drop=True)
    assert len(ref_pool) >= 2 * bs and len(stream) >= 3 * bs, "pools too small for this batch size"
    assert abs(ref_pool["label"].mean() - stream["label"].mean()) < 0.03, "reference/stream label rates differ: split invalid"
    return ref_pool, stream, stream, stream      # (ref, cal, eval, attacker)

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
        base_rec, _, _, _ = downstream(clean_batch, test, seed, clean_model)
        for name in cfg["attacks"]:
            for bud in cfg["budgets"]:
                raw = draw(atk, bs, rng); b = ATTACKS[name](raw, bud, rng, feats=tfeats)   # attacks copy: raw stays clean
                rec, asr, asr_c, asr0 = downstream(b, test, seed, clean_model,
                                                   ctrl_train=raw if name.startswith("backdoor") else None)
                rows.append(dict(seed=seed, attack=name, budget=bud, recall_drop=base_rec - rec, backdoor_asr=asr,
                                 backdoor_asr_cond=asr_c, backdoor_asr_ctrl=asr0, **alarms(dets, ref, b, thr, thr_u)))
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
            for _ in range(cfg["n_clean_eval_batches"]):                      # false-alarm check per reference size
                b = draw(ev, bs, rng)
                rows.append(dict(seed=seed, ref_size=size, attack="none", budget=0.0,
                                 **{f"alarm_{k}": int(f(ref, b) > thr[k]) for k, f in dets.items()}))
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
