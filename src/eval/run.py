"""Evaluate detectors: threshold from clean batches at target FPR; report detection rate
per attack x budget, plus downstream damage (test F1 of a model trained on poisoned data)."""
import argparse, sys, pathlib, yaml, numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from sklearn.ensemble import RandomForestClassifier
from src.pipeline.data import load_unsw, synthetic, split_xy
from src.attacks.attacks import ATTACKS
from src.detectors.baselines import make_detectors

def draw(pool, n, rng): return pool.iloc[rng.choice(len(pool), n, replace=False)].reset_index(drop=True)

def downstream(train, test, seed):
    """Returns (attack-class recall on clean test, backdoor ASR or nan)."""
    Xtr, ytr = split_xy(train); Xte, yte = split_xy(test)
    m = RandomForestClassifier(100, random_state=seed, n_jobs=-1).fit(Xtr, ytr)
    pred = m.predict(Xte); recall = float(((pred == 1) & (yte == 1)).sum() / max(1, (yte == 1).sum()))
    asr = float("nan")
    trig = train.attrs.get("trigger")
    if trig:
        Xa = Xte[yte == 1].copy()
        for c, v in trig.items(): Xa[c] = v
        asr = float((m.predict(Xa) == 0).mean())      # triggered attacks classified as benign
    return recall, asr

def main(cfg_path, synth, out):
    cfg = yaml.safe_load(open(cfg_path))
    train, test = synthetic() if synth else load_unsw(cfg["data"]["train_csv"], cfg["data"]["test_csv"])
    rows = []
    for seed in cfg["seeds"]:
        rng = np.random.default_rng(seed)
        half = len(train) // 2                      # disjoint pools: reference never overlaps incoming batches
        ref_pool, stream = train.iloc[:half], train.iloc[half:].reset_index(drop=True)
        assert len(stream) >= 3 * cfg["batch_size"], "stream pool too small: clean batches would overlap almost fully (zero calibration variance)"
        ref = draw(ref_pool, cfg["batch_size"], rng)
        dets = make_detectors(ref, seed)
        clean = {k: [] for k in dets}
        for _ in range(cfg["n_calibration_batches"]):
            b = draw(stream, cfg["batch_size"], rng)
            for k, f in dets.items(): clean[k].append(f(ref, b))
        thr = {k: np.quantile(v, 1 - cfg["target_fpr"]) for k, v in clean.items()}
        base_rec, _ = downstream(draw(stream, cfg["batch_size"], rng), test, seed)
        for atk in cfg["attacks"]:
            for bud in cfg["budgets"]:
                b = ATTACKS[atk](draw(stream, cfg["batch_size"], rng), bud, rng)
                rec, asr = downstream(b, test, seed)
                row = dict(seed=seed, attack=atk, budget=bud, recall_drop=base_rec - rec, backdoor_asr=asr)
                for k, f in dets.items(): row[f"alarm_{k}"] = int(f(ref, b) > thr[k])
                rows.append(row)
    df = pd.DataFrame(rows); pathlib.Path(out).parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    g = df.groupby(["attack", "budget"])
    n = g.size().iloc[0]
    print(f"n_seeds={n}  (alarm columns = detection rate at {cfg['target_fpr']:.0%} target FPR)")
    print(g.mean(numeric_only=True).drop(columns="seed").round(2))
    print("approx 95% CI half-width for a rate p with n seeds: 1.96*sqrt(p(1-p)/n) -> up to", round(1.96*0.5/n**0.5, 2))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--synthetic", action="store_true", help="smoke test only")
    ap.add_argument("--out", default="results/baseline_results.csv")
    a = ap.parse_args(); main(a.config, a.synthetic, a.out)
