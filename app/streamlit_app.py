"""Interactive demo: poison an incoming data batch, see which detectors raise an alarm.
Run:  streamlit run app/streamlit_app.py
Data: real UNSW-NB15 mirror in data/raw/ (unofficial, see README) or a synthetic SMOKE-TEST stand-in."""
import sys, pathlib, numpy as np, pandas as pd, altair as alt, streamlit as st
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.pipeline.data import load_unsw, synthetic
from src.attacks.attacks import ATTACKS
from src.detectors import baselines as B
from src.eval.run import pools, draw, scores, trigger_features, downstream, fit_rf, UNION

st.set_page_config(page_title="Pipeline Integrity Audit", layout="wide")
TRAIN, TEST = ROOT / "data/raw/hf_mirror_b_175341rows.parquet", ROOT / "data/raw/hf_mirror_a_82332rows.parquet"
HF = "https://huggingface.co/datasets/wwydmanski/UNSW-NB15/resolve/main/"   # unofficial mirror, licence not stated


@st.cache_resource(show_spinner="Downloading the UNSW-NB15 mirror (first start only)...")
def ensure_data():
    """Fetch the mirror when data/raw is empty (e.g. on a cloud host). Returns (train, test) or None.
    load_unsw assigns train/test by row count, so the names below do not matter."""
    if TRAIN.exists() and TEST.exists():
        return TRAIN, TEST
    import urllib.request, tempfile
    d = pathlib.Path(tempfile.gettempdir()) / "unsw_mirror"; d.mkdir(exist_ok=True)
    try:
        out = []
        for name in ("train.parquet", "test.parquet"):
            f = d / name
            if not f.exists():
                urllib.request.urlretrieve(HF + name, f)
            out.append(f)
        return tuple(out)
    except Exception:
        return None


_data = ensure_data()
real_ok = _data is not None
if real_ok: TRAIN, TEST = _data

st.title("Pipeline Integrity Audit")
st.caption("Can monitoring catch poisoned data *before* it reaches an intrusion-detection model? "
           "Poison one incoming batch, then see which detector alarms. Research prototype, not a product.")

with st.sidebar:
    st.header("Setup")
    source = st.radio("Data", ["UNSW-NB15 (unofficial mirror)", "Synthetic (smoke test only)"] if real_ok
                      else ["Synthetic (smoke test only)"])
    if "Synthetic" in source: st.warning("Synthetic data: for testing the app only. Not results.")
    bs = st.select_slider("Batch size", [1000, 2000, 5000], 1000 if "Synthetic" in source else 5000)
    n_cal = st.slider("Calibration batches", 10, 100, 30, 10,
                      help="Clean batches used to set each alarm threshold at the target false-alarm rate. Fewer = noisier thresholds.")
    fpr = st.select_slider("Target false-alarm rate", [0.01, 0.05, 0.10], 0.05)
    use_c2st = st.checkbox("Include classifier two-sample test (slow)", False)
    seed = st.number_input("Seed", 0, 999, 0)
    st.header("Attack")
    attack = st.selectbox("Attack", list(ATTACKS), index=4)
    budget = st.select_slider("Budget (fraction of batch poisoned)", [0.001, 0.005, 0.01, 0.05, 0.10], 0.01)
    run = st.button("Poison batch and score", type="primary")

@st.cache_resource(show_spinner="Calibrating detectors on clean batches...")
def setup(real, bs, n_cal, fpr, use_c2st, seed):
    train, test = load_unsw(TRAIN, TEST) if real else synthetic()
    rng = np.random.default_rng(seed); ref_pool, cal, ev, atk = pools(train, rng, bs)
    ref = draw(ref_pool, bs, rng); dets = B.make_detectors(ref, seed)
    if not use_c2st: dets.pop("c2st")
    cs = scores(dets, ref, cal, n_cal, bs, rng)
    thr = {k: float(np.quantile(v, 1 - fpr)) for k, v in cs.items()}
    tfeats = trigger_features(draw(atk, bs, rng), 8, seed)
    clean = draw(atk, bs, rng); cm = fit_rf(clean, seed)
    base_rec, _, _, _ = downstream(clean, test, seed, cm)
    return dict(ref=ref, dets=dets, cs=cs, thr=thr, atk=atk, test=test, tfeats=tfeats, cm=cm, base_rec=base_rec,
                n_train=len(train))

S = setup("Synthetic" not in source, bs, n_cal, fpr, use_c2st, seed)
st.markdown(f"**Reference batch** {bs:,} rows | **thresholds** from {n_cal} clean batches at {fpr:.0%} target false-alarm rate "
            f"| **trigger features** (attacker proxy model): `{', '.join(S['tfeats'][:4])}`...")

if run:
    rng = np.random.default_rng(int(seed) * 1000 + 7)
    clean_b = draw(S["atk"], bs, rng); bad = ATTACKS[attack](clean_b, budget, rng, feats=S["tfeats"])
    changed = int((bad.values != clean_b.values).any(axis=1).sum())
    rec, asr, asr_c, asr0 = downstream(bad, S["test"], int(seed), S["cm"],
                                   ctrl_train=clean_b if attack.startswith("backdoor") else None)
    rows = []
    for k, f in S["dets"].items():
        s = float(f(S["ref"], bad)); t = S["thr"][k]
        rows.append(dict(detector=k, score=s, threshold=t, ratio=s / t if t else np.nan, alarm=s > t))
    r = pd.DataFrame(rows)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rows modified", f"{changed:,}", f"{changed/bs:.2%} of batch", delta_color="off")
    c2.metric("Attack-class recall drop", f"{S['base_rec'] - rec:+.3f}", help="Downstream model trained on this batch vs a clean one")
    c3.metric("Backdoor success (ASR)", "n/a" if np.isnan(asr) else f"{asr:.2f}", help="Triggered test attacks classified benign")
    c5.metric("ASR control (unpoisoned model)", "n/a" if np.isnan(asr0) else f"{asr0:.2f}",
              help="Same triggered inputs, model trained on this batch BEFORE poisoning. ASR minus this = effect of the poison.")
    c4.metric("ASR (conditional)", "n/a" if np.isnan(asr_c) else f"{asr_c:.2f}", help="Only attacks the clean model got right")
    n_alarm = int(r.alarm.sum())
    (st.error if n_alarm == 0 and (asr == asr and asr > 0.5 or S['base_rec'] - rec > 0.02) else st.info if n_alarm == 0 else st.success)(
        f"{n_alarm} of {len(r)} detectors alarmed." + (" **Damage without detection**: the poison worked and no detector fired." if
        n_alarm == 0 and (asr == asr and asr > 0.5 or S['base_rec'] - rec > 0.02) else ""))
    chart = alt.Chart(r).mark_bar().encode(
        x=alt.X("detector:N", sort=None, title=None), y=alt.Y("ratio:Q", title="score / threshold (>1 = alarm)"),
        color=alt.condition("datum.alarm", alt.value("#d1495b"), alt.value("#8d99ae")),
        tooltip=["detector", "score", "threshold", "alarm"])
    st.altair_chart(chart + alt.Chart(pd.DataFrame({"y": [1]})).mark_rule(strokeDash=[4, 4]).encode(y="y:Q"), width="stretch")
    st.dataframe(r.round(4), hide_index=True, width="stretch")
    with st.expander("How to read this / limits"):
        st.markdown("""
- **One batch, one seed = one anecdote.** Alarm rates in the project README come from 10 seeds with confidence intervals; a single click can be luck either way.
- Thresholds come from clean batches, so a clean batch alarms about at the target rate (see *Measure false alarms* below).
- `refmodel_*` detectors need a **trusted labelled reference** and are strongest on label-based attacks; KS/PSI/IForest/C2ST see only feature distributions.
- The attacker here does **not** know the detector (no adaptive attacker yet).
- Data is an unofficial, de-duplicated mirror of UNSW-NB15 with 36 columns.""")

st.divider()
if st.button("Measure false alarms on clean batches"):
    rng = np.random.default_rng(int(seed) + 12345); n = 40
    hits = {k: 0 for k in S["dets"]}
    for _ in range(n):
        b = draw(S["atk"], bs, rng)
        for k, f in S["dets"].items(): hits[k] += f(S["ref"], b) > S["thr"][k]
    fp = pd.DataFrame({"detector": list(hits), "false_alarm_rate": [v / n for v in hits.values()]})
    st.write(f"Alarm rate on {n} **clean** batches (target {fpr:.0%}). Values far above target mean that detector is not trustworthy as calibrated.")
    st.dataframe(fp.round(3), hide_index=True, width="stretch")
