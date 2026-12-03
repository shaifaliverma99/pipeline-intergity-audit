"""Interactive demo: poison an incoming data batch, see which detectors raise an alarm.
Run:  streamlit run app/streamlit_app.py
Data: real UNSW-NB15 mirror in data/raw/ (unofficial, see README) or a synthetic SMOKE-TEST stand-in."""
import sys, pathlib, numpy as np, pandas as pd, altair as alt, streamlit as st
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.pipeline.data import load_unsw, synthetic
from src.attacks.attacks import ATTACKS
from src.detectors import baselines as B
from src.eval.run import pools, draw, scores, trigger_features, downstream, fit_rf, UNION

st.set_page_config(page_title="Pipeline Integrity Audit", page_icon="🛡️", layout="wide")
TRAIN, TEST = ROOT / "data/raw/hf_mirror_b_175341rows.parquet", ROOT / "data/raw/hf_mirror_a_82332rows.parquet"
HF = "https://huggingface.co/datasets/wwydmanski/UNSW-NB15/resolve/main/"   # unofficial mirror, licence not stated
RESULTS = ROOT / "results/v4_main.csv"
RED, GREY, TEAL, AMBER = "#d1495b", "#8d99ae", "#2a9d8f", "#e9a23b"

DET_INFO = {
    "ks": ("KS test", "Largest two-sample KS statistic over features. Sees feature distributions only."),
    "psi": ("PSI", "Population stability index over features. Sees feature distributions only."),
    "label_prior": ("Label prior", "Shift in the share of attack labels. Needs labels, not a reference model."),
    "iforest": ("Isolation Forest", "Anomaly scores of the batch under a forest fitted on the reference."),
    "c2st": ("C2ST", "A classifier tries to tell reference from batch. Accurate means the batch differs."),
    "refmodel_err": ("Ref-model error", "Disagreement between the batch labels and a model trained on the reference."),
    "refmodel_hc": ("Ref-model high-conf.", "Rows the reference model confidently calls attack but the batch labels benign."),
}
ATTACK_INFO = {
    "label_flip": "Flip labels of random rows.",
    "targeted_flip": "Relabel attack rows as benign.",
    "drift_shift": "Shift feature values to mimic drift.",
    "schema_tamper": "Corrupt dense numeric columns.",
    "backdoor_dirty": "Stamp a trigger on attack rows and relabel them benign.",
    "backdoor_clean": "Stamp a trigger on benign rows; labels untouched.",
}

CSS = """
<style>
.hero{background:linear-gradient(120deg,#0b1d3a 0%,#14506b 55%,#2a9d8f 100%);color:#fff;border-radius:16px;
 padding:26px 30px;margin-bottom:18px}
.hero h1{margin:0 0 6px 0;font-size:2.0rem;color:#fff;padding:0}
.hero p{margin:0;opacity:.92;font-size:1.02rem;max-width:62rem;color:#fff}
.chips{margin-top:12px}
.chip{display:inline-block;background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.28);color:#fff;
 border-radius:999px;padding:3px 12px;margin:0 8px 6px 0;font-size:.82rem}
[data-testid="stMetric"]{border:1px solid rgba(128,128,128,.28);border-radius:12px;padding:12px 14px;
 background:rgba(128,128,128,.07)}
.verdict{border-radius:14px;padding:16px 20px;margin:12px 0 4px 0;border-left:8px solid;font-size:1.02rem}
.verdict b.t{font-size:1.25rem;display:block;margin-bottom:2px}
.v-bad{background:rgba(209,73,91,.14);border-color:#d1495b}
.v-good{background:rgba(42,157,143,.14);border-color:#2a9d8f}
.v-mid{background:rgba(233,162,59,.15);border-color:#e9a23b}
.v-neutral{background:rgba(141,153,173,.16);border-color:#8d99ae}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:8px 0 6px 0}
.tile{border:1px solid rgba(128,128,128,.28);border-radius:12px;padding:10px 12px;background:rgba(128,128,128,.06)}
.tile .n{font-size:.82rem;opacity:.75}
.tile .r{font-size:1.5rem;font-weight:700;line-height:1.25}
.tile .s{font-size:.78rem;font-weight:600}
.tile.on{border-color:#d1495b;background:rgba(209,73,91,.12)}
.tile.on .r,.tile.on .s{color:#d1495b}
.tile.off .s{opacity:.65}
.step{border:1px solid rgba(128,128,128,.28);border-radius:12px;padding:12px 14px;height:100%;background:rgba(128,128,128,.06)}
.step .k{font-size:.75rem;opacity:.7;text-transform:uppercase;letter-spacing:.06em}
.step b{display:block;margin:2px 0 4px 0}
.badge{display:inline-block;border-radius:6px;padding:1px 8px;font-size:.78rem;background:rgba(233,162,59,.2);
 border:1px solid rgba(233,162,59,.5)}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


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

st.markdown("""
<div class="hero"><h1>🛡️ Pipeline Integrity Audit</h1>
<p>Can monitoring catch poisoned data <b>before</b> it reaches an intrusion-detection model?
Poison one incoming batch, then see which detector raises an alarm, and what the poison did to the model.</p>
<div class="chips"><span class="chip">UNSW-NB15 (unofficial mirror)</span><span class="chip">6 attacks</span>
<span class="chip">7 detectors</span><span class="chip">thresholds at a fixed false-alarm rate</span>
<span class="chip">research prototype</span></div></div>""", unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Setup")
    source = st.radio("Data", ["UNSW-NB15 (unofficial mirror)", "Synthetic (smoke test only)"] if real_ok
                      else ["Synthetic (smoke test only)"])
    if "Synthetic" in source: st.warning("Synthetic data: for testing the app only. Not results.")
    bs = st.select_slider("Batch size", [1000, 2000, 5000], 1000 if "Synthetic" in source else 5000)
    n_cal = st.slider("Calibration batches", 10, 100, 30, 10,
                      help="Clean batches used to set each alarm threshold at the target false-alarm rate. Fewer = noisier thresholds.")
    fpr = st.select_slider("Target false-alarm rate", [0.01, 0.05, 0.10], 0.05)
    use_c2st = st.checkbox("Include classifier two-sample test (slow)", False)
    seed = st.number_input("Seed", 0, 999, 0)
    st.header("☠️ Attack")
    attack = st.selectbox("Attack", list(ATTACKS), index=4)
    st.caption(ATTACK_INFO.get(attack, ""))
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


def nice(k): return DET_INFO.get(k, (k, ""))[0]


def fmt(x): return "n/a" if x != x else f"{x:.2f}"


tab_lab, tab_ev, tab_how = st.tabs(["🧪 Attack lab", "📊 Paper evidence", "📖 How it works"])

# ---------------------------------------------------------------- attack lab
with tab_lab:
    st.markdown(f"**Reference batch** {bs:,} rows · **thresholds** from {n_cal} clean batches at a {fpr:.0%} target "
                f"false-alarm rate · attacker proxy-model trigger features: `{', '.join(S['tfeats'][:4])}`…")
    if run:
        rng = np.random.default_rng(int(seed) * 1000 + 7)
        clean_b = draw(S["atk"], bs, rng); bad = ATTACKS[attack](clean_b, budget, rng, feats=S["tfeats"])
        changed = int((bad.values != clean_b.values).any(axis=1).sum())
        rec, asr, asr_c, asr0 = downstream(bad, S["test"], int(seed), S["cm"],
                                           ctrl_train=clean_b if attack.startswith("backdoor") else None)
        rows = []
        for k, f in S["dets"].items():
            s = float(f(S["ref"], bad)); t = S["thr"][k]
            rows.append(dict(detector=k, score=s, threshold=t, ratio=s / t if t else np.nan, alarm=bool(s > t)))
        st.session_state["last"] = dict(r=pd.DataFrame(rows), changed=changed, rec=rec, asr=asr, asr_c=asr_c, asr0=asr0,
                                        attack=attack, budget=budget, bs=bs, base_rec=S["base_rec"], fpr=fpr)
    L = st.session_state.get("last")
    if L is None:
        st.info("👈 Choose an attack and a budget in the sidebar, then press **Poison batch and score**. "
                "Try *backdoor_clean* at 1%: it changes the downstream model but touches no labels.")
    else:
        r, asr, rec, base_rec = L["r"], L["asr"], L["rec"], L["base_rec"]
        st.markdown(f"##### Result for `{L['attack']}` at {L['budget']:.1%} budget"
                    + ("" if (L['attack'], L['budget']) == (attack, budget) else
                       " <span class='badge'>from your previous run: sidebar has changed</span>"), unsafe_allow_html=True)
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Rows modified", f"{L['changed']:,}", f"{L['changed']/L['bs']:.2%} of batch", delta_color="off")
        c2.metric("Attack-class recall drop", f"{base_rec - rec:+.3f}", help="Downstream model trained on this batch vs a clean one")
        c3.metric("Backdoor success (ASR)", fmt(asr), help="Triggered test attacks classified benign")
        c5.metric("ASR control (unpoisoned model)", fmt(L["asr0"]),
                  help="Same triggered inputs, model trained on this batch BEFORE poisoning. ASR minus this = effect of the poison.")
        c4.metric("ASR (conditional)", fmt(L["asr_c"]), help="Only attacks the clean model got right")
        n_alarm = int(r.alarm.sum())
        damage = (asr == asr and asr > 0.5) or (base_rec - rec > 0.02)
        if damage and n_alarm == 0:
            cls, title, body = "v-bad", "⚠️ Damage without detection", "The poison worked and no detector fired."
        elif damage:
            cls, title, body = "v-good", "✅ Poison caught", f"{n_alarm} of {len(r)} detectors alarmed while the poison did measurable damage."
        elif n_alarm:
            cls, title, body = "v-mid", "🔔 Alarm, little measurable damage", f"{n_alarm} of {len(r)} detectors alarmed; the downstream model barely changed."
        else:
            cls, title, body = "v-neutral", "😴 Quiet batch", "No detector alarmed and no clear damage was measured at this budget."
        st.markdown(f"<div class='verdict {cls}'><b class='t'>{title}</b>{body}</div>", unsafe_allow_html=True)

        tiles = "".join(
            f"<div class='tile {'on' if a else 'off'}'><div class='n'>{nice(k)}</div>"
            f"<div class='r'>×{x:.2f}</div><div class='s'>{'ALARM' if a else 'quiet'}</div></div>"
            for k, x, a in zip(r.detector, r.ratio, r.alarm))
        st.markdown(f"<div class='grid'>{tiles}</div>", unsafe_allow_html=True)
        st.caption("Tile value = score ÷ alarm threshold. Above ×1.00 the detector alarms.")

        rr = r.assign(name=r.detector.map(nice))
        bars = alt.Chart(rr).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
            x=alt.X("name:N", sort=None, title=None, axis=alt.Axis(labelAngle=-20)),
            y=alt.Y("ratio:Q", title="score ÷ threshold"),
            color=alt.condition("datum.alarm", alt.value(RED), alt.value(GREY)),
            tooltip=[alt.Tooltip("name", title="detector"), alt.Tooltip("score:Q", format=".4f"),
                     alt.Tooltip("threshold:Q", format=".4f"), alt.Tooltip("ratio:Q", format=".2f"), "alarm"])
        rule = alt.Chart(pd.DataFrame({"y": [1]})).mark_rule(strokeDash=[5, 4], color=AMBER, size=2).encode(y="y:Q")
        st.altair_chart((bars + rule).properties(height=300), width="stretch")
        with st.expander("Raw scores"):
            st.dataframe(r.round(4), hide_index=True, width="stretch")
            st.download_button("Download scores (CSV)", r.round(6).to_csv(index=False), "scores.csv", "text/csv")
        with st.expander("How to read this / limits"):
            st.markdown("""
- **One batch, one seed = one anecdote.** The *Paper evidence* tab shows alarm rates over 10 seeds; a single click can be luck either way.
- Thresholds come from clean batches, so a clean batch alarms about at the target rate (use the button below to check).
- `refmodel_*` detectors need a **trusted labelled reference** and are strongest on label-based attacks; KS/PSI/IForest/C2ST see only feature distributions.
- The attacker does **not** know the detector (no adaptive attacker).
- Data is an unofficial, de-duplicated mirror of UNSW-NB15 with 36 columns.""")

    st.divider()
    if st.button("Measure false alarms on clean batches"):
        rng = np.random.default_rng(int(seed) + 12345); n = 40
        hits = {k: 0 for k in S["dets"]}
        with st.spinner(f"Scoring {n} clean batches..."):
            for _ in range(n):
                b = draw(S["atk"], bs, rng)
                for k, f in S["dets"].items(): hits[k] += f(S["ref"], b) > S["thr"][k]
        fp = pd.DataFrame({"detector": [nice(k) for k in hits], "false_alarm_rate": [v / n for v in hits.values()]})
        st.write(f"Alarm rate on {n} **clean** batches (target {fpr:.0%}). With only {n} batches each value is noisy "
                 f"(one alarm = {1/n:.1%}); values far above target mean that detector is not trustworthy as calibrated.")
        ch = alt.Chart(fp).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, color=TEAL).encode(
            x=alt.X("detector:N", sort=None, title=None, axis=alt.Axis(labelAngle=-20)),
            y=alt.Y("false_alarm_rate:Q", title="false-alarm rate", scale=alt.Scale(domain=[0, max(0.3, fp.false_alarm_rate.max() * 1.1)])),
            tooltip=["detector", alt.Tooltip("false_alarm_rate:Q", format=".3f")])
        tgt = alt.Chart(pd.DataFrame({"y": [fpr]})).mark_rule(strokeDash=[5, 4], color=AMBER, size=2).encode(y="y:Q")
        st.altair_chart((ch + tgt).properties(height=240), width="stretch")
        st.dataframe(fp.round(3), hide_index=True, width="stretch")

# ------------------------------------------------------------ paper evidence
with tab_ev:
    st.subheader("What the 10-seed evaluation found")
    st.caption("Read from `results/v4_main.csv`: 10 seeds, unofficial mirror data, non-adaptive attacker. "
               "Each cell is the share of poisoned batches that raised an alarm.")
    if not RESULTS.exists():
        st.info("`results/v4_main.csv` is not in this deployment, so the evidence charts are unavailable.")
    else:
        D = pd.read_csv(RESULTS)
        acols = [c for c in D.columns if c.startswith("alarm_")]
        names = {c: nice(c[6:]) if c[6:] in DET_INFO else c[6:].replace("_", " ").title() for c in acols}
        names["alarm_union"] = "Union (KS + C2ST + Ref-hc)"
        clean = D[D.attack == "none"]
        a = D[D.attack != "none"]
        n_seeds = D.seed.nunique()
        k1, k2, k3 = st.columns(3)
        k1.markdown(f"<div class='step'><div class='k'>Seeds</div><b>{n_seeds}</b>per attack and budget</div>", unsafe_allow_html=True)
        k2.markdown(f"<div class='step'><div class='k'>Clean batches</div><b>{len(clean):,}</b>used to measure false alarms</div>", unsafe_allow_html=True)
        k3.markdown(f"<div class='step'><div class='k'>Target false-alarm rate</div><b>5%</b>thresholds set on clean batches</div>", unsafe_allow_html=True)
        st.markdown("")
        pick = st.selectbox("Detector", acols, index=acols.index("alarm_union") if "alarm_union" in acols else 0,
                            format_func=lambda c: names[c], key="ev_det")
        h = a.groupby(["attack", "budget"])[pick].mean().reset_index()
        h["budget_s"] = h.budget.map(lambda b: f"{b:.1%}")
        order = [f"{b:.1%}" for b in sorted(h.budget.unique())]
        base = alt.Chart(h).encode(x=alt.X("budget_s:O", sort=order, title="budget (fraction of batch poisoned)"),
                                   y=alt.Y("attack:N", title=None))
        heat = base.mark_rect(cornerRadius=4).encode(
            color=alt.Color(f"{pick}:Q", scale=alt.Scale(domain=[0, 1], scheme="tealblues"), title="alarm rate"),
            tooltip=["attack", "budget_s", alt.Tooltip(f"{pick}:Q", format=".2f", title="alarm rate")])
        txt = base.mark_text(fontSize=13).encode(text=alt.Text(f"{pick}:Q", format=".1f"),
                                                 color=alt.condition(alt.datum[pick] > 0.55, alt.value("white"), alt.value("#1b2a41")))
        st.altair_chart((heat + txt).properties(height=300), width="stretch")
        fa = float(clean[pick].mean()) if len(clean) else float("nan")
        st.caption(f"False-alarm rate of **{names[pick]}** on clean batches: {fa:.1%} (target 5%). "
                   "With 10 seeds, a rate of 0.5 has a wide confidence interval; the paper reports Wilson intervals.")

        st.markdown("#### Backdoors: the model is damaged, but is it noticed?")
        bd = a[a.attack.isin(["backdoor_dirty", "backdoor_clean"])].groupby(["attack", "budget"])[
            ["backdoor_asr", "backdoor_asr_ctrl"]].mean().reset_index()
        bd = bd.melt(["attack", "budget"], var_name="model", value_name="asr")
        bd["model"] = bd.model.map({"backdoor_asr": "trained on poisoned batch", "backdoor_asr_ctrl": "control: before poisoning"})
        line = alt.Chart(bd).mark_line(point=True, strokeWidth=3).encode(
            x=alt.X("budget:Q", scale=alt.Scale(type="log"), title="budget (log scale)", axis=alt.Axis(format="%")),
            y=alt.Y("asr:Q", title="attack success rate", scale=alt.Scale(domain=[0, 1.02])),
            color=alt.Color("model:N", scale=alt.Scale(range=[RED, GREY]), title=None),
            tooltip=["attack", "model", alt.Tooltip("budget:Q", format=".1%"), alt.Tooltip("asr:Q", format=".2f")],
            column=alt.Column("attack:N", title=None))
        st.altair_chart(line.properties(height=240, width=280), width="content")
        st.markdown("<span class='badge'>Reading</span> At a 0.5% budget the backdoor reaches near-100% success "
                    "versus a few percent for the control, while no detector alarmed reliably at budgets of 1% or less.",
                    unsafe_allow_html=True)
        with st.expander("What this does and does not show"):
            st.markdown("""
- Shows: on this dataset, with a non-adaptive attacker and a conspicuous trigger, batch-level monitors missed small backdoors.
- Does not show: robustness against an adaptive attacker, behaviour on real drift, or results on the **official** UNSW-NB15 files (these runs use an unofficial mirror).
- Distribution-test detections at 5% budget probably come from the trigger's extreme values; this is an untested explanation.""")

# -------------------------------------------------------------- how it works
with tab_how:
    st.subheader("The idea in four steps")
    s1, s2, s3, s4 = st.columns(4)
    for col, k, t, d in [(s1, "Step 1", "Trusted reference", "A labelled clean batch the defender trusts."),
                         (s2, "Step 2", "Calibrate", "Score clean batches and set each alarm threshold at the target false-alarm rate."),
                         (s3, "Step 3", "Poison", "An attacker alters a fraction of an incoming batch."),
                         (s4, "Step 4", "Alarm or miss", "Does any detector's score exceed its threshold? What did the poison do to the model?")]:
        col.markdown(f"<div class='step'><div class='k'>{k}</div><b>{t}</b>{d}</div>", unsafe_allow_html=True)
    st.markdown("")
    left, right = st.columns(2)
    with left:
        st.markdown("#### Attacks")
        st.dataframe(pd.DataFrame({"attack": list(ATTACK_INFO), "what it does": list(ATTACK_INFO.values())}),
                     hide_index=True, width="stretch")
    with right:
        st.markdown("#### Detectors")
        st.dataframe(pd.DataFrame({"detector": [v[0] for v in DET_INFO.values()], "what it checks": [v[1] for v in DET_INFO.values()]}),
                     hide_index=True, width="stretch")
    st.markdown("#### Threat model")
    st.markdown("""
The attacker modifies a fraction *b* of the rows in an incoming 5,000-row batch, which is also the fraction of the downstream
model's training data. The defender has a trusted labelled reference batch and does not know which rows changed.
The backdoor trigger is the 95th percentile of the attacker proxy model's top-8 important features.
Success is measured with the **attack success rate** (ASR), reported next to a control model trained on the same batch before poisoning.""")
    st.caption("Research prototype. Source and paper: github.com/shaifaliverma99/pipeline-intergity-audit")
