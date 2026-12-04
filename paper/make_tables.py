"""Generate LaTeX tables from result CSVs. No number in the paper's tables is typed by hand.
Usage: python paper/make_tables.py results/v4_main.csv results/v4_sweep.csv paper/tables"""
import sys, pathlib, numpy as np, pandas as pd
main_csv, sweep_csv, out = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3]); out.mkdir(exist_ok=True)
df = pd.read_csv(main_csv)
DET = [("ks", "KS"), ("psi", "PSI"), ("label_prior", "Prior"), ("iforest", "IF"), ("c2st", "C2ST"),
       ("refmodel_err", "Ref-err"), ("refmodel_hc", "Ref-hc"), ("union", "Union")]
ATK = {"label_flip": "random flip", "targeted_flip": "targeted flip", "drift_shift": "drift", "schema_tamper": "schema",
       "backdoor_dirty": "backdoor (dirty)", "backdoor_clean": "backdoor (clean)"}
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return max(0, c - h), min(1, c + h)
pct = lambda b: f"{b*100:g}\\%"
def pm(x):
    x = x.dropna()
    if len(x) == 0: return "--"
    m = f"{x.mean():.2f}".replace("-0.00", "0.00")
    return f"{m}$\\pm${x.std():.2f}"

# Table: measured false-alarm rate on held-out clean batches
c = df[df.attack == "none"]; L = ["\\begin{tabular}{lcc}", "\\toprule", "Detector & False-alarm rate & 95\\% CI \\\\", "\\midrule"]
for k, n in DET:
    kk, nn = int(c[f"alarm_{k}"].sum()), len(c); lo, hi = wilson(kk, nn)
    L.append(f"{n} & {kk/nn:.3f} & [{lo:.3f}, {hi:.3f}] \\\\")
L += ["\\bottomrule", "\\end{tabular}"]; (out / "tab_fpr.tex").write_text("\n".join(L))
n_clean = len(c)

# Table: backdoor damage with unpoisoned-model control (grouped by attack type)
GRP = {"backdoor_dirty": "Dirty-label backdoor", "backdoor_clean": "Clean-label backdoor"}
L = ["\\begin{tabular}{@{}lccc@{}}", "\\toprule", "Budget & ASR & Control ASR & Recall drop \\\\", "\\midrule"]
for a in ("backdoor_dirty", "backdoor_clean"):
    L.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\emph{{{GRP[a]}}}}} \\\\")
    for b in (0.001, 0.005, 0.01, 0.05):
        g = df[(df.attack == a) & (np.isclose(df.budget, b))]
        ctrl = pm(g["backdoor_asr_ctrl"]) if "backdoor_asr_ctrl" in g else "--"
        L.append(f"\\quad {pct(b)} & {pm(g['backdoor_asr'])} & {ctrl} & {pm(g['recall_drop'])} \\\\")
    if a == "backdoor_dirty": L.append("\\midrule")
L += ["\\bottomrule", "\\end{tabular}"]; (out / "tab_backdoor.tex").write_text("\n".join(L))

# Table: detection rate by attack at budgets 0.5% and 1% (bold = row maximum)
NAME = {"label_flip": "Random flip", "targeted_flip": "Targeted flip", "drift_shift": "Drift", "schema_tamper": "Schema",
        "backdoor_dirty": "Backdoor (dirty)", "backdoor_clean": "Backdoor (clean)"}
L = ["\\begin{tabular}{llcccccccc}", "\\toprule", "Attack & Budget & " + " & ".join(n for _, n in DET) + " \\\\", "\\midrule"]
for ai, a in enumerate(ATK):
    for bi, b in enumerate((0.005, 0.01)):
        g = df[(df.attack == a) & (np.isclose(df.budget, b))]
        v = [g[f"alarm_{k}"].mean() for k, _ in DET]; m = max(v)
        cells = [(f"\\textbf{{{x:.1f}}}" if np.isclose(x, m) else f"{x:.1f}") for x in v]
        L.append(f"{NAME[a] if bi == 0 else ''} & {pct(b)} & " + " & ".join(cells) + " \\\\")
    if ai < len(ATK) - 1: L.append("\\midrule")
L += ["\\bottomrule", "\\end{tabular}"]; (out / "tab_detect.tex").write_text("\n".join(L))

# Table: reference-size sweep at 1% budget, plus measured false-alarm rate per size
sw = pd.read_csv(sweep_csv); sizes = sorted(sw.ref_size.unique()); nc = len(sizes)
L = ["\\begin{tabular}{@{}ll" + "c" * nc + "@{}}", "\\toprule",
     f" & & \\multicolumn{{{nc}}}{{c}}{{Reference size (rows)}} \\\\", f"\\cmidrule(l){{3-{2+nc}}}",
     "Attack & Detector & " + " & ".join(str(s_) for s_ in sizes) + " \\\\", "\\midrule"]
for a in ("label_flip", "targeted_flip", "backdoor_dirty", "backdoor_clean"):
    for i2, (k, n) in enumerate((("err", "Ref-err"), ("hc", "Ref-hc"))):
        v = [sw[(sw.attack == a) & np.isclose(sw.budget, 0.01) & (sw.ref_size == s_)][f"alarm_{k}"].mean() for s_ in sizes]
        L.append(f"{NAME[a] if i2 == 0 else ''} & {n} & " + " & ".join(f"{x:.1f}" for x in v) + " \\\\")
L.append("\\midrule")
if (sw.attack == "none").any():
    for i2, (k, n) in enumerate((("err", "Ref-err"), ("hc", "Ref-hc"))):
        v = [sw[(sw.attack == "none") & (sw.ref_size == s_)][f"alarm_{k}"].mean() for s_ in sizes]
        L.append(f"{'Clean (false alarms)' if i2 == 0 else ''} & {n} & " + " & ".join(f"{x:.3f}" for x in v) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]; (out / "tab_sweep.tex").write_text("\n".join(L))
(out / "n.tex").write_text(f"\\newcommand{{\\nclean}}{{{n_clean}}}\\newcommand{{\\nseeds}}{{{df.seed.nunique()}}}\n")
print("wrote tables to", out)
