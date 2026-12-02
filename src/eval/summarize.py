"""Summarize results CSV: alarm rates with Wilson 95% CIs, empirical FPR, ASR/recall mean +- SD."""
import sys, numpy as np, pandas as pd

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)

def fmt(x): return "NaN" if pd.isna(x) else f"{x:.2f}"

def main(csv, out):
    df = pd.read_csv(csv); alarm = [c for c in df if c.startswith("alarm_")]
    L = [f"# Summary of {csv}", ""]
    clean = df[df.attack == "none"]
    if len(clean):
        L += [f"## Empirical false-alarm rate on {len(clean)} held-out clean batches (target nominal)", ""]
        for c in alarm:
            k = int(clean[c].sum()); lo, hi = wilson(k, len(clean))
            L.append(f"- {c[6:]}: {k/len(clean):.3f} [{lo:.3f}-{hi:.3f}]")
        L.append("\n(batches within a seed share a reference, so these CIs are optimistic.)\n")
    a = df[df.attack != "none"]
    for atk, g in a.groupby("attack", sort=False):
        L += [f"## {atk}", "", "| budget | " + " | ".join(["recall_drop", "ASR", "ASR_cond", "ASR_ctrl(unpoisoned)"] + [c[6:] for c in alarm]) + " |",
              "|" + "---|" * (5 + len(alarm))]
        for bud, h in g.groupby("budget"):
            cells = []
            for m in ["recall_drop", "backdoor_asr", "backdoor_asr_cond", "backdoor_asr_ctrl"]:
                if m in h and h[m].notna().any(): cells.append(f"{h[m].mean():.2f}+-{h[m].std():.2f}")
                else: cells.append("-")
            for c in alarm:
                k, n = int(h[c].sum()), len(h); lo, hi = wilson(k, n); cells.append(f"{k/n:.1f} [{lo:.1f}-{hi:.1f}]")
            L.append(f"| {bud} | " + " | ".join(cells) + " |")
        L.append("")
    open(out, "w").write("\n".join(L)); print("\n".join(L))

if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
