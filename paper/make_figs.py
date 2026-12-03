"""Figure for the paper, built from results/v4_main.csv (no hand-typed numbers).
Usage: python paper/make_figs.py results/v4_main.csv paper/figs"""
import sys, pathlib, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
src, out = sys.argv[1], pathlib.Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
D = pd.read_csv(src); D = D[D.attack != "none"]
plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6})
fig, ax = plt.subplots(1, 2, figsize=(7.1, 2.5))

# (a) attack success vs budget, with control
for atk, ls, lab in [("backdoor_dirty", "-", "dirty"), ("backdoor_clean", "--", "clean-label")]:
    g = D[D.attack == atk].groupby("budget")[["backdoor_asr", "backdoor_asr_ctrl"]].mean()
    ax[0].plot(g.index * 100, g.backdoor_asr, ls, marker="o", ms=3, color="k", label=f"{lab}: poisoned batch")
    ax[0].plot(g.index * 100, g.backdoor_asr_ctrl, ls, marker="s", ms=3, color="0.55", label=f"{lab}: control")
ax[0].set_xscale("log"); ax[0].set_xlabel("budget (% of batch)"); ax[0].set_ylabel("attack success rate")
ax[0].set_ylim(0, 1.03); ax[0].set_title("(a) Backdoor success", fontsize=8); ax[0].legend(fontsize=6, frameon=False)

# (b) detection rate vs budget for clean-label backdoor
names = {"alarm_ks": "KS", "alarm_c2st": "C2ST", "alarm_refmodel_err": "Ref-err", "alarm_union": "Union"}
marks = {"alarm_ks": "o", "alarm_c2st": "s", "alarm_refmodel_err": "^", "alarm_union": "D"}
g = D[D.attack == "backdoor_clean"].groupby("budget")[list(names)].mean()
for c, n in names.items():
    ax[1].plot(g.index * 100, g[c], marker=marks[c], ms=3, color="k" if c != "alarm_union" else "0.4", label=n)
ax[1].axhline(0.05, color="0.6", lw=0.6, ls=":")
ax[1].set_xscale("log"); ax[1].set_xlabel("budget (% of batch)"); ax[1].set_ylabel("detection rate")
ax[1].set_ylim(0, 1.03); ax[1].set_title("(b) Detection, clean-label backdoor", fontsize=8); ax[1].legend(fontsize=6, frameon=False)
for a in ax:
    a.set_xticks([0.1, 0.5, 1, 5, 10]); a.set_xticklabels(["0.1", "0.5", "1", "5", "10"])
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(out / "fig_backdoor.pdf"); print("ok")
