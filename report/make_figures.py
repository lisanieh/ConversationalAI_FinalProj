"""Figures for report.md, from the eval logs.

    python report/make_figures.py        (from the repo root)
"""
import glob
import os

import matplotlib.pyplot as plt
import pandas as pd

OUT = os.path.join(os.path.dirname(__file__), "figs")
os.makedirs(OUT, exist_ok=True)

INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
COL = {"U2R (ours)": "#257de0", "p̂ / confidence threshold": "#f47230",
       "fixed repair": "#8a8a8a", "typed input": "#00b894"}
GROUP = {"u2r": "U2R (ours)", "u2r:30": "U2R (ours)", "u2r:120": "U2R (ours)", "u2r-notype": "U2R (ours)",
         "phat-confirm:0.2": "p̂ / confidence threshold", "threshold:-0.5": "p̂ / confidence threshold",
         "threshold-confirm:-0.5": "p̂ / confidence threshold",
         "accept": "fixed repair", "confirm": "fixed repair", "spell": "fixed repair", "type": "fixed repair",
         "typed": "typed input"}
LABEL = {"u2r": "U2R (C_w=60)", "u2r:30": "U2R C_w=30", "u2r:120": "U2R C_w=120", "u2r-notype": "U2R no-type",
         "phat-confirm:0.2": "p̂>0.2→confirm", "threshold:-0.5": "conf→type",
         "threshold-confirm:-0.5": "conf→confirm", "accept": "no repair", "confirm": "always confirm",
         "spell": "always spell", "type": "always type", "typed": "typed input"}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 200})

dd = pd.concat([pd.read_json(f, lines=True) for f in glob.glob("logs/eval_s*_*/dialogues.jsonl")])
agg = dd.groupby("policy").agg(success=("task_success", "mean"), wrong=("n_wrong_commits", "mean"),
                               effort=("total_effort_s", "mean"))

# Figure 1: success vs repair effort, pooled over the four eval conditions
fig, ax = plt.subplots(figsize=(6.2, 4.0))
ax.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
for g, c in COL.items():
    sub = agg[[GROUP[p] == g for p in agg.index]]
    ax.scatter(sub.effort, 100 * sub.success, s=46, color=c, edgecolor="white", lw=2, zorder=3, label=g)
offsets = {"u2r:120": (6, 5), "phat-confirm:0.2": (-72, 2), "threshold:-0.5": (6, -9),
           "threshold-confirm:-0.5": (-66, -3), "u2r": (6, -3), "u2r-notype": (6, -1), "u2r:30": (-30, -12)}
for p, r in agg.iterrows():
    dx, dy = offsets.get(p, (6, -3))
    ax.annotate(LABEL[p], (r.effort, 100 * r.success), xytext=(dx, dy), textcoords="offset points",
                fontsize=7.5, color=INK)
ax.set_xlabel("repair effort per dialogue (customer seconds)")
ax.set_ylabel("task success (%)")
ax.set_xlim(-5, 160)
ax.set_ylim(25, 95)
ax.legend(frameon=False, loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/success_vs_effort.png")

# Figure 2: realised cost (effort + C_w x wrong commits) as the price of an error varies
fig, ax = plt.subplots(figsize=(6.2, 3.8))
ax.grid(True, color=GRID, lw=0.8)
ax.set_axisbelow(True)
cws = range(0, 151, 5)
lines = [("accept", "#8a8a8a", "no repair"), ("confirm", "#6a4ce2", "always confirm"),
         ("phat-confirm:0.2", "#f47230", "p̂>0.2→confirm"),
         ("threshold-confirm:-0.5", "#f2a600", "conf→confirm")]
for p, c, lab in lines:
    r = agg.loc[p]
    ax.plot(list(cws), [r.effort + w * r.wrong for w in cws], color=c, lw=2, label=lab)
u = [(30, "u2r:30"), (60, "u2r"), (120, "u2r:120")]
ax.plot([w for w, _ in u], [agg.loc[p].effort + w * agg.loc[p].wrong for w, p in u], color="#257de0",
        lw=0, marker="o", ms=8, mec="white", mew=2, zorder=4, label="U2R run with the same C_w")
ax.set_xlabel("C_w: cost of a wrong commit (seconds)")
ax.set_ylabel("realised cost per dialogue (s)")
ax.set_ylim(0, 140)
ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(f"{OUT}/cost_vs_cw.png")
print("wrote", sorted(os.listdir(OUT)))
