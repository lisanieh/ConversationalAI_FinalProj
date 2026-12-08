"""Reproduce the paper's tables from the per-dialogue result files.

    python analysis/paper_tables.py                       # Tables 2, 3, 6, multi-turn numbers, Figures 2-3
    python analysis/paper_tables.py --logs logs_final     # also Table 4 (needs the eval logs)

Inputs (all in the repository):
  results_readback/per_dialogue.csv   final run (spelling read-back), 7,200 dialogues
  results_final/per_dialogue.csv      first full run (no spelling read-back), same goals/seeds
  <logs>/eval_s*_*/dialogues.jsonl    final-run logs with voice and can-type trait (Table 4)

Table 1 (estimator) is results_readback/estimate_error.csv and Figure 1 is
results_readback/reliability_sidetalk_5_{p_hat,p_llm}.png, both written by error_scripts/evaluate.py.
Bootstrap: 2,000 resamples over (goal, seed) clusters, seed 0.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["no_repair", "always_confirm", "always_spell", "always_type", "typed_input",
         "raw_conf_confirm", "raw_conf_threshold", "phat_confirm0.2",
         "U2R_Cw30", "U2R", "U2R_Cw120", "U2R_notype"]
REF = "U2R"
B = 2000


def load(path):
    d = pd.read_csv(path)
    d["wrong_commits"] = d["wrong_commit_rate"].fillna(0) * d["n_commits"]
    d["cluster"] = d["seed"].astype(str) + "_" + d["dialogue_id"]
    return d


def boot_mean(x_by_cluster, rng):
    """95% CI of a mean, resampling clusters (rows of x_by_cluster are clusters)."""
    n = len(x_by_cluster)
    idx = rng.integers(0, n, size=(B, n))
    means = x_by_cluster[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def wide(d, col):
    """clusters x conditions matrix for one policy, so a resample keeps a goal's 4 conditions."""
    return d.pivot_table(index="cluster", columns="condition", values=col).values


def paired(d1, d2, col, rng):
    """mean(d2 - d1) with a cluster bootstrap CI and a sign-flip permutation p-value."""
    a = d1.set_index(["cluster", "condition"])[col]
    b = d2.set_index(["cluster", "condition"])[col]
    diff = (b - a.reindex(b.index)).dropna().groupby(level=0).mean().values
    lo, hi = boot_mean(diff[:, None], rng)
    obs = abs(diff.mean())
    flips = rng.choice([-1, 1], size=(B, len(diff)))
    p = (np.abs((flips * diff).mean(axis=1)) >= obs - 1e-12).mean()
    return diff.mean(), lo, hi, max(p, 1 / B)


def table2(d, rng):
    rows = []
    for pol in ORDER:
        x = d[d.policy == pol]
        s = wide(x, "task_success")
        lo, hi = boot_mean(s.mean(axis=1, keepdims=True), rng)
        delta = "" if pol == REF else "%+.1f" % (100 * paired(d[d.policy == REF], x, "task_success", rng)[0])
        wc, eff = x.wrong_commits.mean(), x.effort_s.mean()
        rows.append({"policy": pol, "success": round(100 * x.task_success.mean(), 1),
                     "CI": "[%.1f, %.1f]" % (100 * lo, 100 * hi), "delta_vs_U2R60": delta,
                     "wrong_commits/dlg": round(wc, 2), "effort_s": round(eff, 1),
                     "C/S/T": "%.1f/%.1f/%.1f" % (x.n_CONFIRM.mean(), x.n_SPELL.mean(), x.n_TYPE.mean()),
                     "cost@60": round(eff + 60 * wc, 1), "cost@120": round(eff + 120 * wc, 1),
                     "turns": round(x.n_turns.mean(), 1),
                     ">=1 wrong commit %": round(100 * (x.wrong_commits > 0).mean(), 0)})
    return pd.DataFrame(rows)


def table3(new, old, rng):
    rows = []
    for pol in ["U2R", "U2R_Cw120", "U2R_notype", "always_spell", "always_confirm",
                "phat_confirm0.2", "no_repair"]:
        m, lo, hi, p = paired(old[old.policy == pol], new[new.policy == pol], "task_success", rng)
        rows.append({"policy": pol, "no_readback": round(100 * old[old.policy == pol].task_success.mean(), 1),
                     "readback": round(100 * new[new.policy == pol].task_success.mean(), 1),
                     "delta": "%+.1f [%.1f, %.1f]" % (100 * m, 100 * lo, 100 * hi), "p": round(p, 4)})
    return pd.DataFrame(rows)


def table6(d):
    t = d.pivot_table(index="policy", columns="condition", values="task_success") * 100
    return t.reindex(ORDER).round(1)


def table4(new, logdir):
    """Task success from per_dialogue.csv, grouped by the voice and can-type trait in the logs.
    Both traits are fixed per (goal, seed), so they join on (seed, dialogue_id)."""
    files = glob.glob(str(Path(logdir) / "eval_s*_*" / "dialogues.jsonl"))
    if not files:
        print(f"\n(Table 4 skipped: no {logdir}/eval_s*_*/dialogues.jsonl)")
        return None
    rows = [json.loads(l) for f in files for l in open(f, encoding="utf8") if l.strip()]
    traits = (pd.DataFrame(rows)[["seed", "dialogue_id", "voice", "can_type"]]
              .drop_duplicates(["seed", "dialogue_id"]))
    d = new.merge(traits, on=["seed", "dialogue_id"], how="left")
    d["accent"] = d.voice.str[0].map({"a": "American", "b": "British"})
    d["gender"] = d.voice.str[1].map({"f": "female", "m": "male"})
    d["typing"] = d.can_type.map({True: "can type", False: "cannot type"})
    pols = {"no_repair": "no rep.", "U2R": "U2R60", "U2R_Cw120": "U2R120", "typed_input": "typed"}
    d = d[d.policy.isin(pols)]
    out = []
    for g in ["typing", "accent", "gender"]:
        t = d.pivot_table(index=g, columns="policy", values="task_success", aggfunc="mean") * 100
        n = d[d.policy == "U2R"].groupby(g).size().rename("n")
        out.append(pd.concat([n, t[list(pols)].rename(columns=pols).round(1)], axis=1))
    return pd.concat(out)

LABEL = {"no_repair": "no repair", "always_confirm": "always confirm", "always_spell": "always spell",
         "always_type": "always type", "typed_input": "typed input", "raw_conf_confirm": "conf→confirm",
         "raw_conf_threshold": "conf→type", "phat_confirm0.2": "p̂→confirm", "U2R_Cw30": "U2R Cw=30",
         "U2R": "U2R Cw=60", "U2R_Cw120": "U2R Cw=120", "U2R_notype": "U2R no-type"}


def color(pol):
    if pol.startswith("U2R"):
        return "#1f6fd1"
    if pol in ("raw_conf_confirm", "raw_conf_threshold", "phat_confirm0.2"):
        return "#e8692a"
    return "#11a57c" if pol == "typed_input" else "#777777"


def figures(t2, outdir):
    """Figure 2 (success vs effort, 95% CIs) and Figure 3 (realised cost vs Cw)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outdir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 4))
    for _, r in t2.iterrows():
        lo, hi = (float(v) for v in r["CI"].strip("[]").split(","))
        ax.errorbar(r.effort_s, r.success, yerr=[[r.success - lo], [hi - r.success]],
                    fmt="o", color=color(r.policy), capsize=2)
        if r.policy != "U2R_notype":
            ax.annotate(LABEL[r.policy], (r.effort_s, r.success), xytext=(4, 3),
                        textcoords="offset points", fontsize=7)
    ax.set_xlabel("repair effort per dialogue (customer s)")
    ax.set_ylabel("task success (%)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "success_vs_effort.png", dpi=200)

    fig, ax = plt.subplots(figsize=(6, 4))
    cw = np.linspace(0, 150, 151)
    t = t2.set_index("policy")
    for pol, style in [("no_repair", "-"), ("always_confirm", "-"), ("phat_confirm0.2", "-"),
                       ("raw_conf_confirm", "--")]:
        ax.plot(cw, t.loc[pol, "effort_s"] + cw * t.loc[pol, "wrong_commits/dlg"], style, label=LABEL[pol])
    for pol, c in [("U2R_Cw30", 30), ("U2R", 60), ("U2R_Cw120", 120)]:
        ax.plot(c, t.loc[pol, "effort_s"] + c * t.loc[pol, "wrong_commits/dlg"], "o", color="#1f6fd1",
                label="U2R run at that Cw" if c == 30 else None)
    ax.set_xlabel("Cw: price of a wrong commit (s)")
    ax.set_ylabel("realised cost per dialogue (s)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir / "cost_vs_cw.png", dpi=200)
    print(f"\nFigures 2 and 3 written to {outdir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--new", default=ROOT / "results_readback/per_dialogue.csv")
    ap.add_argument("--old", default=ROOT / "results_final/per_dialogue.csv")
    ap.add_argument("--logs", default=ROOT / "logs_final", help="final-run eval logs, for Table 4")
    ap.add_argument("--figs", default=ROOT / "figs_readback", type=Path, help="where Figures 2 and 3 go")
    a = ap.parse_args()
    pd.set_option("display.width", 200, "display.max_columns", 20)
    rng = np.random.default_rng(0)
    new, old = load(a.new), load(a.old)
    t2 = table2(new, rng)
    print("Table 2: policies pooled over the four held-out conditions\n", t2.to_string(index=False))
    figures(t2, a.figs)
    print("\nTable 3: spelling read-back ablation (task success %)\n", table3(new, old, rng).to_string(index=False))
    print("\nTable 6: task success (%) per condition\n", table6(new).to_string())
    t4 = table4(new, a.logs)
    if t4 is not None:
        print("\nTable 4: task success (%) by user group\n", t4.to_string())


if __name__ == "__main__":
    main()
