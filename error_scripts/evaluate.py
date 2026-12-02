"""
evaluate.py — single entry point of the measurement layer: reads the team's standard logs and writes every error table in the paper.

    python evaluate.py --runs logs/eval_s0_music10 logs/eval_s1_music10 ... \
                       --slots logs/eval_all/eval_slots.jsonl --out results/

  --runs   run folders written by run_agent.py; dialogue-level metrics come from each folder's
           dialogues.jsonl, i.e. run_agent's own scoring (assistant_agent/scoring.py, values.py
           matching; task_success = joint goal correct and the user said [DONE])
  --slots  one row per slot, with at least y, error_type, condition, dialogue_id, p_hat; p_llm is evaluated too when present (RQ4)
  --turns/--goals  legacy: re-derive dialogue metrics from turn logs. Not recommended: it uses a
           different normalizer than run_agent and undercounts task success.
Outputs:
  episode_summary.csv      condition x policy (plus pooled ALL with --runs): task success, wrong commits,
                           effort, ... (with 95% dialogue-level CI)
  first_error_km.csv       Kaplan-Meier curves of turns to first error per condition x policy
  policy_tests.csv         per condition (and pooled with --runs) x metric: paired difference U2R - baseline,
                           permutation p, Holm correction per (condition, metric), verdict
                           "U2R better / U2R worse / n.s." (higher success, lower errors/effort = better)
  estimate_error.csv       per condition: ECE/Brier/AUROC... of p_hat (and p_llm), with a CI for ECE,
                           on the no_repair rows only (--estimate-policy) so no heard value is counted twice
  estimate_by_type.csv     AUROC per error type
  mistake_types.csv        share of each error type per condition
  reliability_<cond>.png   reliability diagrams
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

import calibration_metrics as cm
import episode_metrics as em
from stats_tests import cluster_bootstrap, holm, paired_bootstrap, paired_permutation

METRICS = ["task_success", "jga", "wrong_commit_rate", "effort_s"]
HIGHER_IS_BETTER = {"task_success": True, "jga": True, "wrong_commit_rate": False, "effort_s": False}


def episode_tables(turns: pd.DataFrame, goals: dict, out: str, ref_policy: str = "U2R", B: int = 1000):
    dlg = em.per_dialogue(turns, goals)
    dlg.to_csv(f"{out}/per_dialogue.csv", index=False)
    rows = []
    for (c, p), g in dlg.groupby(["condition", "policy"]):
        r = {"condition": c, "policy": p, "n_dialogues": g.dialogue_id.nunique()}
        for m in METRICS:
            est, lo, hi = cluster_bootstrap(g, lambda d, m=m: d[m].mean(), B=B)
            r.update({m: est, f"{m}_lo": lo, f"{m}_hi": hi})
        rows.append(r)
    pd.DataFrame(rows).to_csv(f"{out}/episode_summary.csv", index=False)

    km = [em.km_survival(g.first_error_turn, g.n_turns).assign(condition=c, policy=p)
          for (c, p), g in dlg.groupby(["condition", "policy"])]
    if km:
        pd.concat(km).to_csv(f"{out}/first_error_km.csv", index=False)

    # paired comparison: align the same (dialogue, seed) across policies. diff = ref - other;
    # one Holm family per (condition, metric), over the baselines.
    tests = []
    for c, g in dlg.groupby("condition"):
        for m in METRICS:
            piv = g.pivot_table(index=["dialogue_id", "seed"], columns="policy", values=m)
            if ref_policy not in piv:
                continue
            pv, ci = {}, {}
            for p in piv.columns.drop(ref_policy):
                pair = piv[[ref_policy, p]].dropna()
                ci[p] = paired_bootstrap(pair[ref_policy].to_numpy(), pair[p].to_numpy())
                pv[p] = paired_permutation(pair[ref_policy].to_numpy(), pair[p].to_numpy())
            for p, h in holm(pv).items():
                better = ci[p][0] > 0 if HIGHER_IS_BETTER[m] else ci[p][0] < 0
                verdict = (f"{ref_policy} better" if better else f"{ref_policy} worse") if h["reject"] else "n.s."
                tests.append({"condition": c, "vs": p, "metric": m, "diff": ci[p][0],
                              "lo": ci[p][1], "hi": ci[p][2], **h, "verdict": verdict})
    pd.DataFrame(tests).to_csv(f"{out}/policy_tests.csv", index=False)
    return dlg

RUN_METRICS = ["task_success", "n_wrong_commits", "effort_s", "slot_accuracy", "n_turns"]
TEST_METRICS = ["task_success", "n_wrong_commits", "effort_s"]
HIGHER_IS_BETTER.update({"n_wrong_commits": False, "slot_accuracy": True})


def load_runs(dirs: list[str]) -> pd.DataFrame:
    """Per-dialogue scores that run_agent already computed (dialogues.jsonl in each run folder)."""
    dfs = [pd.read_json(os.path.join(d, "dialogues.jsonl"), lines=True) for d in dirs]
    dlg = pd.concat(dfs, ignore_index=True)
    snr = dlg["snr_db"] if "snr_db" in dlg else pd.Series([None] * len(dlg))
    dlg["condition"] = [f"{c}_{int(s)}" if pd.notna(s) else c for c, s in zip(dlg["condition"], snr)]
    dlg["task_success"] = dlg["task_success"].astype(float)
    dlg["effort_s"] = dlg["total_effort_s"]
    # one cluster = one simulated user (goal) in one seed; the same key pairs dialogues across policies
    dlg["pair_key"] = dlg["seed"].astype(str) + "|" + dlg["goal_seed"].astype(str)
    return dlg


def _mean_ci(g: pd.DataFrame, m: str, cluster: str, B: int, seed: int = 0):
    """Cluster bootstrap 95% CI of a mean (fast path: resample cluster sums and counts)."""
    agg = g.groupby(cluster)[m].agg(["sum", "count"])
    s, n = agg["sum"].to_numpy(float), agg["count"].to_numpy(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(B, len(s)))
    means = s[idx].sum(1) / n[idx].sum(1)
    return s.sum() / n.sum(), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run_tables(dlg: pd.DataFrame, out: str, ref_policy: str = "u2r", B: int = 1000):
    dlg.to_csv(f"{out}/per_dialogue.csv", index=False)
    pooled = pd.concat([dlg, dlg.assign(condition="ALL")], ignore_index=True)

    rows = []
    for (c, p), g in pooled.groupby(["condition", "policy"]):
        r = {"condition": c, "policy": p, "n_dialogues": len(g)}
        for m in RUN_METRICS:
            est, lo, hi = _mean_ci(g, m, "pair_key", B)
            r.update({m: est, f"{m}_lo": lo, f"{m}_hi": hi})
        rows.append(r)
    pd.DataFrame(rows).to_csv(f"{out}/episode_summary.csv", index=False)

    if "turns_to_first_error" in dlg:
        km = [em.km_survival(list(g.turns_to_first_error), list(g.n_turns)).assign(condition=c, policy=p)
              for (c, p), g in dlg.groupby(["condition", "policy"])]
        if km:
            pd.concat(km).to_csv(f"{out}/first_error_km.csv", index=False)

    tests = []
    for c, g in pooled.groupby("condition"):
        key = ["pair_key", "condition"] if c == "ALL" else ["pair_key"]
        for m in TEST_METRICS:
            piv = g.pivot_table(index=key, columns="policy", values=m)
            if ref_policy not in piv:
                continue
            pv, ci = {}, {}
            for p in piv.columns.drop(ref_policy):
                pair = piv[[ref_policy, p]].dropna()
                a_, b_ = pair[ref_policy].to_numpy(), pair[p].to_numpy()
                ci[p] = (*paired_bootstrap(a_, b_, B=B), len(pair))
                pv[p] = paired_permutation(a_, b_, B=B)
            for p, h in holm(pv).items():
                better = ci[p][0] > 0 if HIGHER_IS_BETTER[m] else ci[p][0] < 0
                verdict = (f"{ref_policy} better" if better else f"{ref_policy} worse") if h["reject"] else "n.s."
                tests.append({"condition": c, "metric": m, "vs": p, "n_pairs": ci[p][3],
                              "diff": ci[p][0], "lo": ci[p][1], "hi": ci[p][2], **h, "verdict": verdict})
    pd.DataFrame(tests).to_csv(f"{out}/policy_tests.csv", index=False)

    allrows = pd.DataFrame(rows).query("condition == 'ALL'")
    print(f"{'policy':16s} {'n':>5s} {'success':>16s} {'wrong/dlg':>10s} {'effort s':>9s} {'turns':>6s}")
    for r in allrows.itertuples():
        print(f"{r.policy:16s} {r.n_dialogues:5d} {100*r.task_success:5.1f}% "
              f"[{100*r.task_success_lo:3.0f}-{100*r.task_success_hi:3.0f}] "
              f"{r.n_wrong_commits:10.2f} {r.effort_s:9.1f} {r.n_turns:6.1f}")
    return dlg


def estimate_tables(slots: pd.DataFrame, out: str, B: int = 1000, policy: str | None = "no_repair"):
    # Every policy hears the same opening turns, so pooling the policies counts each heard
    # value up to 12 times and makes the CIs too narrow. Score one policy's rows only;
    # no_repair never changes the dialogue, so its rows are the natural sample.
    if policy and "policy" in slots and policy in set(slots.policy):
        slots = slots[slots.policy == policy]
        print(f"estimate tables: {policy} rows only (n={len(slots)})")
    pd.crosstab(slots.condition, slots.error_type, normalize="index").to_csv(f"{out}/mistake_types.csv")
    scores = [s for s in ("p_hat", "p_llm") if s in slots]
    rows, by_type = [], []
    for c, g in slots.groupby("condition"):
        for s in scores:
            gg = g.dropna(subset=[s])
            rep = cm.full_report(gg.y, gg[s])
            _, lo, hi = cluster_bootstrap(gg, lambda d, s=s: cm.ece(d.y, d[s]), B=B)
            rows.append({"condition": c, "score": s, **rep, "ece_lo": lo, "ece_hi": hi})
            for t, v in cm.per_error_type_auroc(gg.y, gg[s], gg.error_type).items():
                by_type.append({"condition": c, "score": s, "error_type": t, **v})
            cm.plot_reliability(gg.y, gg[s], f"{out}/reliability_{c}_{s}.png", title=f"{c} · {s}")
    pd.DataFrame(rows).to_csv(f"{out}/estimate_error.csv", index=False)
    pd.DataFrame(by_type).to_csv(f"{out}/estimate_by_type.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", help="run folders with dialogues.jsonl (recommended)")
    ap.add_argument("--turns")
    ap.add_argument("--goals")
    ap.add_argument("--slots")
    ap.add_argument("--out", default="results")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--ref", default=None,
                    help="policy the paired tests compare against every other one (default: u2r with --runs, U2R with --turns)")
    ap.add_argument("--estimate-policy", default="no_repair",
                    help="score p_hat / p_llm on this policy's slot rows only ('' = all rows)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.runs:
        run_tables(load_runs(a.runs), a.out, ref_policy=a.ref or "u2r", B=a.B)
    elif a.turns:
        print("WARNING: --turns re-derives success with a different normalizer than run_agent; prefer --runs")
        episode_tables(pd.read_json(a.turns, lines=True), json.load(open(a.goals)), a.out,
                       ref_policy=a.ref or "U2R", B=a.B)
    if a.slots:
        estimate_tables(pd.read_json(a.slots, lines=True), a.out, B=a.B, policy=a.estimate_policy or None)
    print("wrote", sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
