"""Collect fan-out ablation: Collect without replay (1 or 5 entities shown per slot) against the main run.

Variants: main = fan-out with Predict; A = --no-collect_fanout; B = A + --n_representatives 5. --with_replay adds the run
with fan-out over G_inc only, which is kept out of the paper (thesis/experiments.md, "Ablation fan-out của Collect").
Hits use exact McNemar, per-question Precision/Recall/F1 differences use a paired bootstrap 95% CI (seed 0), all paired
by question id. Step counts come from the .jsonl records.

Run from the repo root: C:/Users/MTBH/anaconda3/envs/hybkgqa/python.exe scripts/fanout_ablation/compare_fanout.py
"""
import json
import re
import sys

sys.path.insert(0, ".")
import numpy as np
from scipy.stats import binomtest
from evaluation import evaluate, load_predictions

P = "results/gpt-4o-mini/{0}/1_5_3_0.0_test_predictions_{1}.json"
RUNS = {
    "family": {"A": "20261216_102936", "B": "20261216_110100", "replay": "20261109_155332", "main": "20261126_104036"},
    "fb15k_237": {"A": "20261216_112031", "B": "20261216_124343", "replay": "20261109_164147", "main": "20261126_110356"},
}
PAIRS = [("A", "main"), ("B", "main"), ("B", "A")]
if "--with_replay" in sys.argv:
    PAIRS += [("A", "replay"), ("B", "replay")]
else:
    for runs in RUNS.values():
        del runs["replay"]
BINS = [(1, 1), (2, 5), (6, 15), (16, 10 ** 9)]


def steps(path):
    out = {}
    for r in map(json.loads, open(path + "l", encoding="utf-8")):
        acts = [x["action"] or "" for x in r["records"]]
        proposed = [x["e_current"] for x in r["records"] if "e_current" in x]
        out[str(r["index"])] = dict(
            n=len(acts), error=bool(r["error"]), repropose=len(proposed) > len(set(proposed)),
            finish=any("Finish" in a for a in acts), collect=any(re.search(r"Collect(ed)?\[", a) for a in acts),
            named=len({e for x in r["records"] for c in x.get("collect", []) for e in [c["entity"]]}))
    return out


for ds, runs in RUNS.items():
    E = {k: {str(e.index): e for e in load_predictions(P.format(ds, t))} for k, t in runs.items()}
    S = {k: steps(P.format(ds, t)) for k, t in runs.items()}
    ids = sorted(E["main"])
    assert all(set(ids) == set(e) for e in E.values()), "runs cover different question ids"
    V = {k: {m: np.array([float(getattr(E[k][i], m)) for i in ids])
             for m in ("hits_any", "hits_hard", "precision", "recall", "f1_score")} for k in runs}
    size = np.array([len(E["main"][i].answers | E["main"][i].hard_answer) for i in ids])
    print(f"\n=== {ds}, n={len(ids)}, gold size median {np.median(size):.0f}")
    for k, t in runs.items():
        m, s = evaluate(P.format(ds, t)), list(S[k].values())
        mean = lambda f: np.mean([x[f] for x in s])
        print(f"{k:7s} {t} " + " ".join(f"{x}={m[x]:.3f}" for x in ("Hits@Any", "Hits@Hard", "Precision", "Recall", "F1"))
              + f" | err {sum(x['error'] for x in s)} steps {mean('n'):.2f} repropose {mean('repropose'):.2f}"
              f" no-Finish {mean('finish') and 1 - mean('finish'):.2f} no-Collect {1 - mean('collect'):.3f}"
              f" named {mean('named'):.2f} |pred| {np.mean([len(E[k][i].prediction or ()) for i in ids]):.2f}")
    rng = np.random.default_rng(0)
    boot = rng.integers(0, len(ids), (10000, len(ids)))
    for a, b in PAIRS:
        line = [f"{a} - {b}:"]
        for m in ("hits_any", "hits_hard"):
            x, y = V[a][m], V[b][m]
            n10, n01 = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
            p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
            line.append(f"{m} {a}-only {n10}/{b}-only {n01} p={p:.2g}")
        for m in ("precision", "recall", "f1_score"):
            d = V[a][m] - V[b][m]
            lo, hi = np.percentile(d[boot].mean(1), [2.5, 97.5])
            line.append(f"{m} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
        print("  " + " | ".join(line))
    print("  by gold size (Recall / F1 / Precision):")
    for lo, hi in BINS:
        sel = (size >= lo) & (size <= hi)
        if sel.any():
            print(f"   {lo}-{hi if hi < 10 ** 9 else 'max'} n={sel.sum()}: " + "  ".join(
                f"{k} {V[k]['recall'][sel].mean():.3f}/{V[k]['f1_score'][sel].mean():.3f}/{V[k]['precision'][sel].mean():.3f}"
                for k in runs))
