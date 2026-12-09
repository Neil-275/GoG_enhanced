# Relation-prior agent ablation (thesis/experiments.md, "Relation prior ba tầng"). Run from the repo root.
"""Paired tests for the agent-level prior ablation: McNemar / Wilcoxon, bootstrap CI95 of the difference, Holm correction."""
import sys, numpy as np
sys.path.insert(0, ".")
from evaluation import load_predictions
from scipy.stats import binomtest, wilcoxon
STEM = {"fb15k_237": "test", "family": "test", "wikidata5m": "test_subset_500"}
RUNS = {"fb15k_237": {"finetune": "20261126_110356", "pretrain": "20261203_213632", "noprior": "20261203_145217"},
        "family": {"finetune": "20261126_104036", "pretrain": "20261204_082910", "noprior": "20261204_080649"},
        "wikidata5m": {"finetune": "20261203_065730", "pretrain": "20261204_045417", "noprior": "20261204_031405"}}
rng = np.random.default_rng(0)
for ds, runs in RUNS.items():
    ev = {k: {str(p.index): p for p in load_predictions(f"results/gpt-4o-mini/{ds}/1_5_3_0.0_{STEM[ds]}_predictions_{t}.json")} for k, t in runs.items()}
    ids = sorted(ev["finetune"]); rows = []
    for a, b in [("finetune", "pretrain"), ("pretrain", "noprior"), ("finetune", "noprior")]:
        for m, f in [("Hits@Any", lambda p: float(p.hits_any)), ("Hits@Hard", lambda p: float(p.hits_hard)), ("F1", lambda p: p.f1_score)]:
            d = np.array([f(ev[a][i]) - f(ev[b][i]) for i in ids])
            if m == "F1": p = wilcoxon(d).pvalue
            else:
                x, y = int((d > 0).sum()), int((d < 0).sum()); p = binomtest(x, x + y).pvalue
            bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
            rows.append([f"{a} - {b}", m, d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), p])
    # Holm over the 9 tests of this dataset
    order = np.argsort([r[5] for r in rows]); k = len(rows); adj = [0] * k; run = 0
    for rank, j in enumerate(order):
        run = max(run, min(1, (k - rank) * rows[j][5])); adj[j] = run
    print(f"\n== {ds} (n={len(ids)}) ==")
    for r, h in zip(rows, adj):
        print(f"{r[0]:22s} {r[1]:9s} diff {r[2]*100:+5.1f} pts  CI95 [{r[3]*100:+5.1f}, {r[4]*100:+5.1f}]  p={r[5]:.2g}  Holm p={h:.2g}  {'SIG' if h < 0.05 else ''}")
