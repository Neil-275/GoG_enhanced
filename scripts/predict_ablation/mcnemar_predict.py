"""Predict ablation table: metrics, GNN cost and paired exact McNemar against the main run, for all three KGs.

Hits come from evaluation.py's own PredictionEntry (load_predictions / evaluate on the postprocessed .json
files), paired by question id. McNemar = two-sided binomial test on the discordant pairs. Cost columns are
means over questions from the `cost` field of the .jsonl ("-" for runs recorded before cost existed).
Results are in thesis/experiments.md, "Predict tắt, theo trigger, luôn chạy".

Run from the repo root: C:/Users/MTBH/anaconda3/envs/hybkgqa/python.exe scripts/predict_ablation/mcnemar_predict.py
"""
import json
import sys

sys.path.insert(0, ".")
from scipy.stats import binomtest
from evaluation import evaluate, load_predictions

R = "results/gpt-4o-mini"
BASE = "always (main)"
RUNS = {
    "family": {
        BASE: f"{R}/family/1_5_3_0.0_test_predictions_20261126_104036.json",
        "trigger": f"{R}/family/1_5_3_0.0_test_predictions_20261129_190752.json",
        "off": f"{R}/family/1_5_3_0.0_test_predictions_20261129_193357.json",
        "no_collect_predict": f"{R}/family/1_5_3_0.0_test_predictions_20261109_155332.json",
    },
    "fb15k_237": {
        BASE: f"{R}/fb15k_237/1_5_3_0.0_test_predictions_20261126_110356.json",
        "trigger": f"{R}/fb15k_237/1_5_3_0.0_test_predictions_20261129_195857.json",
        "off": f"{R}/fb15k_237/1_5_3_0.0_test_predictions_20261129_211800.json",
        "no_collect_predict": f"{R}/fb15k_237/1_5_3_0.0_test_predictions_20261109_164147.json",
    },
    "wikidata5m": {  # test_subset_500, vast.ai 2026-12-03
        BASE: f"{R}/wikidata5m/1_5_3_0.0_test_subset_500_predictions_20261203_065730.json",
        "always (old 1117)": f"{R}/wikidata5m/1_5_3_0.0_test_subset_500_predictions_20261117_094402.json",
        "trigger": f"{R}/wikidata5m/1_5_3_0.0_test_subset_500_predictions_20261203_085602.json",
        "off": f"{R}/wikidata5m/1_5_3_0.0_test_subset_500_predictions_20261203_075153.json",
        "no_collect_predict": f"{R}/wikidata5m/1_5_3_0.0_test_subset_500_predictions_20261203_095207.json",
    },
}


def cost_cols(json_path):
    rs = [json.loads(line) for line in open(json_path + "l", encoding="utf-8")]
    n = len(rs)
    errors = sum(1 for r in rs if r.get("error"))
    if not rs[0].get("cost"):
        return f"{'-':>6s} {'-':>8s} {'-':>8s} {errors:4d}"
    c = [r["cost"] for r in rs]
    return (f"{sum(x['gnn']['calls'] for x in c) / n:6.2f} {sum(x['gnn']['time_s'] for x in c) / n:8.2f} "
            f"{sum(x['wall_s'] for x in c) / n:8.2f} {errors:4d}")


def mcnemar(base, other, metric):
    ids = sorted(base)
    assert set(ids) == set(other), "runs cover different question ids"
    b01 = sum(1 for i in ids if getattr(base[i], metric) and not getattr(other[i], metric))
    b10 = sum(1 for i in ids if getattr(other[i], metric) and not getattr(base[i], metric))
    p = binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
    return b01, b10, p, len(ids)


for ds, runs in RUNS.items():
    print(f"\n=== {ds}")
    print(f"{'variant':20s} {'Any':>6s} {'Hard':>6s} {'F1':>6s} {'GNN/q':>6s} {'GNN s/q':>8s} {'wall s/q':>8s} {'err':>4s}")
    entries = {}
    for name, path in runs.items():
        m = evaluate(path)
        entries[name] = {str(e.index): e for e in load_predictions(path)}
        print(f"{name:20s} {m['Hits@Any']:6.3f} {m['Hits@Hard']:6.3f} {m['F1']:6.3f} {cost_cols(path)}")
    for name, ent in entries.items():
        if name == BASE:
            continue
        for metric in ("hits_any", "hits_hard"):
            b01, b10, p, n = mcnemar(entries[BASE], ent, metric)
            print(f"  McNemar {name} vs main, {metric}: main-only {b01}, {name}-only {b10}, n={n}, exact p={p:.2e}")
