"""Sensitivity of agent results to test questions whose gold edge was a GNN training query.

The brink_only GNN (notebooks/convert_brink_2_link_pred.ipynb) trains on the removed q -> hard edges of BRINK train
questions and de-duplicates against val/test by identical triple only. For some test questions, the removed edge in
the reverse direction (hard -> q) is such a training query. This script lists those questions ("leaked") and recomputes
the metrics of evaluation.py on all questions and on the rest ("clean"), plus exact McNemar against the main run.

Run from the repo root: python scripts/gnn_leak/leak_sensitivity.py
"""
import json
from ast import literal_eval

import pandas as pd
from scipy.stats import binomtest

from evaluation import load_predictions

DATASETS = {
    "family": ("brink_dataset/family", "family"),
    "fb15k_237": ("brink_dataset/fb15k_237/private_id", "fb15k_237"),
}
RUNS = {  # first entry is the main run (comparison baseline); see thesis/experiments.md, "Dữ liệu train của GNN trùng cạnh gold"
    "family": {
        "main (always)": "20261126_104036", "predict trigger": "20261129_190752",
        "predict off": "20261129_193357", "no collect_predict": "20261109_155332",
        "prior pretrain": "20261204_082910", "prior none": "20261204_080649",
    },
    "fb15k_237": {
        "main (always)": "20261126_110356", "predict trigger": "20261129_195857",
        "predict off": "20261129_211800", "no collect_predict": "20261109_164147",
        "prior pretrain": "20261203_213632", "prior none": "20261203_145217",
    },
}


def relation_key(dataset, relation):
    """GNN files drop family's `_of` suffix (CLAUDE.md, two id spaces)."""
    return relation.split("_")[0] if dataset == "family" else relation


def leaked_ids(dataset):
    brink_dir, lp_dir = DATASETS[dataset]
    read = lambda p: pd.read_csv(p, sep="\t", header=None, dtype=str)
    inc = set(map(tuple, read(f"{brink_dir}/knowledge_graph_incomplete.tsv").values))
    com = set(map(tuple, read(f"{brink_dir}/knowledge_graph_complete.tsv").values))
    dropped = [(h, relation_key(dataset, r), t) for h, r, t in com - inc]
    by_pair = {}
    for h, r, t in dropped:
        by_pair.setdefault(frozenset((h, t)), []).append((h, r, t))
    train = set(map(tuple, read(f"data_for_LP/id_processed/{lp_dir}/train_brink.txt").values))
    test = pd.read_csv(f"{brink_dir}/test.tsv", sep="\t", dtype={"id": str})
    out = set()
    for row in test.to_dict(orient="records"):
        e, h = str(literal_eval(row["q_entity"])[0]), str(literal_eval(row["hard_answer"])[0])
        if any(edge in train for edge in by_pair.get(frozenset((e, h)), [])):
            out.add(str(row["id"]))
    return out, len(test)


def scores(entries):
    """{id: (hits_any, hits_hard, f1)}; an empty prediction scores 0, as in evaluation.evaluate."""
    out = {}
    for x in entries:
        ok = bool(x.prediction)
        out[str(x.index)] = (ok and x.hits_any, ok and x.hits_hard, x.f1_score if ok else 0.0)
    return out


def mean(values):
    return sum(values) / len(values) if values else float("nan")


def mcnemar(a, b, ids, k):
    only_a = sum(1 for i in ids if a[i][k] and not b[i][k])
    only_b = sum(1 for i in ids if b[i][k] and not a[i][k])
    p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return only_a, only_b, p


def main():
    report = {}
    for dataset, runs in RUNS.items():
        leaked, n = leaked_ids(dataset)
        loaded = {name: scores(load_predictions(
            f"results/gpt-4o-mini/{dataset}/1_5_3_0.0_test_predictions_{ts}.json")) for name, ts in runs.items()}
        main_name = next(iter(runs))
        ids_all = sorted(loaded[main_name])
        ids_clean = [i for i in ids_all if i not in leaked]
        ids_leak = [i for i in ids_all if i in leaked]
        print(f"\n== {dataset}: {len(leaked)} leaked of {n} test questions; clean {len(ids_clean)}")
        print(f"{'run':20s} {'Hard all':>8s} {'Hard clean':>10s} {'Hard leaked':>11s} {'Any all':>8s} {'Any clean':>9s}"
              f" {'F1 all':>7s} {'F1 clean':>8s}   McNemar Hard vs main: all | clean")
        report[dataset] = {"leaked_ids": sorted(leaked), "runs": {}}
        for name, s in loaded.items():
            assert set(s) == set(ids_all), f"{dataset} {name}: question ids differ from the main run"
            col = lambda ids, k: mean([s[i][k] for i in ids])
            row = {"hard_all": col(ids_all, 1), "hard_clean": col(ids_clean, 1), "hard_leaked": col(ids_leak, 1),
                   "any_all": col(ids_all, 0), "any_clean": col(ids_clean, 0),
                   "f1_all": col(ids_all, 2), "f1_clean": col(ids_clean, 2)}
            mc = ""
            if name != main_name:
                a_all = mcnemar(loaded[main_name], s, ids_all, 1)
                a_cln = mcnemar(loaded[main_name], s, ids_clean, 1)
                row["mcnemar_hard_all"], row["mcnemar_hard_clean"] = a_all, a_cln
                mc = f"{a_all[0]}/{a_all[1]} p={a_all[2]:.1e} | {a_cln[0]}/{a_cln[1]} p={a_cln[2]:.1e}"
            report[dataset]["runs"][name] = row
            print(f"{name:20s} {row['hard_all']:8.3f} {row['hard_clean']:10.3f} {row['hard_leaked']:11.3f}"
                  f" {row['any_all']:8.3f} {row['any_clean']:9.3f} {row['f1_all']:7.3f} {row['f1_clean']:8.3f}   {mc}")
    with open("results/gnn_leak_sensitivity.json", "w") as f:
        json.dump(report, f, indent=1)
    print("\nwrote results/gnn_leak_sensitivity.json")


if __name__ == "__main__":
    main()
