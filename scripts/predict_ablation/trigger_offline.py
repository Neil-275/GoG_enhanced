"""Offline estimate of the 'Predict only on empty slots' trigger from main-run trajectories.

1. Fire rate: share of Propose slots (and of Propose calls / questions) whose (r, d) slot at e_current
   has no observed edge in G_inc -> the GNN calls the trigger would keep.
2. Hard-hit attribution: a hard answer in the prediction counts as GNN-derived when it is in some
   Collect log's predicted_scores (best path uses a predicted edge). For 1-hop paths we check whether
   the root's slot is empty in G_inc: empty -> trigger keeps the hit, non-empty -> trigger loses it.

The result is a floor, not a forecast: a real trigger run can reroute and recover some lost hits.
Result 2026-11-27: empty slots 19% (family) / 17% (fb15k); trigger keeps 15/126 and 121/301 GNN-derived hard
hits; floor Hits@Hard 0.13 / 0.37. Measured runs (2026-11-29): 0.167 / 0.493.

Run from the repo root: C:/Users/MTBH/anaconda3/envs/hybkgqa/python.exe scripts/predict_ablation/trigger_offline.py
"""
import json, sys
from collections import defaultdict

RUNS = {
    "family": ("results/gpt-4o-mini/family/1_5_3_0.0_test_predictions_20261126_104036.jsonl",
               "brink_dataset/family/knowledge_graph_incomplete.tsv"),
    "fb15k_237": ("results/gpt-4o-mini/fb15k_237/1_5_3_0.0_test_predictions_20261126_110356.jsonl",
                  "brink_dataset/fb15k_237/private_id/knowledge_graph_incomplete.tsv"),
}


def load_graph(path):
    out, inc = defaultdict(set), defaultdict(set)
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 3:
                continue
            h, r, t = (p.strip('"') for p in parts)
            out[(h, r)].add(t)
            inc[(t, r)].add(h)
    return out, inc


def has_observed(g, e, r, d):
    out, inc = g
    return bool((out if d == "outgoing" else inc).get((str(e), r)))


for name, (run, kg) in RUNS.items():
    g = load_graph(kg)
    dirs = set()
    n_q = n_prop = n_slot = n_empty = 0
    prop_with_empty = q_with_empty = 0
    hard_hit = 0
    attr = defaultdict(int)
    for line in open(run, encoding="utf-8"):
        r = json.loads(line)
        n_q += 1
        q_fire = False
        for rec in r["records"]:
            pp = rec.get("prob_propose")
            if pp:
                n_prop += 1
                any_empty = False
                for s in pp["slots"]:
                    dirs.add(s["direction"])
                    n_slot += 1
                    if not has_observed(g, rec["e_current"], s["relation"], s["direction"]):
                        n_empty += 1
                        any_empty = True
                prop_with_empty += any_empty
                q_fire |= any_empty
        q_with_empty += q_fire

        pred = set(map(str, r.get("prediction") or []))
        hard = set(map(str, r.get("hard_answer") or []))
        hits = pred & hard
        if not hits:
            continue
        hard_hit += 1
        # attribution of the question's hard hit (any hard answer)
        status = "observed_path"
        for rec in r["records"]:
            for c in rec.get("collect") or []:
                ps = c.get("predicted_scores") or {}
                if hits & set(ps):
                    path = c.get("path") or []
                    if len(path) == 1:
                        rel, d = path[0]
                        status = ("gnn_slot_empty(kept)" if not has_observed(g, c["root"], rel, d)
                                  else "gnn_slot_present(lost)")
                    else:
                        status = f"gnn_multihop({len(path)})"
                    break
                if c.get("entity") in hits and not c.get("fan_out", True):
                    status = "single_collect_fallback"
            if status != "observed_path":
                break
        attr[status] += 1

    print(f"== {name}  (directions seen: {sorted(dirs)})")
    print(f"questions {n_q}, Propose calls {n_prop}, slots {n_slot}")
    print(f"empty slots (GNN kept under trigger): {n_empty}/{n_slot} = {n_empty/n_slot:.3f}")
    print(f"Propose calls with >=1 empty slot: {prop_with_empty}/{n_prop} = {prop_with_empty/n_prop:.3f}")
    print(f"questions with >=1 empty slot anywhere: {q_with_empty}/{n_q} = {q_with_empty/n_q:.3f}")
    print(f"hard hits {hard_hit} (Hits@Hard {hard_hit/n_q:.3f}); attribution:")
    for k, v in sorted(attr.items(), key=lambda kv: -kv[1]):
        print(f"   {k:28s} {v:4d}  ({v/n_q:.3f} of questions)")
