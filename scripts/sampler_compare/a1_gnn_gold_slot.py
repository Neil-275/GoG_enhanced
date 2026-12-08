"""Experiment 3, part A1 (full test, 2026-12-08 rule): GNN quality given the correct slot(s), local push vs matrix.

    python scripts/sampler_compare/a1_gnn_gold_slot.py --dataset family --sampler localpush

Every test question is used. Its correct slots are the edges of G_complete - G_inc between q_entity and the (single) hard
answer, in either direction: (r, outgoing) for q -> hard, (r, incoming) for hard -> q. The GNN (checkpoint from
gnn_config.py, same for both samplers) predicts on every correct slot with known=False; a question's rank is the
best rank of the hard answer across its correct slots.

  mrr@10, hit@k   from each slot's top-10 list, a rank above 10 counts 0 (the eval bundle's definition)
  mrr (full)      over every candidate of the subgraph
  coverage        hard answer is a node of the sampled subgraph (eval_pipeline.subgraph_stats); the subgraph
                  depends on q_entity only, not on the slot
  nodes, edges    size of that subgraph
Metrics are reported for all questions and for the subset with exactly one correct slot.

The matrix sampler writes a fresh cache for the test question entities under
results/sampler_compare/ppr_cache/<dataset>/ (the shared data_for_LP one has no namespace and is not read).
Output: results/sampler_compare/a1_<dataset>_<sampler>.json.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from ast import literal_eval
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import pandas as pd

from GoG.gnn_interface import OneShotInterface
from GoG.kg_interface import KGInterface
from GoG.prob_propose import sampler_signature
from notebooks.eval_pipeline import subgraph_stats
from relation_inference.baseline.pipeline import DATASET_DIRS

OUT_DIR = Path("results/sampler_compare")
HITS = (1, 3, 5, 10)


def git_state():
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    return {"commit": commit, "dirty": dirty}


def correct_slots(questions, drop_edges):
    """(case, q_entity, hard, [(relation, direction)]) for every question, any direction."""
    dropped = defaultdict(list)
    for h, r, t in zip(drop_edges["head"], drop_edges["relation"], drop_edges["tail"]):
        dropped[(str(h), str(t))].append(r)
    for case in questions.to_dict(orient="records"):
        q = str(literal_eval(case["q_entity"])[0])
        hards = [str(x) for x in literal_eval(case["hard_answer"])]
        assert len(hards) == 1, case["id"]
        hard = hards[0]
        slots = [(r, "outgoing") for r in dropped.get((q, hard), [])] + \
                [(r, "incoming") for r in dropped.get((hard, q), [])]
        yield case, q, hard, slots


def best(ranks):
    ranks = [r for r in ranks if r]
    return min(ranks) if ranks else None


def evaluate(gnn, questions, drop_edges):
    records = []
    for case, q, hard, slots in correct_slots(questions, drop_edges):
        per_slot = []
        for relation, direction in slots:
            top10 = gnn.predict_topk(q, relation, direction, k=10, known=False)
            full = gnn.predict_topk(q, relation, direction, k=10 ** 9, known=False)
            per_slot.append({"relation": relation, "direction": direction,
                             "rank_top10": top10.index(hard) + 1 if hard in top10 else None,
                             "rank_full": full.index(hard) + 1 if hard in full else None,
                             "n_candidates": len(full)})
        nodes, edges, inside = subgraph_stats(gnn, q, hard)
        records.append({"id": str(case["id"]), "q_entity": q, "hard": hard, "n_slots": len(slots),
                        "slots": per_slot,
                        "rank_top10": best(s["rank_top10"] for s in per_slot),
                        "rank_full": best(s["rank_full"] for s in per_slot),
                        "nodes": nodes, "edges": edges, "in_subgraph": bool(inside)})
    return records


def summarize(records):
    n = len(records)
    if not n:
        return {"n": 0}
    out = {"n": n,
           "mrr@10": sum(1 / r["rank_top10"] for r in records if r["rank_top10"]) / n,
           "mrr": sum(1 / r["rank_full"] for r in records if r["rank_full"]) / n}
    for k in HITS:
        c = sum(1 for r in records if r["rank_top10"] and r["rank_top10"] <= k)
        out[f"hit@{k}"] = {"count": c, "rate": c / n}
    c = sum(r["in_subgraph"] for r in records)
    out["coverage"] = {"count": c, "rate": c / n}
    for key in ("nodes", "edges"):
        vals = [r[key] for r in records]
        out[f"median_{key}"] = statistics.median(vals)
        out[f"mean_{key}"] = float(np.mean(vals))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=("family", "fb15k_237"))
    parser.add_argument("--sampler", required=True, choices=("localpush", "matrix"))
    args = parser.parse_args()
    started = time.time()

    kg = KGInterface(args.dataset, args={"build_nx_graphs": False})
    questions = pd.read_csv(f"{DATASET_DIRS[args.dataset]}/test.tsv", sep="\t")
    gnn = OneShotInterface(args.dataset, kg.n_ent, kg.n_rel, local_ppr=args.sampler == "localpush")
    if args.sampler == "matrix":
        gnn.cache_dir = str(OUT_DIR / "ppr_cache" / args.dataset) + "/"
        gnn.args.topic_entities = sorted({kg.entity2id[literal_eval(q)[0]] for q in questions["q_entity"]})
    t = time.time()
    gnn.assign_graph(kg)
    init_s = time.time() - t

    t = time.time()
    records = evaluate(gnn, questions, kg.drop_edges)
    test_s = time.time() - t
    dist = {"0": sum(r["n_slots"] == 0 for r in records), "1": sum(r["n_slots"] == 1 for r in records),
            ">1": sum(r["n_slots"] > 1 for r in records)}
    result = {"config": {"dataset": args.dataset, "sampler": args.sampler, "split": "test",
                         "sampler_signature": sampler_signature(gnn.args),
                         "n_samp_ent": gnn.args.n_samp_ent, "n_samp_edge": gnn.args.n_samp_edge,
                         "checkpoint": gnn.args.checkpoint, "ppr_cache": gnn.sampler.ppr_savePath,
                         "git": git_state()},
              "n_correct_slots": dist,
              "metrics": {"all": summarize(records),
                          "one_correct_slot": summarize([r for r in records if r["n_slots"] == 1])},
              "records": records,
              "seconds": {"sampler_init": init_s, "test": test_s, "total": time.time() - started}}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"a1_{args.dataset}_{args.sampler}.json"
    out.write_text(json.dumps(result, indent=1))
    m = result["metrics"]["all"]
    print(f"[{args.dataset} {args.sampler}] n {m['n']} slots {dist} MRR@10 {m['mrr@10']:.4f} MRR {m['mrr']:.4f} "
          + " ".join(f"Hit@{k} {m[f'hit@{k}']['count']}" for k in HITS)
          + f" coverage {m['coverage']['count']} nodes {m['median_nodes']} edges {m['median_edges']} "
          f"({result['seconds']['total']:.0f}s) -> {out}")


if __name__ == "__main__":
    main()
