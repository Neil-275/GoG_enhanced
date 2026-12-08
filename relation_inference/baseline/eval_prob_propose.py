"""Evaluate the LLM-free probabilistic Propose (GoG/prob_propose.py) end to end, without the agent.

    python -m relation_inference.baseline.eval_prob_propose --dataset family --split test \
        [--prior_variant finetune|pretrain|noprior] [--no-local_ppr]

Prediction set per question = kept predicted entities (P(e) >= theta, at least the top one)
                              U the first `--n_observed` observed far ends of every selected slot.

Correct slots (decided 2026-12-08, every evaluation on the whole test set, no question filtering): a
(relation, direction) slot at q_entity is correct iff it matches an edge of G_complete - G_inc between q_entity and
a hard answer, in either direction (pipeline.Question.oracle). Reported on ALL questions:

  gold_any_direction:
    rd@1                 the top candidate slot is a correct slot
    correct_in_S         a correct slot is among the selected slots S
    hard_in_kept         a hard answer is among the kept predicted entities (after theta)
    n_slots, n_kept      mean |S| and mean number of kept predicted entities
    pred_MRR / pred_Hits@1  best rank of a hard answer in the full predicted ranking (before theta)
    n_correct_slots      distribution of the number of correct slots per question

  metrics (QA, on all questions, split by present / absent group): run_baseline's evaluation.py semantics,
      plus older diagnostics on the same oracle (oracle_in_C / oracle_in_S, top_p / rd@1, n_slots).

The earlier outgoing-only block (results/prob_propose_v2) was removed; do not compare its numbers with these.

Outputs go to <out_dir>/<dataset>/<split>_<variant>_<sampler>_{report,predictions}.json. The GNN pool cache
<out_dir>/<dataset>/predict_cache_<sampler>.pkl holds raw GNN scores per (entity, slot), so every prior
variant shares it.
"""
import argparse
import json
import pickle
import subprocess
from pathlib import Path

import numpy as np

from GoG.gnn_interface import OneShotInterface
from GoG.kg_interface import KGInterface
from GoG.prob_propose import (
    DATASETS,
    PRIOR_VARIANTS,
    ProbabilisticPropose,
    calibration_path,
    prior_model_path,
    sampler_name,
    sampler_signature,
)
from relation_inference.baseline import pipeline as P
from relation_inference.baseline import run_baseline as RB

EXTRA = ("pred_MRR", "pred_Hits@1", "oracle_in_C", "oracle_in_S", "top_p", "rd@1", "n_slots", "n_pred")
SPLITS = ("val", "test", "test_subset_500", "smoke_val")


def evaluate(prop: ProbabilisticPropose, questions, n_observed: int):
    qa_rows, extra_rows, gold_rows, records = [], [], [], []
    for q in questions:
        res = prop.propose_question(q)
        observed = res.observed(n_observed)
        kept = {e for e, _, _ in res.kept}
        pred = kept | {x for v in observed.values() for x in v}
        ranked = [e for e, _, _ in res.ranked]
        hard_ranks = [ranked.index(h) + 1 for h in q.hard if h in ranked]
        best = min(hard_ranks) if hard_ranks else None
        oracle = set(q.oracle)
        selected = {s.slot for s in res.slots}
        top_slot = prop.space.slot(*res.candidates[0][:2]) if res.candidates else None

        qa_rows.append(RB.qa_row(pred, q))
        extra_rows.append([
            1 / best if best else 0.0, float(best == 1),
            float(any(prop.space.slot(r, d) in oracle for r, d, _ in res.candidates)),
            float(bool(oracle & selected)),
            res.candidates[0][2] if res.candidates else 0.0,
            float(top_slot in oracle) if top_slot is not None else 0.0,
            len(res.slots), len(res.kept),
        ])
        gold_rows.append([
            float(top_slot in oracle) if top_slot is not None else 0.0, float(bool(oracle & selected)),
            float(bool(q.hard & kept)), len(res.slots), len(res.kept), 1 / best if best else 0.0, float(best == 1),
            len(oracle),
        ])
        records.append({
            "id": q.id, "question": q.question, "e_topic": q.e, "group": q.group,
            "prediction": sorted(pred), "ground_truth": sorted(q.answers), "ground_truth_entities": sorted(q.hard),
            "oracle_rd": [prop.space.name(s) for s in q.oracle],
            "n_present_slots": int(q.present.sum()),
            "candidates": [[r, d, round(p, 4)] for r, d, p in res.candidates],
            "slots": [{"rd": [s.relation, s.direction], "p": round(s.p, 4), "observed": observed[s.slot],
                       "gnn_top": [[e, round(p, 4)] for e, p in s.predicted]} for s in res.slots],
            "ranked": [[e, round(p, 4), list(prop.space.name(s))] for e, p, s in res.ranked],
            "kept": [e for e, _, _ in res.kept],
        })
    return np.array(qa_rows), np.array(extra_rows), np.array(gold_rows), records


def summarize_gold(rows: np.ndarray) -> dict:
    m = rows[:, :7].mean(axis=0)
    hits = rows[:, :3].sum(axis=0).astype(int)
    n_correct = rows[:, 7].astype(int)
    return {"n_questions": len(rows),
            "rd@1": m[0], "correct_in_S": m[1], "hard_in_kept": m[2],
            "rd@1_count": int(hits[0]), "correct_in_S_count": int(hits[1]), "hard_in_kept_count": int(hits[2]),
            "n_slots": m[3], "n_kept": m[4], "pred_MRR": m[5], "pred_Hits@1": m[6],
            "n_correct_slots": {"0": int((n_correct == 0).sum()), "1": int((n_correct == 1).sum()),
                                ">1": int((n_correct > 1).sum())}}


def git_state() -> dict:
    def run(*cmd):
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
    return {"commit": run("git", "rev-parse", "HEAD"), "dirty": bool(run("git", "status", "--porcelain"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--split", default="test", choices=SPLITS)
    parser.add_argument("--prior_variant", default="finetune", choices=PRIOR_VARIANTS)
    parser.add_argument("--local_ppr", action=argparse.BooleanOptionalAction, default=True,
                        help="GNN sampler; on by default, as the agent's main config")
    parser.add_argument("--max_slots", type=int, default=3, help="as --max_selected_relations in GoG")
    parser.add_argument("--k_predict", type=int, default=3, help="as --predict_topk in GoG")
    parser.add_argument("--n_observed", type=int, default=5, help="as --n_related_triples in GoG")
    parser.add_argument("--out_dir", default="results/prob_propose_v3")
    args = parser.parse_args()

    kg = KGInterface(args.dataset, args={"build_nx_graphs": False})
    gnn = OneShotInterface(args.dataset, kg.n_ent, kg.n_rel, local_ppr=args.local_ppr)
    gnn.assign_graph(kg)
    prop = ProbabilisticPropose(kg, gnn, args.dataset, max_slots=args.max_slots, k_predict=args.k_predict,
                                prior_variant=args.prior_variant)
    signature = sampler_signature(gnn.args)
    sampler = sampler_name(signature)

    out_dir = Path(args.out_dir) / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f"predict_cache_{sampler}.pkl"
    if cache_path.exists():
        prop.predict_cache = pickle.loads(cache_path.read_bytes())

    questions = P.build_questions(args.dataset, args.split, kg, prop.ri, prop.space)
    qa, extra, gold_rows, records = evaluate(prop, questions, args.n_observed)
    cache_path.write_bytes(pickle.dumps(prop.predict_cache))

    def summary(idx):
        out = RB.summarize(qa[idx])
        out.update({k: float(v) for k, v in zip(EXTRA, extra[idx].mean(axis=0))} if len(idx) else {})
        return out

    config = {"dataset": args.dataset, "split": args.split, "prior_variant": args.prior_variant,
              "local_ppr": args.local_ppr, "sampler": signature,
              "calibration_path": str(calibration_path(args.dataset, args.prior_variant, gnn.args)),
              "prior_model_path": prior_model_path(args.dataset, args.prior_variant),
              "mass": prop.mass, "theta": prop.theta, "max_slots": args.max_slots, "k_predict": args.k_predict,
              "n_observed": args.n_observed, "T_propose": prop.T_propose, "T_predict": prop.T_predict,
              "git": git_state()}
    report = {
        "config": config,
        "gold_any_direction": summarize_gold(gold_rows),
        "metrics_note": "QA on all questions; oracle_* and rd@1 here use dropped edges in both directions",
        "metrics": RB.by_group(questions, summary),
    }
    stem = f"{args.split}_{args.prior_variant}_{sampler}"
    (out_dir / f"{stem}_predictions.json").write_text(json.dumps(records, indent=1))
    (out_dir / f"{stem}_report.json").write_text(json.dumps(report, indent=1))

    print(json.dumps(config))
    print("gold_any_direction", json.dumps(report["gold_any_direction"]))
    cols = ("n", "Hits@Any", "Hits@Hard", "F1", "HHR") + EXTRA
    print("group    " + " ".join(f"{c:>11}" for c in cols))
    for group, m in report["metrics"].items():
        print(f"{group:<8} " + " ".join(f"{m.get(c, 0):>11.3f}" for c in cols))
    print(f"wrote {out_dir / stem}_*.json")


if __name__ == "__main__":
    main()
