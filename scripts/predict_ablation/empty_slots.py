"""How often Propose's selected slots have no observed edge, and how many questions end with no answer.

Explains why No-Predict collapses Hits@Any on wikidata5m: at the first Propose (at q_entity), every selected
slot is empty in 280/500 questions, so the agent sees nothing and answers "unknown" (268/500). Slot emptiness
is read from records[*].prob_propose.slots[*].observed; with --representative_only that pool excludes triples
already shown earlier in the question, so only the first Propose per question is an exact G_inc measure.

Usage (repo root): python scripts/predict_ablation/empty_slots.py <predictions.jsonl> [...]
Default: the wikidata5m always / off runs of 2026-12-03.
"""
import json
import sys

P = "results/gpt-4o-mini/wikidata5m/1_5_3_0.0_test_subset_500_predictions_"
paths = sys.argv[1:] or [P + "20261203_065730.jsonl", P + "20261203_075153.jsonl"]

for path in paths:
    rs = [json.loads(line) for line in open(path, encoding="utf-8")]
    n_prop = n_allempty = n_slot = n_empty = first_allempty = 0
    for r in rs:
        first = True
        for rec in r["records"]:
            pp = rec.get("prob_propose")
            if not pp:
                continue
            n_prop += 1
            obs = [len(s["observed"]) for s in pp["slots"]]
            n_slot += len(obs)
            n_empty += sum(o == 0 for o in obs)
            allempty = all(o == 0 for o in obs)
            n_allempty += allempty
            if first:
                first_allempty += allempty
                first = False
    no_answer = sum(1 for r in rs if not r.get("prediction") or r["prediction"] == ["unknown"])
    print(f"{path}\n  predict_mode {rs[0].get('predict_mode', 'always')}: Propose {n_prop}, slots {n_slot}, "
          f"empty slots {n_empty} ({n_empty / n_slot:.2f}), Propose with every slot empty {n_allempty} "
          f"({n_allempty / n_prop:.2f}), first Propose all-empty {first_allempty}/{len(rs)}, "
          f"no answer {no_answer}/{len(rs)}")
