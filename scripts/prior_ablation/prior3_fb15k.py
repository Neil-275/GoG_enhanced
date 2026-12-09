# Relation-prior agent ablation (thesis/experiments.md, "Relation prior ba tầng"). Run from the repo root.
import json, sys
from collections import Counter
sys.path.insert(0, ".")
from evaluation import load_predictions
from scipy.stats import binomtest
D = "results/gpt-4o-mini/fb15k_237/1_5_3_0.0_test_predictions_{}"
RUNS = {"main(finetune)": "20261126_110356", "pretrain": "20261203_213632", "noprior": "20261203_145217"}
ev = {k: {str(p.index): p for p in load_predictions(D.format(t) + ".json")} for k, t in RUNS.items()}
A, B = ev["main(finetune)"], ev["noprior"]
ids = sorted(set(A) & set(B)); print("paired ids", len(ids))
for m in ("hits_any", "hits_hard"):
    x = sum(getattr(A[i], m) and not getattr(B[i], m) for i in ids)
    y = sum(getattr(B[i], m) and not getattr(A[i], m) for i in ids)
    print(f"McNemar {m}: only main {x}, only noprior {y}, p={binomtest(x, x+y).pvalue:.3g}")
for k, t in RUNS.items():
    recs = [json.loads(l) for l in open(D.format(t) + ".jsonl")]
    n = len(recs); errs = sum(bool(r.get("error")) for r in recs)
    c = lambda f: sum(f(r["cost"]) for r in recs) / n
    props = [s for r in recs for s in r["records"] if isinstance(s, dict) and s.get("prob_propose")]
    slots = [sl for s in props for sl in s["prob_propose"]["slots"]]
    empty = sum(not sl["observed"] for sl in slots)
    both = 0; seen_hard_first = 0
    for r in recs:
        ps = [s for s in r["records"] if isinstance(s, dict) and s.get("prob_propose")]
        if not ps: continue
        sl = ps[0]["prob_propose"]["slots"]
        rels = Counter(x["relation"] for x in sl); both += any(v > 1 for v in rels.values())
        ents = {e for x in sl for e in x["observed"]} | {d["entity"] for x in sl for d in x["predicted"]}
        seen_hard_first += bool(ents & set(map(str, r["hard_answer"])))
    print(f"\n{k}: n={n} errors={errs}")
    print(f"  Propose/q {len(props)/n:.2f}  slots/Propose {len(slots)/len(props):.2f}  empty-slot rate {empty/len(slots):.3f}")
    print(f"  first Propose: both directions of one relation chosen {both/n:.3f}; hard seen in first Propose {seen_hard_first/n:.3f}")
    print(f"  GNN calls/q {c(lambda x: x['gnn']['calls']):.2f}  GNN s/q {c(lambda x: x['gnn']['time_s']):.2f}  wall s/q {c(lambda x: x['wall_s']):.2f}")
    print(f"  tokens in {sum(r['cost']['llm']['prompt_tokens'] for r in recs)/1e6:.2f}M out {sum(r['cost']['llm']['completion_tokens'] for r in recs)/1e6:.3f}M  LLM calls/q {c(lambda x: x['llm']['calls']):.2f}")
    print(f"  mean |prediction| {sum(len(p.prediction or []) for p in ev[k].values())/n:.1f}")
import statistics as st
print()
for a, b in [("main(finetune)", "pretrain"), ("pretrain", "noprior")]:
    A, B = ev[a], ev[b]
    for m in ("hits_any", "hits_hard"):
        x = sum(getattr(A[i], m) and not getattr(B[i], m) for i in ids)
        y = sum(getattr(B[i], m) and not getattr(A[i], m) for i in ids)
        print(f"McNemar {a} vs {b} {m}: only-{a} {x}, only-{b} {y}, p={binomtest(x, x+y).pvalue:.3g}")
for k, t in RUNS.items():
    recs = [json.loads(l) for l in open(D.format(t) + ".jsonl")]
    e = json.load(open(D.format(t).replace("predictions", "evaluation") + ".json"))
    print(k, {m: round(e[m], 3) for m in ("Hits@Any", "Hits@Hard", "F1", "Precision", "Recall")},
          "median GNN/q", st.median(r["cost"]["gnn"]["calls"] for r in recs), "wall min", round(sum(r["cost"]["wall_s"] for r in recs)/60, 1))
