# Relation-prior agent ablation (thesis/experiments.md, "Relation prior ba tầng"). Run from the repo root.
"""Prior three-tier agent ablation on family: metrics, paired tests, slot stats, precision vs complete KG."""
import json, sys, ast, statistics as st
from collections import Counter, defaultdict
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from evaluation import load_predictions
from scipy.stats import binomtest, wilcoxon
D = "results/gpt-4o-mini/family/1_5_3_0.0_test_predictions_{}"
RUNS = {"finetune": "20261126_104036", "pretrain": "20261204_082910", "noprior": "20261204_080649"}
ev = {k: {str(p.index): p for p in load_predictions(D.format(t) + ".json")} for k, t in RUNS.items()}
ids = sorted(ev["finetune"]); assert all(sorted(v) == ids for v in ev.values())

# complete-KG gold: every entity in the asked slot at q_entity, from the grounding conclusion
out_, in_ = defaultdict(set), defaultdict(set)
for h, r, t in pd.read_csv("brink_dataset/family/knowledge_graph_complete.tsv", sep="\t", header=None, dtype=str).itertuples(index=False):
    out_[(h, r)].add(t); in_[(t, r)].add(h)
test = pd.read_csv("brink_dataset/family/test.tsv", sep="\t", dtype=str)
cgold = {}
for row in test.itertuples():
    q = ast.literal_eval(row.q_entity)[0]
    a, r, b = ast.literal_eval(row.grounding)[0].split("=>")[1].split()
    cgold[str(row.id)] = out_[(q, r)] if a == q else in_[(q, r)]
def cprf(p):
    pred = set(p.prediction or []); g = cgold[str(p.index)] | p.answers | p.hard_answer
    if not pred: return 0, 0, 0
    tp = len(pred & g); pr, rc = tp / len(pred), tp / len(g)
    return pr, rc, (2 * pr * rc / (pr + rc) if tp else 0)

print("gold != complete for", sum(cgold[i] - (ev['finetune'][i].answers | ev['finetune'][i].hard_answer) != set() for i in ids), "of", len(ids), "questions")
for k, t in RUNS.items():
    recs = [json.loads(l) for l in open(D.format(t) + ".jsonl")]
    e = json.load(open(D.format(t).replace("predictions", "evaluation") + ".json"))
    n = len(recs); props = [s for r in recs for s in r["records"] if isinstance(s, dict) and s.get("prob_propose")]
    slots = [sl for s in props for sl in s["prob_propose"]["slots"]]
    both = seen = 0
    for r in recs:
        ps = [s for s in r["records"] if isinstance(s, dict) and s.get("prob_propose")]
        if not ps: continue
        sl = ps[0]["prob_propose"]["slots"]
        both += any(v > 1 for v in Counter(x["relation"] for x in sl).values())
        ents = {x2 for x in sl for x2 in x["observed"]} | {d["entity"] for x in sl for d in x["predicted"]}
        seen += bool(ents & set(map(str, r["hard_answer"])))
    c = np.array([cprf(p) for p in ev[k].values()]).mean(0)
    print(f"\n{k} ({t}): errors={sum(bool(r.get('error')) for r in recs)}  " + " ".join(f"{m}={e[m]:.3f}" for m in ("Hits@Any", "Hits@Hard", "F1", "Precision", "Recall")))
    print(f"  complete-KG gold: P={c[0]:.3f} R={c[1]:.3f} F1={c[2]:.3f}")
    print(f"  Propose/q {len(props)/n:.2f} slots/Propose {len(slots)/len(props):.2f} empty {sum(not s['observed'] for s in slots)/len(slots):.3f} both-dir {both/n:.3f} hard-seen-first {seen/n:.3f}")
    print(f"  |R_t| {np.mean([len(p.prediction or []) for p in ev[k].values()]):.1f} wall s/q {np.mean([r['cost']['wall_s'] for r in recs]):.2f} "
          f"tokens in {sum(r['cost']['llm']['prompt_tokens'] for r in recs)/1e6:.2f}M median GNN/q {st.median(r['cost']['gnn']['calls'] for r in recs)} mean GNN/q {np.mean([r['cost']['gnn']['calls'] for r in recs]):.2f}")
print()
rng = np.random.default_rng(0)
for a, b in [("finetune", "pretrain"), ("pretrain", "noprior"), ("finetune", "noprior")]:
    A, B = ev[a], ev[b]
    s = []
    for m in ("hits_any", "hits_hard"):
        x = sum(getattr(A[i], m) and not getattr(B[i], m) for i in ids); y = sum(getattr(B[i], m) and not getattr(A[i], m) for i in ids)
        s.append(f"{m} {x}/{y} p={binomtest(x, x+y).pvalue:.3g}" if x + y else f"{m} 0/0")
    for name, f in [("F1", lambda p: p.f1_score), ("F1complete", lambda p: cprf(p)[2])]:
        d = np.array([f(A[i]) - f(B[i]) for i in ids]); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        s.append(f"{name} {d.mean():+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}] p={wilcoxon(d).pvalue if d.any() else 1:.3g}")
    print(f"{a} vs {b}: " + " | ".join(s))
