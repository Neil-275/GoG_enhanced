"""No-LLM check of --predict_mode on family: Propose at q_entity and Collect's per-hop GNN gate.

Checks that the three modes pick identical slots, that `trigger` drops GNN output exactly on slots with an
observed G_inc edge (in Propose and in Collect replay), that `off` never predicts, and that `always` matches
the pre-flag code (prob_propose.py at 16a113f^) and the first Propose of the main run 20261126. GNN scores
on GPU vary by ~2e-6 between calls, hence the 1e-5 tolerance. Passed 2026-11-27.

Run from the repo root (uses the GPU):
  C:/Users/MTBH/anaconda3/envs/hybkgqa/python.exe scripts/predict_ablation/check_predict_mode.py
"""
import importlib.util
import json
import subprocess
import sys
import tempfile
from argparse import Namespace
from ast import literal_eval
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from GoG import cost
from GoG.kg_interface import KGInterface
from GoG.gnn_interface import OneShotInterface
from GoG.prob_propose import ProbabilisticPropose
from GoG.GoG_env_tools import KGEnv

N_Q = 30
REF = "results/gpt-4o-mini/family/1_5_3_0.0_test_predictions_20261126_104036.jsonl"

# Original (pre-change) prob_propose.py from git, loaded as a separate module.
_orig_src = subprocess.run(["git", "show", "16a113f^:GoG/prob_propose.py"], capture_output=True, text=True,
                           encoding="utf-8", check=True).stdout
_orig_path = Path(tempfile.mkdtemp()) / "orig_prob_propose.py"
_orig_path.write_text(_orig_src, encoding="utf-8")
spec = importlib.util.spec_from_file_location("orig_prob_propose", _orig_path)
orig = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orig)

kg = KGInterface("family", args={"build_nx_graphs": True})
gnn = OneShotInterface("family", kg.n_ent, kg.n_rel, local_ppr=True)
gnn.assign_graph(kg)

props = {m: ProbabilisticPropose(kg, gnn, "family", max_slots=3, k_predict=3, predict_mode=m)
         for m in ("always", "trigger", "off")}
props["orig"] = orig.ProbabilisticPropose(kg, gnn, "family", max_slots=3, k_predict=3)

df = pd.read_csv("brink_dataset/family/test.tsv", sep="\t", dtype={"id": str}).head(N_Q)
qs = [(r["id"], r["question"], literal_eval(r["q_entity"])[0]) for r in df.to_dict(orient="records")]


def close(a, b, atol=1e-5):
    """Same entities in the same order, probabilities equal up to GNN float32 nondeterminism (~2e-6)."""
    if len(a) != len(b):
        return False
    return all(str(x[0]) == str(y[0]) and abs(x[1] - y[1]) <= atol for x, y in zip(a, b))


def sig(result):
    return [(s.slot, s.relation, s.direction, round(s.p, 12)) for s in result.slots]


# ---------------------------------------------------------------- Propose
results, gnn_calls = {}, {}
for mode, prop in props.items():
    cost.reset()
    results[mode] = [prop.propose(text, e) for _, text, e in qs]
    gnn_calls[mode] = cost.get("gnn_calls")
print("Propose GNN calls per mode over", N_Q, "questions:", gnn_calls)

n_slots = n_empty = 0
fails = []
for i, (qid, _, e) in enumerate(qs):
    a, t, o, og = (results[m][i] for m in ("always", "trigger", "off", "orig"))
    if not (sig(a) == sig(t) == sig(o) == sig(og)):
        fails.append((qid, "slots differ"))
    # always == original code, byte for byte on slots, predicted, observed, ranked, kept
    for sa, so in zip(a.slots, og.slots):
        if not close(sa.predicted, so.predicted) or sa.observed != so.observed:
            fails.append((qid, "always != orig slot content"))
    if not (close(a.ranked, og.ranked) and close(a.kept, og.kept) and a.candidates == og.candidates):
        fails.append((qid, "always != orig ranked/kept/candidates"))
    for sa, st, so in zip(a.slots, t.slots, o.slots):
        n_slots += 1
        n_empty += not sa.observed
        if sa.observed != st.observed or sa.observed != so.observed:
            fails.append((qid, "observed differs"))
        if st.observed and st.predicted:
            fails.append((qid, f"trigger predicted on non-empty slot {st.relation} {st.direction}"))
        if not st.observed and not close(st.predicted, sa.predicted):
            fails.append((qid, f"trigger != always on empty slot {st.relation} {st.direction}"))
        if so.predicted:
            fails.append((qid, "off predicted something"))
    if o.ranked or o.kept:
        fails.append((qid, "off ranked/kept non-empty"))
print(f"slots checked {n_slots}, empty (observed == []) {n_empty}")
print("Propose check:", "PASS" if not fails else f"FAIL {fails[:10]}")

# ---------------------------------------------------------------- reference run (pre-change code)
ref_ok = ref_n = 0
ref_fail = []
with open(REF) as f:
    for line in list(f)[:N_Q]:
        r = json.loads(line)
        rec = next((x for x in r["records"] if "prob_propose" in x), None)
        if rec is None:
            continue
        ref_n += 1
        res = props["always"].propose(rec["q_sub"], rec["e_current"])
        want = [(s["relation"], s["direction"], [g["entity"] for g in s["gnn_top"]],
                 [g["p_cond"] for g in s["gnn_top"]], s["p"]) for s in rec["prob_propose"]["slots"]]
        got = [(s.relation, s.direction, [x for x, _ in s.predicted], [p for _, p in s.predicted], s.p)
               for s in res.slots]
        same = (len(want) == len(got) and all(
            w[0] == g[0] and w[1] == g[1] and w[2] == g[2] and np.allclose(w[3], g[3], atol=1e-6)
            and abs(w[4] - g[4]) < 1e-9 for w, g in zip(want, got)))
        ref_ok += same
        if not same:
            ref_fail.append((r["index"], want, got))
print(f"reference run first Propose: {ref_ok}/{ref_n} match (slots, p, gnn_top entities + p_cond)")
for x in ref_fail[:3]:
    print("  mismatch", x)

# ---------------------------------------------------------------- Collect gate
env_args = Namespace(dataset="brink_dataset/family/test.tsv", max_selected_relations=3, predict_topk=3,
                     prior_variant="finetune", local_ppr=True, n_related_triples=5,
                     collect_predict=True, predict_mode="always",
                     collect_fanout_max_hops=0, collect_fanout_max_entities=0)
env = KGEnv(env_args, kg=kg, gnn=gnn)
env.prob_propose.theta = 0.1  # as after the first Propose call

probes = []  # (node, relation, direction)
for i, (_, _, e) in enumerate(qs):
    for s in results["always"][i].slots:
        probes.append((e, s.relation, s.direction))
        for far in s.observed[:2]:                      # neighbours: usually no edge of the same slot
            probes.append((far, s.relation, s.direction))
probes = list(dict.fromkeys(probes))

collect_out, collect_calls = {}, {}
for mode in ("always", "trigger", "off"):
    env.prob_propose.predict_mode = mode
    env.prob_propose.predict_cache = {}
    env.args.predict_mode = mode
    cost.reset()
    collect_out[mode] = [env._collect_predict(n, r, d) for n, r, d in probes]
    collect_calls[mode] = cost.get("gnn_calls")
print("Collect _collect_predict GNN calls per mode over", len(probes), "probes:", collect_calls)

cfail, n_obs = [], 0
for j, (n, r, d) in enumerate(probes):
    has_obs = bool(env._observed_neighbors(n, r, d))
    n_obs += has_obs
    if has_obs and collect_out["trigger"][j]:
        cfail.append((n, r, d, "trigger predicted at node with observed edge"))
    if not has_obs and not close(collect_out["trigger"][j], collect_out["always"][j]):
        cfail.append((n, r, d, "trigger != always at node without observed edge"))
    if collect_out["off"][j]:
        cfail.append((n, r, d, "off predicted"))
print(f"probes with observed edge {n_obs}, without {len(probes) - n_obs}; "
      f"always non-empty at observed nodes: {sum(bool(collect_out['always'][j]) for j, p in enumerate(probes) if env._observed_neighbors(*p))}")
print("Collect gate check:", "PASS" if not cfail else f"FAIL {cfail[:10]}")

# End-to-end 1-hop replay from q_entity on each chosen slot
rfail = []
for i, (_, _, e) in enumerate(qs):
    for s in results["always"][i].slots:
        path = [(s.relation, s.direction)]
        out = {}
        for mode in ("always", "trigger"):
            env.prob_propose.predict_mode = mode
            out[mode] = env._replay_path(e, path)[0]
        obs = set(env._observed_neighbors(e, s.relation, s.direction))
        ft = set(out["trigger"] or [])
        fa = set(out["always"] or [])
        if obs and ft != obs:
            rfail.append((e, path, "trigger frontier != observed"))
        if not obs and ft != fa:
            rfail.append((e, path, "trigger frontier != always on empty slot"))
env.prob_propose.predict_mode = "always"
print("Collect replay check:", "PASS" if not rfail else f"FAIL {rfail[:10]}")
