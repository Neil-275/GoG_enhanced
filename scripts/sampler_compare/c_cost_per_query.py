"""Experiment 3, part C (full test, 2026-12-08 rule): per-query cost of the GNN samplers, local push vs matrix PPR.

    python scripts/sampler_compare/c_cost_per_query.py --dataset family --sampler localpush

Every test question is used, as in a1_gnn_gold_slot.py; the GNN runs once per question on its FIRST correct slot (outgoing
dropped edges q -> hard first, then incoming hard -> q). Checkpoint from gnn_config.py. Sampler code is
not changed; stages are timed by calling its own methods.

Setup (once per sampler): KGInterface, GNN model load, OneShotInterface.assign_graph (CSR adjacency for local push;
networkx graph, deduplicated homogeneous edge set and the sparse transition matrix on the GPU for matrix). The
matrix sampler normally precomputes PPR for every entity inside assign_graph (topic_entities unset, as in the
agent); here topic_entities = [] so setup excludes that, and the all-entity cost is reported as an extrapolation
(n_ent x median cold PPR time, n_ent x cached vector size).

Per query, after `--n_warmup` warm-up queries that are left out of the statistics:
  ppr_cold     PPR of q_entity from scratch, sampler.generatePPRScoresForOneEntity (matrix: 100 power iterations
               of a sparse mat-vec on the GPU; local push: Andersen push in Python on the CPU)
  ppr_warm     sampler.getPPRscores from the on-disk cache, the inference-time path (pickle load and decode)
  extract      subgraph extraction given the PPR scores: getOneSubgraph + getBatchSubgraph with getPPRscores
               returning the already-loaded scores, i.e. node selection under the cap and edge selection
  forward      model.inference on that subgraph, interleaved with the other stages (inflated by GPU idle clocks)
  forward_b2b  median of 2 more model.inference calls right after `forward` (GPU warm, back to back)
  end_to_end   gnn.predict_topk(k=all, known=False) with a warm cache, as the agent calls it; post-processing
               (existing-edge filter over the whole edge_index, top-k) = end_to_end - ppr_warm - extract - forward
GPU stages are bracketed by torch.cuda.synchronize(). Peak GPU memory per stage = max_memory_allocated after
reset_peak_memory_stats, reported in MiB above what was allocated before the stage, plus the absolute peak.

Caches go to a fresh results/sampler_compare/c_cache/<dataset>/<sampler>/, never to data_for_LP/. Subgraph sizes
and the hard answer's full rank are checked against A1's per-question records for the same sampler. A cProfile of
`--n_profile` extraction calls shows where extraction time goes.

Output: results/sampler_compare/c_<dataset>_<sampler>.json.
"""
import argparse
import cProfile
import io
import json
import os
import pickle
import pstats
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import pandas as pd
import psutil
import torch

from GoG.gnn_interface import OneShotInterface, _to_id
from GoG.kg_interface import KGInterface
from GoG.prob_propose import sampler_signature
from one_shot_subgraph.PPR_sampler import _atomic_pickle, _compact_payload
from relation_inference.baseline.pipeline import DATASET_DIRS

sys.path.insert(0, str(ROOT / "scripts" / "sampler_compare"))
from a1_gnn_gold_slot import correct_slots  # noqa: E402

OUT_DIR = Path("results/sampler_compare")
MIB = 2 ** 20
PROC = psutil.Process()


def rss_mib():
    return PROC.memory_info().rss / MIB


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Stage:
    """Wall time and GPU peak (above the allocation at entry) of one stage."""

    def __enter__(self):
        sync()
        if torch.cuda.is_available():
            self.base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        self.t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        sync()
        self.seconds = time.perf_counter() - self.t
        if torch.cuda.is_available():
            peak = torch.cuda.max_memory_allocated()
            self.gpu_peak_mib = peak / MIB
            self.gpu_extra_mib = (peak - self.base) / MIB
        else:
            self.gpu_peak_mib = self.gpu_extra_mib = 0.0
        return False


def stats(values):
    v = np.asarray(values, dtype=float)
    return {"median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "mean": float(v.mean()),
            "max": float(v.max()), "n": int(v.size)}


def git_state():
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
    return {"commit": commit, "dirty": dirty}


def subgraph_size(sampler, sub, data):
    if sampler.ppr_method == "local_push":
        nodes, edges, _ = sub
    else:
        _, nodes, _, edges = sub
    return len(nodes), int(data[4].shape[0]), [int(n) for n in (nodes.tolist() if hasattr(nodes, "tolist") else nodes)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=("family", "fb15k_237"))
    parser.add_argument("--sampler", required=True, choices=("localpush", "matrix"))
    parser.add_argument("--split", default="test")
    parser.add_argument("--n_warmup", type=int, default=5)
    parser.add_argument("--n_profile", type=int, default=5)
    args = parser.parse_args()
    started = time.time()
    setup = {"rss_start_mib": rss_mib()}

    t = time.perf_counter()
    kg = KGInterface(args.dataset, args={"build_nx_graphs": False})
    setup["kg_load_s"], setup["rss_after_kg_mib"] = time.perf_counter() - t, rss_mib()

    with Stage() as st:
        gnn = OneShotInterface(args.dataset, kg.n_ent, kg.n_rel, local_ppr=args.sampler == "localpush")
    setup["model_load_s"], setup["gpu_after_model_mib"] = st.seconds, torch.cuda.memory_allocated() / MIB
    setup["rss_after_model_mib"] = rss_mib()

    cache_root = OUT_DIR / "c_cache" / args.dataset / args.sampler
    if cache_root.exists():
        shutil.rmtree(cache_root)  # this script's own cache only: every run starts cold
    cache_root.mkdir(parents=True)
    gnn.cache_dir = str(cache_root) + "/"
    gnn.args.topic_entities = []  # no PPR precompute inside setup; see the docstring

    with Stage() as st:
        gnn.assign_graph(kg)
    sampler = gnn.sampler
    setup.update({"assign_graph_s": st.seconds, "assign_graph_gpu_extra_mib": st.gpu_extra_mib,
                  "gpu_after_setup_mib": torch.cuda.memory_allocated() / MIB, "rss_after_setup_mib": rss_mib()})

    graph = {"n_ent": kg.n_ent, "n_rel": kg.n_rel, "g_inc_edges": len(kg.list_edges),
             "sampler_triples": int(sampler.triples.shape[0]),
             "n_samp_ent": gnn.args.n_samp_ent, "n_samp_edge": gnn.args.n_samp_edge}
    if sampler.ppr_method == "matrix":
        graph["transition_nnz"] = int(sampler.PPR_W._nnz())
        graph["power_iterations"] = 100  # hard-coded in generatePPRScoresForOneEntity
    else:
        graph["csr_nnz"] = int(len(sampler.neighbor_indices))

    questions = pd.read_csv(f"{DATASET_DIRS[args.dataset]}/{args.split}.tsv", sep="\t")
    cases = [(case, q, hard, slots[0][0], slots[0][1])
             for case, q, hard, slots in correct_slots(questions, kg.drop_edges) if slots]
    method = sampler.ppr_method
    records = []
    for i, (case, q_entity, hard, relation, direction) in enumerate(cases):
        hid = gnn.entity2id[q_entity]
        rec = {"id": str(case["id"]), "q_entity": q_entity, "warmup": i < args.n_warmup}

        with Stage() as st:
            raw, n_pushed = sampler.generatePPRScoresForOneEntity(hid, method=method)
        rec.update(ppr_cold_s=st.seconds, ppr_cold_gpu_extra_mib=st.gpu_extra_mib, n_pushed=int(n_pushed))

        # Write the cache entry exactly as the sampler does, then read it back on the inference path.
        path = os.path.join(sampler.ppr_savePath, f"{hid}.pkl")
        payload = _compact_payload(raw) if method == "local_push" else raw
        _atomic_pickle(path, payload)
        rec["cache_bytes"] = os.path.getsize(path)
        with Stage() as st:
            scores = sampler.getPPRscores(hid)
        rec["ppr_warm_s"] = st.seconds
        if method == "local_push":
            rec["ppr_support"] = int(len(scores[0]))
            rec["ppr_ram_bytes"] = int(scores[0].nbytes + scores[1].nbytes)
        else:
            rec["ppr_support"] = int(np.count_nonzero(scores))
            rec["ppr_ram_bytes"] = int(np.asarray(scores).nbytes)

        sampler.getPPRscores = lambda ent, _s=scores: _s  # extraction alone, scores already in memory
        try:
            with Stage() as st:
                sub = sampler.getOneSubgraph(int(hid))
                data = sampler.getBatchSubgraph([sub])
        finally:
            del sampler.getPPRscores
        rec.update(extract_s=st.seconds, extract_gpu_extra_mib=st.gpu_extra_mib)
        rec["nodes"], rec["edges"], _ = subgraph_size(sampler, sub, data)

        rid = _to_id(relation, gnn.relation2id, "relation") + (kg.n_rel if direction == "incoming" else 0)
        q_sub, q_rel = torch.tensor([hid], dtype=torch.long), torch.tensor([rid], dtype=torch.long)
        with Stage() as st:
            gnn.model.inference(q_sub, q_rel, data)
        rec.update(forward_s=st.seconds, forward_gpu_extra_mib=st.gpu_extra_mib, forward_gpu_peak_mib=st.gpu_peak_mib)
        b2b = []
        for _ in range(2):
            with Stage() as st:
                gnn.model.inference(q_sub, q_rel, data)
            b2b.append(st.seconds)
        rec["forward_b2b_s"] = float(np.median(b2b))
        rec["direction"] = direction

        with Stage() as st:
            full = gnn.predict_topk(q_entity, relation, direction, k=10 ** 9, known=False)
        rec.update(end_to_end_s=st.seconds, end_to_end_gpu_peak_mib=st.gpu_peak_mib)
        rec["post_s"] = rec["end_to_end_s"] - rec["ppr_warm_s"] - rec["extract_s"] - rec["forward_s"]
        rec["rank_full"] = full.index(hard) + 1 if hard in full else None
        records.append(rec)
        if (i + 1) % 50 == 0:
            print(f"[{args.dataset} {args.sampler}] {i + 1}/{len(cases)}", flush=True)

    measured = [r for r in records if not r["warmup"]]
    keys = ("ppr_cold_s", "ppr_warm_s", "extract_s", "forward_s", "forward_b2b_s", "post_s", "end_to_end_s",
            "ppr_cold_gpu_extra_mib", "extract_gpu_extra_mib", "forward_gpu_extra_mib", "forward_gpu_peak_mib",
            "end_to_end_gpu_peak_mib", "cache_bytes", "ppr_ram_bytes", "ppr_support", "n_pushed", "nodes", "edges")
    summary = {k: stats([r[k] for r in measured]) for k in keys}
    summary["edge_cap_binding"] = sum(r["edges"] >= gnn.args.n_samp_edge > 0 for r in measured)
    extrapolation = {
        "all_entity_ppr_s": kg.n_ent * summary["ppr_cold_s"]["median"],
        "all_entity_cache_gib": kg.n_ent * summary["cache_bytes"]["median"] / 2 ** 30,
    }
    if method == "matrix":
        extrapolation["per_iteration_s"] = summary["ppr_cold_s"]["median"] / 100
        extrapolation["ns_per_nnz_per_iteration"] = (summary["ppr_cold_s"]["median"] / 100
                                                     / graph["transition_nnz"] * 1e9)

    # Consistency with A1 v2 (same sampler): subgraph size always; rank only where the question has one slot.
    a1_path = OUT_DIR / f"a1_{args.dataset}_{args.sampler}.json"
    consistency = None
    if a1_path.exists():
        a1 = {r["id"]: r for r in json.loads(a1_path.read_text())["records"]}
        def diff(r):
            ref = a1[r["id"]]
            keys = ("nodes", "edges") + (("rank_full",) if ref["n_slots"] == 1 else ())
            return {k: (r[k], ref[k]) for k in keys if r[k] != ref[k]}
        mism = [{"id": r["id"], **diff(r)} for r in records if r["id"] in a1 and diff(r)]
        consistency = {"compared": sum(r["id"] in a1 for r in records), "mismatches": len(mism),
                       "examples": mism[:10]}

    # Where extraction time goes: cProfile over a few measured queries.
    profiler, prof_ids = cProfile.Profile(), measured[: args.n_profile]
    for r in prof_ids:
        hid = gnn.entity2id[r["q_entity"]]
        scores = sampler.getPPRscores(hid)
        sampler.getPPRscores = lambda ent, _s=scores: _s
        try:
            profiler.enable()
            sampler.getBatchSubgraph([sampler.getOneSubgraph(int(hid))])
            sync()
            profiler.disable()
        finally:
            del sampler.getPPRscores
    buf = io.StringIO()
    pstats.Stats(profiler, stream=buf).sort_stats("tottime").print_stats(12)

    result = {"config": {"dataset": args.dataset, "sampler": args.sampler, "split": args.split,
                         "ppr_method": method, "sampler_signature": sampler_signature(gnn.args),
                         "checkpoint": gnn.args.checkpoint, "device": str(sampler.device),
                         "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                         "n_warmup": args.n_warmup, "git": git_state()},
              "graph": graph, "setup": setup, "summary": summary, "extrapolation": extrapolation,
              "a1_consistency": consistency, "extract_profile": buf.getvalue(), "records": records,
              "total_s": time.time() - started}
    out = OUT_DIR / f"c_{args.dataset}_{args.sampler}.json"
    out.write_text(json.dumps(result, indent=1))

    s = summary
    print(json.dumps({"graph": graph, "setup": setup, "extrapolation": extrapolation,
                      "a1_consistency": {k: v for k, v in (consistency or {}).items() if k != "examples"},
                      "edge_cap_binding": s["edge_cap_binding"]}, indent=1))
    for k in keys:
        print(f"{k:>26}: median {s[k]['median']:.6g}  p90 {s[k]['p90']:.6g}  mean {s[k]['mean']:.6g}  "
              f"max {s[k]['max']:.6g}")
    print(buf.getvalue())
    print(f"wrote {out} in {result['total_s']:.0f}s")


if __name__ == "__main__":
    main()
