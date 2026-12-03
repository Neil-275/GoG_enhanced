"""Where does GNN run-to-run variation come from: the PPR sampler or the forward pass (GPU vs CPU)?

Result 2026-11-29 (family, local push): the sampler returns the same subgraph every call and the CPU forward
is bit-identical; on GPU scores differ by ~1e-6 (CUDA scatter-sum uses atomic adds), with the candidate order
unchanged on the queries tried.

Run from the repo root: C:/Users/MTBH/anaconda3/envs/hybkgqa/python.exe scripts/predict_ablation/gnn_determinism.py
"""
import sys; sys.path.insert(0, ".")
import numpy as np, torch
from GoG.kg_interface import KGInterface
from GoG.gnn_interface import OneShotInterface

kg = KGInterface("family", args={"build_nx_graphs": False})
gnn = OneShotInterface("family", kg.n_ent, kg.n_rel, local_ppr=True)
gnn.assign_graph(kg)
QUERIES = [("444", "father_of", "incoming"), ("504", "husband_of", "outgoing"), ("72", "aunt_of", "outgoing")]
N = 5


def tensors(sd):
    return [t.cpu() if torch.is_tensor(t) else torch.as_tensor(np.asarray(t)) for t in sd]


def flat_scores(out):
    if isinstance(out, dict):
        return out["node_scores"].detach().float().cpu().numpy().ravel()
    return out.detach().float().cpu().numpy().ravel()


for e, r, d in QUERIES:
    hid = gnn.entity2id[e]
    rid = gnn.relation2id[r] + (kg.n_rel if d == "incoming" else 0)
    q_sub, q_rel = torch.tensor([hid]), torch.tensor([rid])

    # 1) sampler: same subgraph every call?
    sds = [gnn.sampler.getBatchSubgraph([gnn.sampler.getOneSubgraph(int(hid))]) for _ in range(N)]
    base = tensors(sds[0])
    same_sub = all(all(torch.equal(a, b) for a, b in zip(base, tensors(sd))) for sd in sds[1:])

    # 2) forward on a fixed subgraph, GPU then CPU
    res = {}
    for dev in ["cuda:0", "cpu"]:
        gnn.model.to(dev)
        with torch.no_grad():
            outs = [flat_scores(gnn.model.inference(q_sub, q_rel, sds[0])) for _ in range(N)]
        diffs = [np.max(np.abs(outs[0] - o)) for o in outs[1:]]
        orders = [np.array_equal(np.argsort(-outs[0], kind="stable"), np.argsort(-o, kind="stable")) for o in outs[1:]]
        res[dev] = (max(diffs), all(orders), outs[0])
    gnn.model.to("cuda:0")
    gpu_cpu = np.max(np.abs(res["cuda:0"][2] - res["cpu"][2]))
    top_same = np.array_equal(np.argsort(-res["cuda:0"][2])[:10], np.argsort(-res["cpu"][2])[:10])
    print(f"{e} {r} {d}: subgraph identical over {N} calls: {same_sub} | "
          f"GPU max|diff| {res['cuda:0'][0]:.2e} full-order-same {res['cuda:0'][1]} | "
          f"CPU max|diff| {res['cpu'][0]:.2e} full-order-same {res['cpu'][1]} | "
          f"GPU vs CPU {gpu_cpu:.2e}, top-10 same {top_same} | score scale {np.abs(res['cpu'][2]).max():.2f}")
