from GoG.kg_interface import KGInterface
# from NBFNet_PyG.nbfnet.inference import *
# from NBFNet_PyG.nbfnet import util as gnn_util
from one_shot_subgraph.model import GNN_auto
from one_shot_subgraph.PPR_sampler import pprSampler
import os
from gnn_config import one_shot_subgraph_config
from GoG import cost
import types
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

Entity = Union[int, str]
Relation = Union[int, str]
Triple = Tuple[Entity, Relation, Entity]


def _is_int(x: Any) -> bool:
    return isinstance(x, (int, np.integer))


def _build_id_map(items: Sequence[Union[int, str]]) -> Dict[Union[int, str], int]:
    """Build a mapping from provided ids/names to contiguous [0..n-1] ids.

    - If items are ints and already look like 0..n-1, mapping is identity.
    - Otherwise, mapping assigns ids by position.
    """
    if len(items) == 0:
        return {}

    if all(_is_int(x) for x in items):
        ints = [int(x) for x in items]
        if sorted(ints) == list(range(len(ints))):
            return {int(x): int(x) for x in ints}
        return {int(x): i for i, x in enumerate(ints)}

    return {x: i for i, x in enumerate(items)}


def _to_id(x: Union[int, str], mapping: Dict[Union[int, str], int], kind: str) -> int:
    if _is_int(x):
        return int(x)
    if x not in mapping:
        raise KeyError(f"Unknown {kind}: {x}")
    return int(mapping[x])


def _normalize_edges(
    edges: Sequence[Triple],
    entity2id: Dict[Union[int, str], int],
    relation2id: Dict[Union[int, str], int],
) -> np.ndarray:
    triples: List[Tuple[int, int, int]] = []
    for h, r, t in edges:
        hid = _to_id(h, entity2id, 'entity')
        rid = _to_id(r, relation2id, 'relation')
        tid = _to_id(t, entity2id, 'entity')
        triples.append((hid, rid, tid))
    return np.asarray(triples, dtype=np.int64)


def _add_inverse_edges(edge_index: np.ndarray, n_rel: int) -> np.ndarray:
    """Append inverse edges (t, r+n_rel, h) for edges with r in [0, n_rel).

    If your input already includes inverse relations, set add_inverse_edges=False.
    """
    if edge_index.size == 0:
        return edge_index

    r = edge_index[:, 1]
    mask = (r >= 0) & (r < n_rel)
    base = edge_index[mask]
    inv = np.stack([base[:, 2], base[:, 1] + n_rel, base[:, 0]], axis=1)
    return np.concatenate([edge_index, inv], axis=0)

class OneShotInterface:
    def __init__(self, dataset_name: str, n_ent: int, n_rel: int, local_ppr: bool = None):
        assert dataset_name in one_shot_subgraph_config, f"Dataset {dataset_name} not found in config"
        args = one_shot_subgraph_config[dataset_name]["args"]
        self.args = types.SimpleNamespace(**args)
        if local_ppr is not None:  # None keeps the dataset's config value
            self.args.local_ppr = local_ppr
        self.args.n_rel = n_rel
        self.args.n_ent = n_ent
        self.model = GNN_auto(
            self.args,
        ).to(self.args.device)
        # print("HAHAHAHAHAAHAHAH")
        weight_path = self.args.checkpoint
        print("weight_path:", weight_path)
        if weight_path is not None:

            checkpoint = torch.load(weight_path, map_location=self.args.device)
            state = checkpoint['model_state_dict'] if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint else checkpoint
            incompatible = self.model.load_state_dict(state, strict=False)
            if incompatible.missing_keys or incompatible.unexpected_keys:
                print(f"⚠ load_state_dict non-strict: missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}")
            print(f"Loaded model weights from {weight_path}")
        self.model.eval()

        # print(self.args.device)
        if not hasattr(self.args, 'device'):
            raise AttributeError("args must have a 'device' attribute")
        if not hasattr(self.args, 'cache_dir'):
            raise AttributeError("args must have a 'cache_dir' attribute")
        self.cache_dir = self.args.cache_dir

        if not hasattr(self.args, 'add_manual_edges'):
            self.args.add_manual_edges = False
        if not hasattr(self.args, 'use_gpu_ppr'):
            self.args.use_gpu_ppr = True
        self.args.local_ppr = bool(getattr(self.args, 'local_ppr', False))
        self.args.max_nodes_per_query = int(getattr(self.args, 'max_nodes_per_query', 1024))
        self.args.max_edges_per_query = int(getattr(self.args, 'max_edges_per_query', 10000))
        self.args.local_ppr_alpha = float(getattr(self.args, 'local_ppr_alpha', 0.85))
        self.args.local_ppr_epsilon = float(getattr(self.args, 'local_ppr_epsilon', 1e-6))
        

        self.topk_ratio = float(getattr(self.args, 'topk', 0.1))
        self.topm_ratio = float(getattr(self.args, 'topm', -1))



    def assign_graph(self, kg: KGInterface):
        self.kg: KGInterface = kg
        entities, relations, edges = kg.entities, kg.relations, kg.list_edges
        self.entity2id = kg.entity2id
        self.relation2id = kg.rel2id
        self.id2entity = {v: k for k, v in self.entity2id.items()}
        self.id2relation = {v: k for k, v in self.relation2id.items()}
        
        self.n_ent = len(self.entity2id)
        self.n_rel = len(self.relation2id)

        edge_index = _normalize_edges(edges, self.entity2id, self.relation2id)
        self.edge_index = np.array(edge_index)
        if self.args.add_inverse_edges:
            edge_index = _add_inverse_edges(edge_index, self.n_rel)
        
        if self.args.add_idd_edges:
            idd = np.stack([np.arange(self.n_ent), 2 * self.n_rel * np.ones(self.n_ent), np.arange(self.n_ent)], axis=1)
            edge_index = np.concatenate([edge_index, idd.astype(np.int64)], axis=0)

        n_samp_ent = self.args.max_nodes_per_query if self.args.local_ppr else int(max(1, round(self.topk_ratio * self.n_ent)))
        n_samp_edge = self.args.max_edges_per_query if self.args.local_ppr else (int(self.topm_ratio * edge_index.shape[0]) if self.topm_ratio > 0 else -1)
        self.args.n_samp_ent = n_samp_ent
        self.args.n_samp_edge = n_samp_edge
        # Local push dedups in its CSR, so skip the Python set (about 10 GB on wikidata5m).
        homo_edges = (edge_index[:, [0, 2]] if self.args.local_ppr
                      else list(set([(int(h), int(t)) for (h, _, t) in edge_index])))
        print("okay")
        self.sampler = pprSampler(
            self.n_ent,
            self.n_rel,
            n_samp_ent,
            n_samp_edge,
            homo_edges,
            edge_index,
            self.cache_dir,
            split='infer',
            args=self.args,
        )

    def predict_topk(
        self,
        head: Entity,
        relation: Relation,
        direction: str = ["incoming", "outgoing"],
        k: int = 10,
        known=True,
        return_scores = False
    ):
        with cost.timer("gnn", sync=True):
            return self._predict_topk(head, relation, direction, k, known, return_scores)

    def _predict_topk(self, head, relation, direction, k, known, return_scores):
        """Predict top-k tails for a single (head, relation) query.

        head/relation can be int ids or names (matching the provided entity/relation lists).

        Returns:
            (scores, tail_ids): both are 1D CPU tensors of shape [topk].
        """
        assert hasattr(self, "kg")
        # print("Predicting....")
        # print("entity:", head)
        # print("relation:", relation)
        hid = _to_id(head, self.entity2id, 'entity')
        rid = _to_id(relation, self.relation2id, 'relation')
        # print("Entity ID for '13162':", _to_id('13162', self.entity2id, 'entity'))
        # Two id spaces live in this method and must not be mixed up:
        #   `base_rid` in [0, n_rel)   -> the graph space of `self.edge_index`,
        #                                 which is snapshotted in assign_graph()
        #                                 *before* inverse edges are appended.
        #   `rid`      in [0, 2*n_rel) -> the model/sampler space, where the
        #                                 inverse of r is a relation of its own.
        # Rule: offset id -> model; base id + column choice -> graph.
        base_rid = rid
        if direction == "incoming":
            rid = rid + self.kg.n_rel
        # print("rid:", rid)
        q_sub = torch.tensor([hid], dtype=torch.long)
        q_rel = torch.tensor([rid], dtype=torch.long)

        with cost.timer("gnn_sampler", sync=True):
            subgraph = self.sampler.getOneSubgraph(int(hid))
            subgraph_data = self.sampler.getBatchSubgraph([subgraph])
        cost.record_subgraph(len(subgraph_data[1]), subgraph_data[4].shape[0])

        # scoring_mode = getattr(self.args, 'scoring_mode', 'global')
        # if scoring_mode != 'local':
        #     values = self.model.inference(q_sub, q_rel, subgraph_data)
        #     maxx = values.max().item()
        #     neighbors = self.edge_index[(self.edge_index[:, 0] == hid) & (self.edge_index[:, 1] == base_rid)]
        #     neighbors = np.concatenate([neighbors, self.edge_index[(self.edge_index[:, 2] == hid) & (self.edge_index[:, 1] == base_rid)]], axis=0)
        #     ent_neighbors = set(neighbors[:, 2]).union(set(neighbors[:, 0])).difference({hid})
        #     if known and ent_neighbors:
        #         values[0, list(ent_neighbors)] = maxx + 1.0

        #     values, indices = torch.topk(values[0], k=k)
        #     tail_ids = [self.id2entity[int(idx)] for idx in indices.detach().cpu().numpy()]
        #     return tail_ids

        # Local scoring: use candidate-only scores from inference.
        with cost.timer("gnn_forward", sync=True):
            out = self.model.inference(q_sub, q_rel, subgraph_data)
        # print("Shape: ", out.shape, "n_ent: ", self.args.n_ent)
        if isinstance(out, dict):
            node_scores = out['node_scores']
            abs_idxs = out['abs_idxs']
            node_ptr = out['node_ptr']
            start = int(node_ptr[0].item())
            end = int(node_ptr[1].item())
            cand_scores = node_scores[start:end].clone()
            cand_abs = abs_idxs[start:end]
        else:
            batch_idxs, abs_idxs, _, _, _ = subgraph_data
            batch_idxs = batch_idxs.to(out.device)
            abs_idxs = abs_idxs.to(out.device)
            cand_abs = abs_idxs[batch_idxs == 0]
            cand_scores = out[0, cand_abs].clone()

        def _candidate_score_rank(entity: Entity):
            target_id = _to_id(entity, self.entity2id, 'entity')
            target_pos = torch.where(cand_abs == target_id)[0]
            if target_pos.numel() == 0:
                return "Not in candidates"
            target_pos = int(target_pos[0].item())
            target_score = cand_scores[target_pos]
            rank = int((cand_scores > target_score).sum().item()) + 1
            return rank
        # Look up edges that already exist in G_inc for this (head, relation,
        # direction). `self.edge_index` is forward-only, so direction is
        # expressed by which column `hid` is matched against -- never by an
        # offset relation id, which cannot appear in this array.
        if direction == "outgoing":
            neighbors = self.edge_index[(self.edge_index[:, 0] == hid) & (self.edge_index[:, 1] == base_rid)]
        else:
            neighbors = self.edge_index[(self.edge_index[:, 2] == hid) & (self.edge_index[:, 1] == base_rid)]
        # print("neighbors: ", neighbors)
        # for neighbor in neighbors:
        #     print("Neighbor:", self.id2entity[int(neighbor[2])])
        # print("Score rank before filtering of `13162` in candidates:", _candidate_score_rank('13162'))
        # neighbors = np.concatenate([neighbors, self.edge_index[(self.edge_index[:, 2] == hid) & (self.edge_index[:, 1] == rid)]], axis=0)
        ent_neighbors = set(neighbors[:, 2]).union(set(neighbors[:, 0])).difference({hid})
        # print("ent_neighbors:", [int(n) for n in ent_neighbors])
        if ent_neighbors:
            neighbor_ids = torch.tensor(list(ent_neighbors), device=cand_abs.device, dtype=cand_abs.dtype)
            mask = torch.isin(cand_abs, neighbor_ids)
            # target_id = _to_id('13162', self.entity2id, 'entity')
            # target_in_candidates = (cand_abs == target_id)
            # target_filtered = bool((target_in_candidates & mask).any().item())
            # print("Entity `13162` will be filtered:", target_filtered)
            if known and mask.any():
                maxx = cand_scores.max().item()
                cand_scores[mask] = maxx + 1.0
            elif not known and mask.any():
                cand_scores = cand_scores[~mask]
                cand_abs = cand_abs[~mask]

        # print("Score rank after filtering of `13162` in candidates:", _candidate_score_rank('13162'))

        kk = min(int(k), int(cand_scores.numel()))
        if kk == 0:
            return []
        values, idx = torch.topk(cand_scores, k=kk)
        # print("Top-%d scores: %s" % (kk, values.detach().cpu().tolist()))
        indices = cand_abs[idx]
        tail_ids = [self.id2entity[int(x)] for x in indices.detach().cpu().numpy()]
        if return_scores:
            return values.detach().cpu().tolist(), tail_ids
        else:
            return tail_ids
