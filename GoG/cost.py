"""Per-question cost accounting: call counts, token usage and perf_counter timings.

One module-level tracker per process (a Pool worker has its own copy). `reset()` runs in
`KGEnv.assign_query`; `snapshot()` is written to the result record as `cost`. Counters are flat
`name -> number` so a Propose or Collect breakdown is the difference of two snapshots.
"""
import time
from contextlib import contextmanager

_counts = {}
_extra = {}


def reset():
    _counts.clear()
    _extra.clear()
    _extra["wall_start"] = time.perf_counter()
    _extra["llm_tokens_missing"] = 0
    _extra["subgraphs"] = []
    _extra["propose_calls"] = []
    _extra["collect_calls"] = []


def add(name, value=1):
    _counts[name] = _counts.get(name, 0) + value


def get(name):
    return _counts.get(name, 0)


def counters():
    return dict(_counts)


def cuda_sync():
    """Wait for queued CUDA work so a perf_counter mark includes it; no-op without CUDA."""
    try:
        import torch
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.synchronize()
    except Exception:
        pass


@contextmanager
def timer(name, sync=False):
    """Add the block's duration to `<name>_s` and one to `<name>_calls`."""
    if sync:
        cuda_sync()
    start = time.perf_counter()
    try:
        yield
    finally:
        if sync:
            cuda_sync()
        add(name + "_s", time.perf_counter() - start)
        add(name + "_calls")


def record_llm_usage(usage):
    """Tokens of one successful completion; a response without usage marks the totals unknown."""
    if usage is None or getattr(usage, "prompt_tokens", None) is None:
        _extra["llm_tokens_missing"] = _extra.get("llm_tokens_missing", 0) + 1
        return
    add("llm_prompt_tokens", int(usage.prompt_tokens))
    add("llm_completion_tokens", int(usage.completion_tokens or 0))


def record_subgraph(n_nodes, n_edges):
    _extra.setdefault("subgraphs", []).append([int(n_nodes), int(n_edges)])


@contextmanager
def action(kind):
    """Time one Propose/Collect and store its per-module breakdown as a delta of the counters."""
    before = counters()
    start = time.perf_counter()
    try:
        yield
    finally:
        total = time.perf_counter() - start
        after = counters()
        delta = lambda k: after.get(k, 0) - before.get(k, 0)
        entry = {
            "total_s": total,
            "llm_s": delta("llm_s"),
            "llm_calls": delta("llm_calls"),
            "gnn_s": delta("gnn_s"),
            "gnn_sampler_s": delta("gnn_sampler_s"),
            "gnn_forward_s": delta("gnn_forward_s"),
            "gnn_calls": delta("gnn_calls"),
        }
        if kind == "propose":
            entry.update(
                biencoder_s=delta("propose_biencoder_s"),
                prior_s=delta("propose_prior_s"),
                slot_scoring_s=delta("propose_slot_scoring_s"),
            )
        measured = sum(v for k, v in entry.items() if k.endswith("_s") and k not in
                       ("total_s", "gnn_sampler_s", "gnn_forward_s"))
        entry["other_s"] = total - measured
        _extra.setdefault(kind + "_calls", []).append(entry)


def snapshot():
    """The record's `cost` field."""
    c = _counts
    missing = _extra.get("llm_tokens_missing", 0)
    tokens = lambda k: None if missing else c.get(k, 0)
    propose = _extra.get("propose_calls", [])
    collect = _extra.get("collect_calls", [])
    subgraphs = _extra.get("subgraphs", [])
    total = lambda calls, k: sum(x[k] for x in calls)
    return {
        "wall_s": time.perf_counter() - _extra["wall_start"] if "wall_start" in _extra else None,
        "llm": {
            "calls": c.get("llm_calls", 0),                 # run_llm invocations
            "agent_step_calls": c.get("llm_agent_step", 0),  # of which Thought/Action steps
            "attempts": c.get("llm_attempts", 0),            # API requests sent
            "retries": c.get("llm_attempts", 0) - c.get("llm_success", 0),
            "prompt_tokens": tokens("llm_prompt_tokens"),
            "completion_tokens": tokens("llm_completion_tokens"),
            "calls_without_usage": missing,
            "time_s": c.get("llm_s", 0.0),
        },
        "gnn": {
            "calls": c.get("gnn_calls", 0),
            "time_s": c.get("gnn_s", 0.0),
            "sampler_s": c.get("gnn_sampler_s", 0.0),
            "forward_s": c.get("gnn_forward_s", 0.0),
            "subgraph_nodes_edges": subgraphs,
        },
        "propose": {
            "count": len(propose),
            "time_s": total(propose, "total_s"),
            "biencoder_s": total(propose, "biencoder_s"),
            "prior_s": total(propose, "prior_s"),
            "slot_scoring_s": total(propose, "slot_scoring_s"),
            "gnn_s": total(propose, "gnn_s"),
            "llm_s": total(propose, "llm_s"),
            "other_s": total(propose, "other_s"),
            "latencies_s": [x["total_s"] for x in propose],
            "per_call": propose,
        },
        "collect": {
            "count": len(collect),
            "time_s": total(collect, "total_s"),
            "gnn_s": total(collect, "gnn_s"),
            "gnn_calls": total(collect, "gnn_calls"),
            "latencies_s": [x["total_s"] for x in collect],
        },
    }
