# CLAUDE.md

Research code for LLM-agent question answering over an **incomplete** knowledge graph. There is no build system,
package manifest, or test suite: work happens through Python entry points and notebooks. Facts below describe branch
`feat/propose-collect-finish`; dated items are snapshots, so confirm them against the code before relying on them.

## Core work of this branch

**Problem.** Each benchmark (BRINK) question has a **hard answer** whose gold edge `q_entity -> hard_answer` is
dropped from the graph the agent walks (`G_inc`). The entity itself is often still reachable through a different
relation (1-hop from `q_entity` in 70/198 `family` and 434/540 `fb15k_237` test questions, measured 2026-11-27), but
not as an answer of the asked relation, so the agent needs a link predictor to recover the missing edge. The headline
question is whether the agent finds that answer, measured by `Hits@Hard`. Do not write that the hard answer is
"reachable only through the dropped edge".

**This branch's change.** It replaces the GoG loop `Search`/`Generate`/`Collect`/`Finish` with
**`Propose`/`Collect`/`Finish`**, making the GNN link predictor first-class evidence on every entity visit. Before,
Predict fired only on a detected "structural break" (about 2-13% of the time). Now `Search` and the trigger are gone
and Predict runs on every selected relation.

```
question -> LLM Thought/Action loop (up to --max_steps)
  Propose[e_current | q_sub]  one entity per call
     pick (relation, direction) slots -> observed edges in G_inc + GNN Predict -> labelled Observation
  Collect[a | b]              add answers to R_t, then fan out along their relation path
  Finish                      stop; R_t is the prediction
```

- **Propose** absorbs both jobs of `Search`. The agent chooses the next `e_current` inside its Thought, from any entity
  id seen earlier in the trajectory; no navigation action or ranking module exists. Observations label observed and
  predicted candidates separately.
- **Collect fan-out** recovers the siblings Propose's top-K cap hid: it traces `e`'s relation path to the topic entity
  through first-production-wins `provenance`, replays that path on `G_inc`, and adds the whole frontier to `R_t`. The
  Observation reports only a count, because `e_current` selection reads the Observation text.
- **Two Propose modes**, chosen by `--propose_mode`:
  - `prob` (default, `GoG/prob_propose.py`, in `KGEnv.prob_propose_action`): LLM-free. Calibrated `P(r,d)` from the
    Propose-Predict baseline score times calibrated `P(e|r,d)` from the GNN, marginalised over slots. Only predicted
    entities are ranked and thresholded; observed ones are added unranked. The LLM still drives the Thought/Action loop.
  - `llm` (`KGEnv.propose`, `propose_action`): relation-selection and direction-specification prompts.
- **Relation prior** (`relation_inference/`): a small model predicting which `(relation, direction)` slot an entity is
  missing, from its relation-count profile alone. `prob` mode needs it for `P(r,d)`.

### Sources of truth

| Before you touch | Read |
|---|---|
| The action space, Propose, Predict, or Observation format | `thesis/paper/sections/methodology.tex` for the main config (`prob`; `% src:` comments point at the code), `KGEnv.propose`/`propose_action` for `llm` mode, plus Scope boundaries below |
| `collect_action`, `_collect_one`, `_trace_path`, `_record_provenance`, the Collect branch in `GoG.py` | [docs/Collect_fanout_instruction.md](docs/Collect_fanout_instruction.md) (decisions D1-D5 and invariants are settled) |
| `relation_inference/` model, data, or interface | `thesis/paper/sections/methodology.tex`, subsection "Relation prior" (`% src:` comments point at the notebooks and `relation_inference_model.py`) |
| Writing or editing the paper (`thesis/paper/`), or stating a claim about it | thesis/outline.md (claims and their wording), thesis/conventions.md (writing rules) |
| Planning, running or reporting an experiment, or quoting any number for the paper | thesis/experiments.md (protocol, runs, results) |

### Scope boundaries

Treat each of these as a **scope change to raise with the user** before implementing: a `Focus`/`Move` action, a hard
observed-only rule for `e_current`, a corroboration requirement before `Collect`, or batched multi-entity Propose. In
`llm` mode, confidence gating on Predict is also a scope change. In `prob` mode the threshold θ on calibrated `P(e)`
is the design: the paper's first contribution moves the gate from whether Predict runs to its output (thesis/outline.md),
so sweeping or changing θ is not a scope change.

### Deliberately broken or inert

- `--hard_only` is a no-op: `find_crucial_rel` still runs, but its only consumer was the deleted `search()`. The dropped
  gold edge can appear in results.
- `--ablate` selects the prompt and filename but ablates nothing. Re-implement either flag before reporting its numbers.
- `--sc_num > 1` can fire the GNN in both directions for one relation.
- Unreachable code in `GoG/` is ablation scaffolding, kept to switch experiments on and off. Leave it in place.
- `generate_call_count` keeps its old name for result-file compatibility; it counts Propose calls.

### Reading results

- `family` gold answer sets are incomplete. Before calling a miss an agent error, check the collected entities against
  `knowledge_graph_complete.tsv`. Fan-out precision on `family` is understated for the same reason.
- In labelled mode (no `--representative_only`), the `prompts_v4/examples` Evidence Policy can make the agent discard
  correct top GNN predictions (open as of 2026-09-14), so a "GNN adds little" result there may come from prompt
  wording. The main config is unaffected.
- Propose evaluation counts a slot correct if it matches a dropped edge between `q_entity` and the hard answer in
  either direction, on all test questions (`pipeline.Question.oracle`, the `gold_any_direction` block of
  `eval_prob_propose`). Calibration still fits on the single outgoing dropped edge (`calibration.gold_slot`).
- `evaluation.py` is the canonical evaluator (Hits@Any, Hits@Hard, Precision, Recall, F1, `HHR = Hits@Hard / Hits@Any`).
- `results/deprecated/` holds runs superseded for the paper; its README says why.

### Status (2026-11-08)

- **Toggles.** The `return` lines commented `Uncomment this line for testing ...` in `KGEnv.prob_propose_action` and
  `KGEnv.propose_action` turn Propose into a test harness that returns a tuple. As of 2026-11-26 the `prob` one is
  commented out and the `llm` one (`propose_action`) is live, so `--propose_mode llm` runs write every question with
  `prediction: None` plus an `error`, without stopping the run. Comment it out before an `llm` agent run and check the
  `error` field of results. `propose_action` has a second live test `return candidates` inside its relation loop, so
  remove both before an `llm` run (see `thesis/experiments.md`, "Propose `llm` so với `prob`").
- **Prompt by flag.** `--representative_only` (the main config) selects `prompts_v4/examples_representative`, which
  pools observed and predicted candidates into one unlabelled representative; the "corroborate predicted" Evidence
  Policy exists only in the labelled-mode `examples` files.
- **Calibration guard.** On since 2026-11-08: `load_calibration` in `GoG/prob_propose.py` checks `cfg`, `prior_path`,
  `predict_pool` and the GNN sampler signature. Files are `calibration_results_{dataset}_{variant}_{sampler}.pkl`
  (`variant` = `finetune`/`pretrain`/`noprior`, from `--prior_variant`; `sampler` = `localpush`/`matrix`, from
  `local_ppr`). Refit with `relation_inference/baseline/calibration.py`. The `_matrix` files are the old notebook
  fits with the sampler key backfilled (`sampler_backfilled: True`).
- **Prior models.** `relation_inference` input data was re-split by profile on 2026-10-25; all six
  `relation_inference/model/*_{pretrain,finetune}.pt` files are dated 2026-10-27, so they were retrained after it.
- **wikidata5m.** `KGEnv` needs `calibration_results_wikidata5m_*_localpush.pkl`, which only the vast.ai run fits
  (`notebooks/run_eval_bundle.py`, steps in `vast/README.md`). Local RAM
  (16 GB) cannot load the graph. `server_wd5m/` (local, gitignored) holds stale copies from an earlier server run; vast.ai pulls code from GitHub.

## Running

The project interpreter is `C:/Users/MTBH/anaconda3/envs/hybkgqa/python.exe`; `python` is not on PATH. Keep the GPU to
one job at a time (4 GB). API keys live in `.env` at the repo root. Run everything from the repo root.
`GoG/hybkgqa.yaml` records the environment.

```bash
python -m GoG.GoG --dataset brink_dataset/family/test.tsv --LLM_type gpt-4o-mini        # agent
python view_traces.py results/.../xxx_failed_cases.json --limit 10                      # read trajectories
python postprocess_predictions.py <predictions.jsonl>                                   # convert, failed cases, metrics
python evaluation.py --prediction_file <predictions.json> --output_file <metrics.json>
python -m relation_inference.baseline.run_baseline --dataset family --stages oracle,text,presence,full   # 1-hop reference
python -m relation_inference.baseline.eval_prob_propose --dataset family                # prob Propose alone
```

- `--dataset` needs the form `brink_dataset/<name>/...` with forward slashes: `<name>` is `split("/")[1]` and selects
  the KG and GNN config. The TSV needs `id`, `question`, `q_entity`, `answer`, `hard_answer`.
- Non-test runs write `results/<LLM>/<dataset>/..._predictions_<timestamp>.jsonl`, each with its own log, and postprocess
  automatically. Every run is a fresh file, so `--force` and resume have no effect outside `--test`. Each record stores
  the command line that produced it.
- `--test` runs the first 3 rows into a fixed filename. `--run_fail_case <path>` reruns ids from a failed-cases JSON.
- Experiment flags live in the `GoG/GoG.py` argparse block, including `--include_score`, `--representative_only`,
  `--collect_predict`, `--type_check`, `--direction_blind_observed`, `--no-collect_fanout` (Collect adds only named
  entities; rejects `--collect_predict`), `--collect_fanout_max_hops`, `--ablate_collect`,
  and `--predict_mode {always,trigger,off}` (prob mode only: GNN on every selected slot, only on slots with no
  `G_inc` edge at the node, or never; `off` rejects `--collect_predict`).

## Code map

- `GoG/GoG.py`: driver. `find_answer` runs the loop; Collect runs after the record is appended so `KGEnv` can attach its
  fan-out log.
- `GoG/GoG_env_tools.py`: `KGEnv`, the actions. It is reused across questions, so per-question state resets in
  `assign_query`.
- `GoG/GoG_env_utils.py`: rendering, argument parsing, path trace and replay helpers.
- `GoG/prob_propose.py`: LLM-free Propose. `tau` (`MASS = 0.95`) and `theta` (`THETA = 0.1` since 2026-12-03, was 1)
  are module constants used as constructor defaults; `KGEnv` passes neither and no flag sets them. Before 2026-12-03
  `propose_question` re-assigned both to the same values on every call. Collect replay reads `prob_propose.theta`.
- `GoG/kg_interface.py`: `KGInterface` loads triples, relations, and NetworkX graphs. `KGEnv` needs the graphs;
  `args={"build_nx_graphs": False}` is for data preparation only.
- `GoG/gnn_interface.py`: `OneShotInterface` wraps the GNN and PPR sampler. Call `assign_graph(kg)` before `predict_topk`;
  `known=False` filters existing edges, giving the candidates Predict shows.
- `GoG/prompts_v4/`: live prompts; `GoG.py` picks the `examples*` file from the flags. `prompts_v3` and `prompts_v2` are
  archives that no longer match the dispatcher.
- `relation_inference/baseline/`: `pipeline.py` is the deterministic 1-hop Propose-Predict baseline, whose score
  `prob_propose.py` reuses. `T` is redundant there and the HHR criterion picks degenerate large-K configs, so flag both
  when comparing.
- `one_shot_subgraph/`: vendored ICLR 2024 GNN, trained separately. See its `README.md`; `--brink` reads BRINK-format data.
- `gnn_config.py`: per-dataset GNN hyperparameters and checkpoints under `data_for_LP/weights/<dataset>/`.

## Data

`brink_dataset/`, `data_for_LP/`, `results/`, and `exp_run/` are gitignored and local.

- **Two id spaces** must stay consistent. BRINK ids come from `brink_dataset/<name>/`, and GNN ids from
  `data_for_LP/id_processed/<name>/`. `OneShotInterface` builds its mapping from the assigned `KGInterface`, and
  `data_for_LP/README.md` explains why both exist. `family` relations differ by an `_of` suffix between the two; look for
  silent label mismatches like this when adding a dataset.
- **Adding a KG** touches `DATASET_CONFIG_MAP`, `one_shot_subgraph_config`, `data_for_LP/id_processed/<name>/`, plus the
  prob-Propose pieces listed under Status.
- **wikidata5m** has 20.5M edges, 4.59M entities, and 822 relations. A full `KGInterface` costs about 55 GB and 70
  minutes, so use the ~64 GB server. `KGInterface` replaces relation ids with labels from `relation_labels.txt`
  (originals in `kg.relation_ids`).
- **wikidata5m questions.** `{split}_cleaned_final.tsv` has no `hard_answer`, so `GoG.py` fails on it; only the
  `smoke_cleaned_final*.tsv` files from `create_smoke_subset.py` carry the column. Smoke contains 250 test questions, so
  exclude them from any final test numbers. Where `q` is the gold edge's tail, gold answers the inverse of the question
  text (445 rows, 31 in smoke); this is a benchmark property the user chose to leave as is.

## Conventions

- File notes: [docs/file_notes.md](docs/file_notes.md) holds a one-line note per file already read. Check it before
  opening a file; after reading a file it lacks, add that file's line in the same turn.
- Prove a bug claim by running the code, then report the output.
- Spawn a sub-agent only when the user asks for one.
- Commit only after the user agrees to the commit.
- Run `nvidia-smi` before starting any GPU job, and start it only when the GPU is free.
- Edit live code under `GoG/` and `one_shot_subgraph/`. `exp_run/` and `*.zip` are frozen experiment snapshots.
- `offline_evaluation.py` is legacy. Root-level scripts and notebooks are independent one-offs, so read each docstring.
- Vietnamese READMEs (`GoG/README.md`, `data_for_LP/README.md`, `brink_dataset/*/README.md`) hold setup details for
  their folders.
