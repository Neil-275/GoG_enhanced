# File notes

One line per file an agent has read: what the file is for, and any gotcha the code does not confess. Read the note
before opening a file; after reading a file not listed here, add its line under the matching heading. When a note turns
out wrong or stale, fix it in place and keep the date. Notes are a cache of the files, so the file wins on conflict.

Format: `path` — purpose. Gotcha, if any. (YYYY-MM-DD of the last check)

## Agent (`GoG/`)

- `GoG/GoG.py` — driver: argparse flags, prompt-file selection, the Thought/Action loop (`--max_steps`, default 6),
  Collect after the record is appended, `Finish[...]` args added to the prediction. An empty answer set triggers one
  LLM call without the KG (`answer_question_without_kg`). (2026-12-08)
- `GoG/GoG_env_tools.py` — `KGEnv`: `prob_propose_action` (Observation, `--representative_only` pool and seeded draw),
  provenance, `collect_action` / `_collect_one` / `_replay_path` / `_collect_predict`. (2026-12-08)
- `GoG/GoG_env_utils.py` — rendering of triples and representative rows, `parse_propose_argument`, `trace_path`,
  `replay_path` (path confidence = product of edge P, max-merged, predicted arrivals cut at theta). (2026-12-08)
- `GoG/prob_propose.py` — LLM-free Propose: `P(r,d)`, slot selection by mass/cap, `P(e|r,d)`, `P(e)`, theta; calibration
  loading and guard; prior variants; `--predict_mode`. Constants `MASS`, `THETA`, `PREDICT_POOL`, `BASELINE_CFG`. (2026-12-08)
- `GoG/kg_interface.py` — `KGInterface` (triples, relations, NetworkX graphs, `drop_edges`) and the module-level
  bi-encoder `embed_model` = `all-MiniLM-L6-v2`; relation labels are embedded unshortened. (2026-12-08)
- `GoG/gnn_interface.py` — `OneShotInterface.predict_topk`; `known=False` is the existence filter (drops observed far
  ends before top-k). (2026-12-08)
- `GoG/prompts_v4/examples_representative` — prompt of the main config: three actions, bracket notation, three worked
  examples; no rule about predicted entities. (2026-12-08)
- `GoG/prompts_v4/examples_representative_no-fanout`, `..._no-fanout_multi` — the same prompt for `--no-collect_fanout`,
  showing 1 entity per slot or several (`--n_representatives` > 1). Collect promises no siblings; examples collect at
  once, then Propose again. Edit the main prompt and these together. (2026-12-16)

## Link predictor

- `gnn_config.py` — per-dataset GNN and sampler settings and checkpoints. fb15k_237 `n_layer: 8` is correct although
  its checkpoint is named `brink_only_layer_5.pt` (verified in the state dict). (2026-12-08)
- `one_shot_subgraph/PPR_sampler.py` — matrix and local-push PPR samplers; `_local_push_compute` (Andersen push,
  teleport alpha), `_sample_local_subgraph` (top-N nodes, edge cap by PPR(h)+PPR(t)). Matrix `getPPRscores` only loads
  precomputed files. When a local-push subgraph hits the edge cap (fb15k_237: 330/535 queries at 30000 edges), line
  505 weights every edge with a Python list comprehension (78% of subgraph time in cProfile); left unvectorised on
  purpose so code matches the existing runs. (2026-12-09)
- `notebooks/convert_brink_2_link_pred.ipynb` — builds GNN training data `data_for_LP/id_processed/<ds>/*_brink.txt`:
  background = G_inc, queries = removed q -> hard edges of train/val/test questions. De-duplication is by identical
  triple only, so the reverse gold edge of 25/198 family and 20/540 fb15k test questions is a training query; the
  `facts_brink.txt` export drops G_inc's first row (read as a header). (2026-12-08)

## Relation prior and Propose baseline (`relation_inference/`)

- `relation_inference/baseline/pipeline.py` — 1-hop Propose-Predict baseline: `Question`, `SlotSpace`, candidate
  sources, slot score `g(s)` reused by prob Propose. (2026-12-08)
- `relation_inference/baseline/eval_prob_propose.py` — prob Propose once at `q_entity`, no agent. Writes the report and
  per-question `ranked` / `kept`; stored `P(e)` is rounded to 4 decimals, so re-thresholding can flip a tie at θ. (2026-12-16)
- `relation_inference/baseline/run_baseline.py` — stages and grid of the 1-hop baseline; `qa_row` / `summarize` are the QA
  metrics `eval_prob_propose` reuses (gold = answers plus hard). Only those helpers were read. (2026-12-16)
- `relation_inference/baseline/calibration.py` — fits `T_propose`, `T_predict` by grid NLL on val; `gold_slot` uses
  only the single outgoing removed edge. (2026-12-08)
- `relation_inference/relation_inference_model.py` — residual-MLP prior, trainer, `finetune()` (lr 5e-5, early stop
  on BRINK val questions). (2026-12-08)
- `relation_inference/create_data.ipynb` — prior training data: pretrain = masked-count samples of every G_inc profile;
  finetune = BRINK train questions; inputs equal to a val/test profile removed from both. (2026-12-08)
- `relation_inference/train_models.ipynb` — trains `model/<ds>_{pretrain,finetune}.pt`. (2026-12-08)

## Evaluation and analysis

- `evaluation.py` — canonical metrics; gold = answers ∪ hard answer; empty prediction scores 0. (2026-12-08)
- `results/deprecated/README.md` — runs and reports superseded for the paper, grouped, with the reason and the
  replacement for each group. (2026-12-09)
- `scripts/gnn_leak/leak_sensitivity.py` — agent metrics with and without the test questions whose gold edge was a GNN
  training query; writes `results/gnn_leak_sensitivity.json`. (2026-12-08)
- `scripts/fanout_ablation/compare_fanout.py` — Collect fan-out ablation: metrics, McNemar, step counts and results by
  gold-set size for the main run, A and B. Run timestamps are hardcoded. (2026-12-16)
- `scripts/prior_ablation/prior3_stats.py` — McNemar / Wilcoxon, bootstrap CI95 and Holm for the three prior runs.
  Run timestamps are hardcoded. (2026-12-16)

## Docs and paper

- `docs/New_agent_framework_instruction.md` — deleted 2026-12-13 (in git history). Question: keep the first
  Propose/Collect/Finish spec? Chosen: delete. It was written for `--propose_mode llm`; its still-true parts (Predict
  on every selected slot, `e_current` chosen from the whole trajectory, four scope limits) live in `CLAUDE.md`, and its
  "no confidence gating" line contradicted `prob` mode's θ. Rejected: keep and fix only `CLAUDE.md` (sections on
  relation selection, `local_context` and labelling would still mislead); add a scope header (same, more upkeep);
  move to `docs/archive/` (same reference edits, and leaves a stale file for agents to read). The main config is
  described in `thesis/paper/sections/methodology.tex`.
- `docs/Collect_fanout_instruction.md` — settled Collect fan-out decisions D1-D5 and invariants. (2026-12-08)
- Deleted 2026-12-14 (in git history), so agents writing the paper cannot quote them. Question: which docs mislead
  paper writing? Chosen: delete four. `docs/eval_plan_wikidata5m.md` (2026-11-08 plan, already run; filtered to
  questions with one dropped edge, against the 2026-12-08 full-test decision); `docs/agent_trajectory_stats.md`
  (stats on the superseded `20261107` runs, misattributed misses to Evidence Policy); `docs/relation_inference.md`
  (old single-stage `family` prior; `methodology.tex` "Relation prior" replaces it);
  `docs/wikidata5m-local-push-memory-proposal.md` (unimplemented, unreferenced). Rejected: moving them to an archive
  folder, which agents would still find and read.
- `docs/paper_structure.md` — advisor's hourglass paper structure (Vietnamese). (2026-12-08)
- `thesis/outline.md` — paper positioning, the three contributions (Collect fan-out merged into the first, 2026-12-14) with their claim wording (written / not to be
  written), chapter outline mapped to `thesis/paper/sections/*.tex`. Holds no experiment numbers. (2026-12-09)
- `thesis/experiments.md` — shared protocol, every experiment with status, runs and numbers, open questions
  (Vietnamese). Older history (decisions log before the 2026-12-09 split): `git log --follow`. (2026-12-09)
- `thesis/conventions.md` — rules for writing the paper and for presenting and recording experiments. (2026-12-09)
- `thesis/paper/main.tex` — IEEEtran journal skeleton that `\input`s each `sections/*.tex`; no `.bib` yet. Only
  `methodology.tex` has content, the other sections are stubs. (2026-12-09)
- `thesis/paper/sections/methodology.tex` — Methodology draft; `% src:` comments map each paragraph to code, and
  `OPEN ISSUE` / `TODO` comments mark undecided points. (2026-12-08)

## Data

- `brink_dataset/<ds>/knowledge_graph_{incomplete,complete}.tsv` — G_inc and G*, no header, G_inc ⊂ G*. family 15,785 /
  17,615 edges; fb15k_237 (`private_id/`) 198,183 / 204,087. Question TSVs (`train/val/test.tsv`) have a header. (2026-12-08)
- `results/calibration_results/calibration_results_<ds>_<variant>_<sampler>.pkl` — fitted temperatures plus the setup
  they were fitted under (checked by `load_calibration`). (2026-12-08)
