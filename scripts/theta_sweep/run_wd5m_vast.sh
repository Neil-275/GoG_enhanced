#!/usr/bin/env bash
# wikidata5m test_subset_500 agent runs for the theta sweep (thesis/experiments.md, "Quét ngưỡng θ") on vast.ai, one
# after another: one KGInterface (two NetworkX graphs, peak RSS ~48 GB) at a time. Flags mirror the main run
# 20261203_065730 (--propose_mode prob --representative_only --collect_predict --predict_mode always; local_ppr is on
# by default for wikidata5m); only --theta changes. theta = 0.1 is that main run, so it is not rerun. 0.02 goes last:
# it fans out the most. GNU time records peak RSS and elapsed time (apt-get install -y time).
#
# Setup beyond vast/README.md: brink_dataset/ with test_subset_500.tsv, data_for_LP/weights/wikidata5m/,
# relation_inference/model/wikidata5m_finetune.pt, results/calibration_results/calibration_results_wikidata5m_finetune_localpush.pkl,
# and a .env holding OPENAI_API_KEY only (chmod 600; delete it afterwards). Run inside tmux, from the repo root:
#
#   bash scripts/theta_sweep/run_wd5m_vast.sh               # 0.05 0.2 0.5 0.02
#   bash scripts/theta_sweep/run_wd5m_vast.sh 0.5 0.02      # some values only
cd "$(dirname "$0")/../.." || exit 1
source "${CONDA_DIR:-$HOME/miniforge3}/etc/profile.d/conda.sh"
conda activate hybkgqa
LOG=${LOG:-/workspace/wd5m_theta_logs}
mkdir -p "$LOG"
git rev-parse HEAD > "$LOG/code_version.txt"
git status --short >> "$LOG/code_version.txt"
DS=brink_dataset/wikidata5m/test_subset_500.tsv
BASE="--dataset $DS --LLM_type gpt-4o-mini --propose_mode prob --representative_only --collect_predict --predict_mode always"
THETAS=${*:-0.05 0.2 0.5 0.02}

for t in $THETAS; do
  echo "[$(date '+%F %T')] START theta $t" | tee -a "$LOG/summary.txt"
  PYTHONUNBUFFERED=1 /usr/bin/time -v -o "$LOG/theta$t.time" python -m GoG.GoG $BASE --theta "$t" > "$LOG/theta$t.log" 2>&1
  echo "[$(date '+%F %T')] END theta $t exit=$?" | tee -a "$LOG/summary.txt"
done
echo "[$(date '+%F %T')] ALL DONE $THETAS" | tee -a "$LOG/summary.txt"
