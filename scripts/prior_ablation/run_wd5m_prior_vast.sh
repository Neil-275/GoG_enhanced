#!/usr/bin/env bash
# wikidata5m test_subset_500 agent runs for the relation-prior ablation (noprior, pretrain) on vast.ai, one after
# another: one KGInterface (two NetworkX graphs, peak RSS ~48 GB) at a time. Flags mirror the main run
# 20261203_065730 (--propose_mode prob --representative_only --collect_predict --predict_mode always; local_ppr is
# on by default for wikidata5m); only --prior_variant changes. GNU time records peak RSS and elapsed time
# (apt-get install -y time).
#
# Setup beyond vast/README.md: brink_dataset/ with test_subset_500.tsv, data_for_LP/weights/wikidata5m/,
# relation_inference/model/wikidata5m_{finetune,pretrain}.pt, results/calibration_results/*wikidata5m*_localpush.pkl,
# and a .env holding OPENAI_API_KEY only (chmod 600; delete it afterwards). Run inside tmux, from the repo root:
#
#   bash scripts/prior_ablation/run_wd5m_prior_vast.sh            # both variants
#   bash scripts/prior_ablation/run_wd5m_prior_vast.sh noprior    # one variant
cd "$(dirname "$0")/../.." || exit 1
source "${CONDA_DIR:-$HOME/miniforge3}/etc/profile.d/conda.sh"
conda activate hybkgqa
LOG=${LOG:-/workspace/wd5m_prior_logs}
mkdir -p "$LOG"
DS=brink_dataset/wikidata5m/test_subset_500.tsv
BASE="--dataset $DS --LLM_type gpt-4o-mini --propose_mode prob --representative_only --collect_predict --predict_mode always"
VARIANTS=${*:-noprior pretrain}

for v in $VARIANTS; do
  echo "[$(date '+%F %T')] START $v" | tee -a "$LOG/summary.txt"
  PYTHONUNBUFFERED=1 /usr/bin/time -v -o "$LOG/$v.time" python -m GoG.GoG $BASE --prior_variant "$v" > "$LOG/$v.log" 2>&1
  echo "[$(date '+%F %T')] END $v exit=$?" | tee -a "$LOG/summary.txt"
done
echo "ALL DONE" | tee -a "$LOG/summary.txt"
