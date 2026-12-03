#!/usr/bin/env bash
# wikidata5m test_subset_500 agent runs on vast.ai (run 2026-12-03 on commit e88d07c), one after another: the
# ~62 GiB machine fits one KGInterface (two NetworkX graphs, peak RSS ~48 GB) at a time. Flags mirror the main
# run 20261117 (--propose_mode prob --representative_only --collect_predict; local_ppr is on by default for
# wikidata5m). GNU time records peak RSS and elapsed time (apt-get install -y time).
#
# Setup beyond vast/README.md: brink_dataset/ with test_subset_500.tsv, data_for_LP/weights/wikidata5m/,
# relation_inference/model/wikidata5m_finetune.pt, results/calibration_results/*wikidata5m*_localpush.pkl, and
# a .env holding OPENAI_API_KEY only (chmod 600; delete it afterwards). Run inside tmux, from the repo root:
#
#   bash scripts/predict_ablation/run_wd5m_vast.sh
cd "$(dirname "$0")/../.." || exit 1
source "${CONDA_DIR:-$HOME/miniforge3}/etc/profile.d/conda.sh"
conda activate hybkgqa
LOG=${LOG:-/workspace/wd5m_logs}
mkdir -p "$LOG"
DS=brink_dataset/wikidata5m/test_subset_500.tsv
BASE="--dataset $DS --LLM_type gpt-4o-mini --propose_mode prob --representative_only"

run() {  # name extra-flags...
  local name=$1; shift
  echo "[$(date '+%F %T')] START $name" | tee -a "$LOG/summary.txt"
  PYTHONUNBUFFERED=1 /usr/bin/time -v -o "$LOG/$name.time" python -m GoG.GoG $BASE "$@" > "$LOG/$name.log" 2>&1
  local rc=$?
  echo "[$(date '+%F %T')] END $name exit=$rc" | tee -a "$LOG/summary.txt"
}

run main_always        --collect_predict --predict_mode always
run off                --predict_mode off
run trigger            --collect_predict --predict_mode trigger
run no_collect_predict --no-collect_predict --predict_mode always
echo "ALL DONE" | tee -a "$LOG/summary.txt"
