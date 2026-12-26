#!/bin/bash
#SBATCH --job-name=qna_final
#SBATCH --output=logs/%x_%j.out
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=48:00:00

# Submit through submit.sh, which passes LR, EPOCHS and REP chosen on the validation slice.
# Trains on all 13,504 train rows, then writes preds/C_test.csv and preds/C_unseen.csv and scores test.
# After a time-out, resubmit: finished work is skipped.
set -eo pipefail
source "$SLURM_SUBMIT_DIR/config.sh"
conda activate "$CONDA_ENV"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
nvidia-smi || echo "nvidia-smi could not run; continuing"

cd "$BASE/code"
if [ ! -f "$BASE/checkpoints/C/final/run_config.json" ]; then
    python modelc_train.py --base "$BASE" --run final --tag final --lr "$LR" --epochs "$EPOCHS"
fi

SETS=()
[ -f "$BASE/preds/C_test.csv" ] || SETS+=(test)
[ -f "$BASE/preds/C_unseen.csv" ] || SETS+=(unseen)
if [ ${#SETS[@]} -gt 0 ]; then
    python modelc_generate.py --base "$BASE" --tag final --sets "${SETS[@]}" --repetition-penalty "$REP"
fi
python evaluate.py --base "$BASE" --pred "$BASE/preds/C_test.csv"
