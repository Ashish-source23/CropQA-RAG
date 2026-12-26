#!/bin/bash
#SBATCH --job-name=qna_tune
#SBATCH --output=logs/%x_%j.out
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=48:00:00

# Trains each setting on the fit rows and scores it on the validation slice with evaluate.py,
# then tries repetition penalty 1.1 on the best one. Pick the final settings from the table printed last.
# All settings run in this one job: the cluster allows 2 active jobs per user, and evaluate.py rewrites
# reports/scores.csv, so parallel jobs could lose a row. After a time-out, resubmit: finished work is skipped.
set -eo pipefail
source "$SLURM_SUBMIT_DIR/config.sh"
conda activate "$CONDA_ENV"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
nvidia-smi || echo "nvidia-smi could not run; continuing"

SETTINGS=("2e-4 1" "2e-4 2" "1e-4 2")      # learning rate, epochs

score_val() {      # adapter tag, repetition penalty, file name part
    local name="C_$1$3"
    if ! grep -qs "^$name,val," "$BASE/reports/scores.csv"; then
        [ -f "$BASE/preds/${name}_val.csv" ] || \
            python modelc_generate.py --base "$BASE" --tag "$1" --sets val --repetition-penalty "$2"
        python evaluate.py --base "$BASE" --pred "$BASE/preds/${name}_val.csv" --split val
    fi
}

cd "$BASE/code"
for s in "${SETTINGS[@]}"; do
    read -r LR EP <<< "$s"
    TAG="lr${LR}_ep${EP}"
    echo "===== $TAG"
    if [ ! -f "$BASE/checkpoints/C/$TAG/run_config.json" ]; then
        python modelc_train.py --base "$BASE" --run tune --tag "$TAG" --lr "$LR" --epochs "$EP"
    fi
    score_val "$TAG" 1.0 ""
done

# repetition penalty 1.1 only for the setting with the best validation ROUGE-L (saves 2 generations)
BEST=$(python - <<EOF
import pandas as pd
s = pd.read_csv('$BASE/reports/scores.csv')
s = s[(s['split'] == 'val') & s['model'].str.fullmatch(r'C_lr[^_]+_ep\d+')]
print(s.sort_values('rougeL_f')['model'].iloc[-1][2:])
EOF
)
echo "===== best setting: $BEST, trying repetition penalty 1.1"
score_val "$BEST" 1.1 "_rep1.1"
grep -E "^model,|^C_.*,val," "$BASE/reports/scores.csv" | cut -d, -f1,2,5-7
