#!/bin/bash
# Model D tuning: train on the 12,162 fit rows, answer the 1,342 validation questions, score them (val only).
#   cd <QnA folder>/code/slurm && sbatch D_tune.slurm <k> <ex_tokens>      e.g. sbatch D_tune.slurm 2 384
# Resumable: if the job hits its time limit, submit the same command again. Finished stages are skipped,
# training resumes from its last checkpoint and generation from its .partial.csv.
#SBATCH --job-name=qnaD_tune
#SBATCH --partition=debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err

K=${1:-2}; EX=${2:-384}; REP=1.1
TAG=tune_k${K}_ex${EX}
set -euo pipefail
echo "== Node: $(hostname) | Job ID: ${SLURM_JOB_ID:-local} | $(date) =="

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1   # compute nodes have no internet
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate qna        # separate env with the team's pinned versions (made by D_setup.sh)

# the login-node disable flag (-1) must not be inherited by the job
if [ "${CUDA_VISIBLE_DEVICES:-}" = "-1" ]; then unset CUDA_VISIBLE_DEVICES; fi
python -c "import torch; assert torch.cuda.is_available(), \"no GPU in this job\"; print(\"GPU:\", torch.cuda.get_device_name(0), \"| torch\", torch.__version__)"

# sbatch is run from <QnA folder>/code/slurm, so the QnA folder is two levels up
BASE=$(cd "${SLURM_SUBMIT_DIR:-$PWD}/../.." && pwd)
[ -f "$BASE/code/modeld_utils.py" ] || { echo "run sbatch from <QnA folder>/code/slurm (BASE=$BASE)"; exit 1; }
echo "QnA folder: $BASE"
cd "$BASE/code"

python modeld_train.py --base "$BASE" --run tune --tag "$TAG" --k "$K" --ex-tokens "$EX"
python modeld_generate.py --base "$BASE" --tag "$TAG" --sets val --repetition-penalty "$REP"
# flock: both tune jobs may finish together, and evaluate.py rewrites reports/scores.csv
flock "$BASE/reports/.scores.lock" \
  python evaluate.py --base "$BASE" --split val --pred "$BASE/preds/D_${TAG}_rep${REP}_val.csv"
echo "== done $(date) =="
