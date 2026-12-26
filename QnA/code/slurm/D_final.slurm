#!/bin/bash
# Model D final: train on all 13,504 train rows with the chosen settings, then answer test + unseen.
#   cd <QnA folder>/code/slurm && sbatch D_final.slurm <k> <ex_tokens> <rep>    e.g. sbatch D_final.slurm 2 384 1.1
# Run ONLY after the settings are chosen on the validation slice. D_test.csv is scored once, on Drive.
# Resumable: if the job hits its time limit, submit the same command again.
#SBATCH --job-name=qnaD_final
#SBATCH --partition=debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=10:00:00
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err

K=${1:?usage: sbatch D_final.slurm <k> <ex_tokens> <rep>}; EX=${2:?ex_tokens}; REP=${3:?repetition penalty}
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

python modeld_train.py --base "$BASE" --run final --tag final --k "$K" --ex-tokens "$EX"
python modeld_generate.py --base "$BASE" --tag final --sets test unseen --repetition-penalty "$REP"
md5sum "$BASE/preds/D_test.csv" "$BASE/preds/D_unseen.csv"
echo "== done $(date) =="
