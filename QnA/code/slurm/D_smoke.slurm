#!/bin/bash
# 15-minute check before the long jobs: prompt lengths for both training setups (dry run), then 8
# validation answers from the BASE model through the D prompt path. Writes nothing to checkpoints/ or preds/.
#   cd <QnA folder>/code/slurm && sbatch D_smoke.slurm 2 384
#SBATCH --job-name=qnaD_smoke
#SBATCH --partition=debug
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --error=slurm_logs/%x_%j.err

K=${1:-2}; EX=${2:-384}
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

python modeld_train.py --base "$BASE" --run final --tag dryrun --k "$K" --ex-tokens "$EX" --dry-run
python modeld_train.py --base "$BASE" --run tune  --tag dryrun --k "$K" --ex-tokens "$EX" --dry-run
python - "$BASE" "$K" "$EX" <<'PY'
import os, sys
base, k, ex = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
import modelc_utils as U, modeld_utils as D
fit, val = U.load_evaluate(base).get_validation_split(base)
val = val.head(8)
tok = U.load_tokenizer()
prompts, log = D.build_prompts(tok, D.load_retriever(base, fit), val, k=k, ex_tokens=ex)
print(log)
model = U.load_for_generation()
out = f'{base}/tmp_D_smoke.csv'
pred = D.generate_answers(model, tok, val['question_id'].tolist(), prompts, out,
                          max_new_tokens=200, repetition_penalty=1.1)
print(pred.head(3).to_string())
os.remove(out)
print('SMOKE TEST OK')
PY
