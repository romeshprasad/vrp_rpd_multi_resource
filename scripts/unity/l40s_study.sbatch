#!/bin/bash
# L40S step 2: one array task = one line of $JOBS (instance, largest requirement, set, seed),
# all arms one after the other on the same GPU. Submit with submit_l40s.sh, which sets
# --array and --time and passes JOBS, ARMS, BUDGET, POP and OUT.
#SBATCH --job-name=mr_l40s
#SBATCH --partition=uri-gpu
#SBATCH --constraint=l40s
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/unity/env.sh
source scripts/unity/need_l40s.sh
read -r inst rmax set seed < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$JOBS")
[[ -n "${seed:-}" ]] || { echo "no line $SLURM_ARRAY_TASK_ID in $JOBS"; exit 1; }
# One output directory per task, so tasks never write the same results.csv. Finished
# runs are skipped, so a task that failed or ran out of time can be submitted again.
python3 scripts/run_guard_study.py --binary "${BINARY:-build_l40s/mr_solver}" --rule earliest \
    --req-max "$rmax" --sets "$set" --seeds "$seed" --instances "$inst" --arms "${ARMS//+/,}" \
    --budget "$BUDGET" --population "$POP" --gpus "${CUDA_VISIBLE_DEVICES:-0}" --out "$OUT/${inst}_1to${rmax}_s${set}_seed${seed}"
