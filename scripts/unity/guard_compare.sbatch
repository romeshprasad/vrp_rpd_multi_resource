#!/bin/bash
# Job 2: improved guard against no guard. 7 instances x 3 requirement sets x 2 arms = 42 tasks,
# 20 minutes each on one GPU. Earliest-agent, requirements 1..10.
#SBATCH --job-name=mr_guard
#SBATCH --partition=gpu,uri-gpu
#SBATCH --constraint=l40s
#SBATCH --array=0-41%40
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/unity/env.sh
INST=(eil101 kroA100 berlin52 eil51 gr48 bays29 gr24)
ARM=(guard noguard)
t=$SLURM_ARRAY_TASK_ID
arm=${ARM[$((t % 2))]}; inst=${INST[$((t / 2 % 7))]}; set=$((t / 14 + 1))
# One output directory per task, so tasks never write the same results.csv.
python3 scripts/run_guard_study.py --req-max 10 --budget 1200 --rule earliest \
    --instances "$inst" --sets "$set" --arms "$arm" --gpus "${CUDA_VISIBLE_DEVICES:-0}" \
    --out "results/guard_new/${inst}_s${set}_${arm}"
