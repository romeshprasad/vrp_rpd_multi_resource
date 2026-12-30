#!/bin/bash
# L40S step 1: build for the L40S, run every check, measure generations per second.
# Submit with submit_l40s.sh.
#SBATCH --job-name=mr_l40s_check
#SBATCH --partition=gpu,uri-gpu
#SBATCH --constraint=l40s
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/unity/env.sh
source scripts/unity/need_l40s.sh
OLD=6daa625                                     # last commit with the first guard
rm -rf build_old_src && mkdir build_old_src
git archive $OLD solver | tar -x -C build_old_src
cmake -S . -B build_l40s -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build_l40s -j 8
cmake -S . -B build_l40s_old -DCMAKE_CUDA_ARCHITECTURES=89 -DSOLVER_DIR="$PWD/build_old_src/solver"
cmake --build build_l40s_old -j 8 --target mr_solver schedule_hash
mkdir -p results/l40s/checks

build_l40s/test_decoder 20000 1 10
build_l40s/schedule_hash 200000 1 > results/l40s/checks/new.txt
build_l40s_old/schedule_hash 200000 1 > results/l40s/checks/old.txt
cmp results/l40s/checks/old.txt results/l40s/checks/new.txt
echo "first and current guard: $(wc -l < results/l40s/checks/new.txt) random schedules, all identical"
python3 scripts/check_decoder.py tiny --binary build_l40s/mr_solver --gpus "${CUDA_VISIBLE_DEVICES:-0}"
python3 scripts/guard_speed.py --old build_l40s_old/mr_solver --new build_l40s/mr_solver --out results/l40s/speed
echo "ALL CHECKS PASSED"
