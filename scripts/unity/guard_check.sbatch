#!/bin/bash
# Job 1: build, check that the improved guard changes no schedule, measure its speed.
#SBATCH --job-name=mr_check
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
OLD=6daa625                                     # last commit with the old guard
rm -rf build_old_src && mkdir build_old_src
git archive $OLD solver | tar -x -C build_old_src
cmake -S . -B build && cmake --build build -j 8
cmake -S . -B build_old -DSOLVER_DIR="$PWD/build_old_src/solver"
cmake --build build_old -j 8 --target mr_solver schedule_hash
mkdir -p results/checks

build/test_decoder 20000 1 10
build/schedule_hash 200000 1 > results/checks/new.txt
build_old/schedule_hash 200000 1 > results/checks/old.txt
cmp results/checks/old.txt results/checks/new.txt
echo "old and improved guard: $(wc -l < results/checks/new.txt) random schedules, all identical"
python3 scripts/check_decoder.py tiny --gpus "${CUDA_VISIBLE_DEVICES:-0}"
python3 scripts/guard_speed.py --old build_old/mr_solver
echo "ALL CHECKS PASSED"
