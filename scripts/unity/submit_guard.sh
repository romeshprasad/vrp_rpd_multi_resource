#!/bin/bash
# From the repository root on a Unity login node:
#   bash scripts/unity/submit_guard.sh
# Job 2 starts by itself, and only if every check in job 1 passes.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
one=$(sbatch --parsable scripts/unity/guard_check.sbatch)
two=$(sbatch --parsable --dependency=afterok:"${one%%;*}" --kill-on-invalid-dep=yes scripts/unity/guard_compare.sbatch)
echo "checks: job $one    comparison: job $two (starts after the checks pass)"
echo "progress: squeue --me ;  tail logs/mr_check_${one%%;*}.out"
