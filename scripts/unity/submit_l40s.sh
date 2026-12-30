#!/bin/bash
# L40S experiments. From the repository root on a Unity login node:
#   bash scripts/unity/submit_l40s.sh check          build, checks, speed
#   bash scripts/unity/submit_l40s.sh trial          eil51 and eil101, set 1, 5 minutes per run
#   bash scripts/unity/submit_l40s.sh main           7 instances; 1..4: 10 sets; 1..10: 3 sets x 3 seeds; 20 minutes
# Add --dry-run to see the size of a study without submitting. Submitting a study again
# only repeats what is missing. Settings from the environment:
#   ARMS      arms separated by + (names in scripts/run_guard_study.py)
#             To add an arm later, name the old arms too, once their jobs have ended: finished
#             runs are kept, but results.csv lists only the arms named.
#   POP       population per island (default 30000)
#   PARALLEL  most array tasks at the same time (default 16; the PI group shares its GPU limit)
#   AFTER     job id that must succeed first, e.g. the check
# Results: python3 scripts/collect_study.py results/l40s/<trial|main>
set -euo pipefail
cd "$(dirname "$0")/../.."
what=${1:-}; dry=${2:-}
[[ -z "$dry" || "$dry" == --dry-run ]] || { echo "unknown option $dry"; exit 1; }
ARMS=${ARMS:-noguard+learned+safety_net_learned}
POP=${POP:-30000}
PARALLEL=${PARALLEL:-16}
mkdir -p logs results/l40s
if [[ "$what" == check ]]; then
    [[ -n "$dry" ]] && { echo "would submit scripts/unity/l40s_check.sbatch"; exit; }
    echo "check: job $(sbatch --parsable scripts/unity/l40s_check.sbatch)"
    exit
fi
OUT=results/l40s/$what
JOBS=$OUT/jobs.txt
lines() {
    case $what in
    trial) BUDGET=300
        for r in 4 10; do for i in eil101 eil51; do echo "$i $r 1 1001"; done; done ;;
    main) BUDGET=1200                           # set by set, so that a partial study is balanced
        for s in 1 2 3 4 5 6 7 8 9 10; do for i in eil101 kroA100 berlin52 eil51 gr48 bays29 gr24; do
            echo "$i 4 $s 1001"
            if ((s <= 3)); then for x in 1001 1002 1003; do echo "$i 10 $s $x"; done; fi
        done; done ;;
    *) echo "usage: $0 check|trial|main [--dry-run]" >&2; exit 1 ;;
    esac
}
lines > /dev/null                               # sets BUDGET; stops on a wrong name
mkdir -p "$OUT"
lines > "$JOBS"
n=$(wc -l < "$JOBS"); plus=${ARMS//[^+]/}; arms=$((${#plus} + 1))
minutes=$((arms * (BUDGET + 60) / 60 + 15))     # a minute per run for start-up and checks
echo "$what: $n tasks x $arms arms x $((BUDGET / 60)) min = $((n * arms * BUDGET / 3600)) GPU-hours, up to $PARALLEL GPUs, limit $minutes min per task"
echo "arms: $ARMS    population per island: $POP"
[[ -n "$dry" ]] && exit
[[ -x build_l40s/mr_solver || -n "${AFTER:-}" ]] || { echo "run the check first (no build_l40s/mr_solver)"; exit 1; }
id=$(sbatch --parsable --array="0-$((n - 1))%$PARALLEL" --time="$minutes" ${AFTER:+--dependency=afterok:$AFTER --kill-on-invalid-dep=yes} \
     --export=ALL,JOBS="$JOBS",ARMS="$ARMS",POP="$POP",BUDGET="$BUDGET",OUT="$OUT" scripts/unity/l40s_study.sbatch)
echo "job $id    progress: squeue --me ;  python3 scripts/collect_study.py $OUT"
