# Multi-resource VRP-RPD

Vehicle routing with resource pickup and delivery where a customer needs **one or more identical
resources**. A vehicle drops resource units at a customer, the customer processes for a fixed time
once *all* its units have arrived, and the units are then collected and reused elsewhere, by the
same or by other vehicles. The goal is the smallest makespan.

This repository has a GPU genetic algorithm (BRKGA) for the problem, a MILP, an independent
schedule checker, the instances, and the experiment scripts.

## Problem

- `m` vehicles leave the depot, each carrying `k` units.
- Customer `c` needs `r_c` units, which may arrive in several visits and on several vehicles.
  `r_c` may exceed `k`.
- Processing starts when the last unit arrives and takes `p_c`, whatever `r_c` is.
- Afterwards each unit can be collected by any vehicle with free space.
- Units standing at half-served customers cannot be used elsewhere. If all `m*k` units end up
  there, nothing can move: a **deadlock**.

## Requirements

- An NVIDIA GPU, CUDA Toolkit 12 or newer, CMake 3.18 or newer, and a C++17 compiler
- Python 3.10 or newer; `matplotlib` for the Gantt chart
- Gurobi and `gurobipy`, only for the MILP

## Build

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=89    # 80 A100, 86 RTX 30xx, 89 RTX 40xx / L40S, 90 H100
cmake --build build -j
```

## Solve one instance

```bash
mkdir -p results
D=data/gr24
build/mr_solver $D/distance_matrix/gr24_matrix.csv $D/job_times/base/job_times.csv \
    6 4 1 3 6900 1000000000 1001 \
    --requirements $D/requirements/unif1to10_s1/requirements.csv \
    --no-deadlock-guard --time-budget 60 --trace-prefix results/gr24
```

The numbers are: vehicles, capacity, GPUs, islands per GPU, population per island, maximum
generations, seed. Run `build/mr_solver` without arguments for all options.

`results/gr24_routes.csv` has one row per unit moved and `results/gr24_summary.json` the makespan and
settings. Check and draw the schedule:

```bash
python3 scripts/check_decoder.py replay -m 6 -k 4 results/gr24
python3 scripts/plot_gantt.py results/gr24_routes.csv gr24 unif1to10_s1 results/gantt_gr24
```

## Decoder

Every unit has a dropoff and a pickup, and each of these has a priority gene and an agent gene.
The full rules are at the top of `solver/mr_decoder.cuh`.

| option | meaning |
|---|---|
| `--decoder-rule earliest` | each job goes to the vehicle that can start it first (default) |
| `--decoder-rule hint` | each job goes to the vehicle named by its gene, if that vehicle can do it |
| `--together-theta F` | share of the agent gene that means "travel with the previous unit" (default 0.5) |
| `--open-limit F` | open a new customer only while the open ones need at most F x vehicles x capacity units |
| `--learn-open-limit MAX` | F is one extra gene per chromosome, between 0 and MAX |
| `--island-guards LIST` | one guard per island: `none`, `exact`, a limit F, or `learn` |
| `--safety-net N` | with `--island-guards`: guarded islands evolve in every N-th generation and only receive migrants |
| `--no-deadlock-guard` | allow deadlock and penalise it, instead of postponing dropoffs that lead to it |

Limits: 10 units per customer, 1024 units in total, 16 vehicles.

## Instances

`data/<instance>/` holds the distance matrix (node 0 is the depot), the processing times
(`job_times/base`) and the requirement sets:

| set | requirements | instances |
|---|---|---|
| `rho50_random_s1` | half of the customers need 2 units, the others 1 | all 9 |
| `unif1to4_s1` ... `s10` | uniform on 1..4 | gr24 to eil101 |
| `unif1to10_s1` ... `s3` | uniform on 1..10, above the vehicle capacity | gr24 to eil101 |

The locations come from TSPLIB. The fleet is 3 vehicles with 5 units for gr17 and gr21, and 6 vehicles
with 4 units for all others. `data/generate_requirements.py` creates further sets.

## Experiments

The scripts write to `results/`, use GPUs 0-7 unless `--gpus` says otherwise, replay every schedule
through the independent checker, and continue where they stopped if started again.

```bash
# together or split: 4 decoder settings, 9 instances, 5 seeds, 10 min per run
python3 scripts/run_theta_study.py

# how often random chromosomes deadlock (CPU)
build/deadlock_random data results/random.csv 10000 32 rho50_random_s1 unif1to4_s{1..10}

# deadlock guard on / off, requirements 1..4, 5 min per run
python3 scripts/run_guard_study.py --out results/guard_1to4

# requirements 1..10, 20 min per run; then hint-first
python3 scripts/run_guard_study.py --req-max 10 --sets 1,2,3 --budget 1200 --out results/guard_1to10
python3 scripts/run_guard_study.py --req-max 10 --sets 1,2,3 --budget 1200 --rule hint --arms noguard --out results/hint_1to10

# where units and vehicles spend their time
python3 scripts/resource_metrics.py results/guard_1to10 noguard 1,2,3
```

## Tests

```bash
build/test_decoder 5000 1 10                    # decoder properties on random instances (CPU)
build/schedule_hash 20000 1                     # one hash per schedule, to compare two decoder versions (CPU)
python3 scripts/check_decoder.py tiny           # solver against brute force on tiny instances
```

## Slurm (Unity cluster, L40S)

```bash
bash scripts/unity/submit_guard.sh              # from the repository root, on a login node
```

Job 1 builds the solver and checks that the current deadlock guard gives the same schedules as the first
version. Job 2 starts only if job 1 passes: guard on / off, 42 runs of 20 minutes on one GPU each.

## MILP

`scripts/mr_milp.py` covers requirements of 1 and 2 units. `scripts/mr_sim.py` is the checker, written
from the problem rules without using the MILP or the decoder.

```bash
cd scripts
python3 mr_verify.py hand random                # MILP against hand-made cases and brute force
python3 mr_run.py --inst gr17 --time 300        # solve one instance
```

## Third-party code

`src/kernels/bb_segsort/` is the segmented sort of Hou et al. (ICS 2017), Virginia Tech, under the GNU GPL;
see the notices in its files.
