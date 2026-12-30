#!/usr/bin/env python3
"""
Part 2 of the deadlock study: does evolution avoid deadlock without the guard, and what
does the guard do to the makespan?

7 instances (gr24 .. eil101) x 10 requirement sets (unif1to4_s1..s10) x guard on / off,
300 s, 1 GPU and 3 islands per run. Earliest-agent, theta 0.5, uniform crossover.
The solver seed is fixed, so runs differ only in the requirements and
the two arms are paired on them.

Output <out>/results.csv, one row per run:
  best_deadlocked      the best schedule found is itself stuck (guard off only)
  dead_first/mid/last  share of the population that is deadlocked in the first popstats
                       sample, at half time and in the last sample (mean over islands)
  guard_refusals       dropoffs the guard postponed in the best schedule
  open_limit_units     open limit of the best schedule in units, 0 = none
--arms also takes the other guards in ARMS: write-back, fixed and learned open
limit, and one guarded island with two unguarded ones.
--seeds repeats every run with other solver seeds.
--rule hint and --arms noguard run the hint-first comparison.
--req-max 10 uses requirements above the vehicle capacity (sets unif1to10_s*).
Every run is replayed through mr_sim.py. Resumable; set by set, so a partial study is balanced.
"""
import argparse, csv, json, os, queue, subprocess, threading, time
from collections import defaultdict
from pathlib import Path

from check_decoder import read_matrix, read_pairs, replay_prefix

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
INST = ["gr24", "bays29", "gr48", "eil51", "berlin52", "kroA100", "eil101"]
ARMS = {"guard": [], "noguard": ["--no-deadlock-guard"],
        "guard_wb": ["--write-back", "0.05"],
        "limit50": ["--open-limit", "0.5"], "limit100": ["--open-limit", "1"],
        "learned": ["--learn-open-limit", "1.5"],
        "learned_wb": ["--learn-open-limit", "1.5", "--write-back", "0.05"],
        "islands": ["--island-guards", "0.5,none,none"],
        "safety_net": ["--island-guards", "0.5,none,none", "--safety-net", "10"],
        "safety_net_learned": ["--island-guards", "learn,none,none", "--learn-open-limit", "1.5", "--safety-net", "10"]}
M, K, SOLVER_SEED = 6, 4, 1001

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--binary", default=str(ROOT / "build" / "mr_solver"))
ap.add_argument("--out", default=str(ROOT / "results" / "deadlock" / "guard_study"))
ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
ap.add_argument("--budget", type=float, default=300)
ap.add_argument("--req-max", type=int, default=K, help="use the requirement sets unif1to<N>_s*")
ap.add_argument("--rule", default="earliest", choices=["earliest", "hint"])
ap.add_argument("--arms", default="guard,noguard")
ap.add_argument("--sets", default="1,2,3,4,5,6,7,8,9,10")
ap.add_argument("--seeds", default=str(SOLVER_SEED), help="solver seeds, comma separated")
ap.add_argument("--population", type=int, default=0, help="per island; 0 = 300 per customer")
ap.add_argument("--instances", default=",".join(INST))
a = ap.parse_args()
out = Path(a.out)
if set(a.arms.split(",")) - set(ARMS):
    ap.error(f"unknown arm in {a.arms}; known: {','.join(ARMS)}")

base = {i: (read_matrix(DATA / i / "distance_matrix" / f"{i}_matrix.csv"),
            read_pairs(DATA / i / "job_times" / "base" / "job_times.csv", float)) for i in INST}
jobs = [(i, s, arm, int(x)) for x in a.seeds.split(",") for s in a.sets.split(",") for i in reversed(INST) if i in a.instances.split(",") for arm in a.arms.split(",")]
rows, lock = {}, threading.Lock()


def prefix(i, s, arm, seed):
    return str(out / i / (f"r{s}_{arm}" + (f"_seed{seed}" if seed != SOLVER_SEED else "")))


def req_path(i, s):
    return DATA / i / "requirements" / f"unif1to{a.req_max}_s{s}" / "requirements.csv"


def command(i, s, arm, seed):
    d, n = DATA / i, len(base[i][1])
    return [a.binary, f"{d}/distance_matrix/{i}_matrix.csv", f"{d}/job_times/base/job_times.csv",
            str(M), str(K), "1", "3", str(a.population or 300 * n), "2000000000", str(seed), "--time-budget", str(a.budget), "--elite-pct", "0.175", "--mutant-pct", "0.1", "--rhoe", "0.675",
            "--migration-interval", "100", "--migration-delay", "1", "--decoder-rule", a.rule, "--requirements", str(req_path(i, s)), "--together-theta", "0.5",
            "--trace-prefix", prefix(i, s, arm, seed)] + ARMS[arm]


def dead_shares(pre, pop):
    by_t = defaultdict(list)
    with open(pre + "_popstats.csv", newline="") as f:
        for row in csv.DictReader(f):
            by_t[float(row["elapsed_s"])].append(int(row["penalized"]) / pop)
    ts = sorted(by_t)
    mean = [sum(by_t[t]) / len(by_t[t]) for t in ts]
    return mean[0], mean[len(mean) // 2], mean[-1]


def evaluate(i, s, arm, seed):
    """Row for results.csv, or a string describing the failure."""
    pre = prefix(i, s, arm, seed)
    try:
        r = read_pairs(req_path(i, s), int)
        ok, msg = replay_prefix(pre, *base[i], r, K, M)
        if not ok:
            return msg
        q = json.load(open(pre + "_summary.json"))
        if (arm not in ("islands", "safety_net", "safety_net_learned") and q["deadlock_guard"] != (arm != "noguard")) or q["seed"] != seed:
            return "summary has the wrong guard setting or seed"
        dead = q["best_undone_ops"] > 0
        n, R = len(r), sum(r.values())
        if q["population_per_island"] != (a.population or 300 * n):
            return "summary has another population size"
        return [i, s, arm, n, R, f"{(R - n) / (M * K):.3f}", "" if dead else q["reported_best"], int(dead),
                q["best_guard_refusals"], q["generations"], *(f"{x:.4f}" for x in dead_shares(pre, q["population_per_island"])),
                seed, q.get("best_open_limit_units", 0)]
    except (OSError, ValueError, KeyError, IndexError) as e:
        return repr(e)


def record(job, res):
    with lock:
        rows[job] = res
        with open(out / "results.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow("instance set arm n R supply_ratio makespan best_deadlocked guard_refusals generations "
                       "dead_first dead_mid dead_last seed open_limit_units".split())
            w.writerows(rows[j] for j in sorted(rows, key=lambda j: (INST.index(j[0]), int(j[1]), j[3], j[2]))
                        if isinstance(rows[j], list))
        return len(rows)


def worker(gpu, todo):
    while True:
        try:
            job = todo.get_nowait()
        except queue.Empty:
            return
        with open(prefix(*job) + ".log", "w") as log:
            rc = subprocess.run(command(*job), stdout=log, stderr=subprocess.STDOUT,
                                env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)).returncode
        res = evaluate(*job) if rc == 0 else f"exit code {rc}"
        n = record(job, res)
        print(f"{time.strftime('%F %T')} [{n}/{len(jobs)}] gpu{gpu} "
              + (" ".join(map(str, res)) if isinstance(res, list) else f"{job} FAIL {res}"), flush=True)


todo = queue.Queue()
for j in jobs:
    (out / j[0]).mkdir(parents=True, exist_ok=True)
    res = evaluate(*j) if os.path.exists(prefix(*j) + "_summary.json") else ""
    record(j, res) if isinstance(res, list) else todo.put(j)
gpus = a.gpus.split(",")
print(f"{len(jobs)} runs, {todo.qsize()} to do, {a.budget:g} s each on {len(gpus)} GPUs", flush=True)
ts = [threading.Thread(target=worker, args=(g, todo)) for g in gpus]
[t.start() for t in ts]
[t.join() for t in ts]
bad = [j for j in jobs if not isinstance(rows.get(j), list)]
print(f"finished: {len(jobs)} runs, {len(bad)} failed {bad}", flush=True)
raise SystemExit(bool(bad))
