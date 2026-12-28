#!/usr/bin/env python3
"""
Together/split study for the multi-resource VRP-RPD decoder (instances up to 100 customers).

Does splitting a customer's units lower the makespan? Four arms, uniform crossover, random start:
    earliest_t0     earliest-agent, theta 0    units fully independent
    earliest_t0.5   earliest-agent, theta 0.5  unit 2 chooses together or split
    earliest_t1     earliest-agent, theta 1    together whenever the vehicle can
    hint_t0.5       hint-first,     theta 0.5  agent-rule comparison
9 instances (rho50_random_s1) x 5 seeds x 600 s, 1 GPU and 3 islands per run
(300n per island, elite 0.175, mutant 0.10, rho_e 0.675, migration 100 / delay 1).

Every run is replayed through mr_sim.py; <out>/results.csv is rewritten after each run.
Resumable: a run that is already finished and passes the replay is skipped. Seeds are the
outer loop, so a partial study is still balanced.

    python3 scripts/run_theta_study.py            # or --dry-run
"""
import argparse, csv, json, os, queue, subprocess, threading, time
from pathlib import Path

from check_decoder import read_matrix, read_pairs, replay_prefix

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TAG = "rho50_random_s1"
INST = ["gr17", "gr21", "gr24", "bays29", "gr48", "eil51", "berlin52", "kroA100", "eil101"]
FLEET = {"gr17": (3, 5), "gr21": (3, 5)}          # all others (6, 4)
ARMS = [("earliest_t0", "earliest", 0.0), ("earliest_t0.5", "earliest", 0.5),
        ("earliest_t1", "earliest", 1.0), ("hint_t0.5", "hint", 0.5)]
SEEDS = [1001, 2001, 3001, 4001, 5001]

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--binary", default=str(ROOT / "build" / "mr_solver"))
ap.add_argument("--out", default=str(ROOT / "results" / "theta_study"))
ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
ap.add_argument("--budget", type=float, default=600)
ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()

out = Path(a.out)
inst = {}
for i in INST:
    m, k = FLEET.get(i, (6, 4))
    d = DATA / i
    inst[i] = dict(m=m, k=k, D=read_matrix(d / "distance_matrix" / f"{i}_matrix.csv"),
                   p=read_pairs(d / "job_times" / "base" / "job_times.csv", float),
                   r=read_pairs(d / "requirements" / TAG / "requirements.csv", int))
rows, lock = [], threading.Lock()
jobs = [(i, arm, s) for s in map(int, a.seeds.split(",")) for i in reversed(INST) for arm in ARMS]


def paths(i, arm, s):
    return str(out / i / f"{arm[0]}_s{s}")


def command(i, arm, s):
    d, q = DATA / i, inst[i]
    return [a.binary, f"{d}/distance_matrix/{i}_matrix.csv", f"{d}/job_times/base/job_times.csv",
            str(q["m"]), str(q["k"]), "1", "3", str(300 * len(q["p"])), "2000000000", str(s),
            "--time-budget", str(a.budget), "--elite-pct", "0.175", "--mutant-pct", "0.1",
            "--rhoe", "0.675", "--migration-interval", "100", "--migration-delay", "1", "--decoder-rule", arm[1], "--requirements", f"{d}/requirements/{TAG}/requirements.csv",
            "--together-theta", str(arm[2]), "--trace-prefix", paths(i, arm, s)]


def check(i, arm, s):
    """(ok, message, makespan) of a finished run."""
    pre, q = paths(i, arm, s), inst[i]
    try:
        ok, msg = replay_prefix(pre, q["D"], q["p"], q["r"], q["k"], q["m"])
        return ok, msg, json.load(open(pre + "_summary.json"))["reported_best"]
    except (OSError, ValueError, KeyError) as e:
        return False, repr(e), None


def record(i, arm, s, ok, mk):
    with lock:
        rows.append((i, arm[0], s, mk, ok))
        with open(out / "results.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["instance", "arm", "seed", "makespan", "replay_ok"])
            w.writerows(sorted(rows, key=lambda r: (INST.index(r[0]), r[1], r[2])))
        return len(rows)


def worker(gpu, todo):
    while True:
        try:
            i, arm, s = todo.get_nowait()
        except queue.Empty:
            return
        pre = paths(i, arm, s)
        with open(pre + ".log", "w") as log:
            rc = subprocess.run(command(i, arm, s), stdout=log, stderr=subprocess.STDOUT,
                                env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)).returncode
        ok, msg, mk = check(i, arm, s) if rc == 0 else (False, f"exit code {rc}", None)
        n = record(i, arm, s, ok, mk)
        print(f"{time.strftime('%F %T')} [{n}/{len(jobs)}] gpu{gpu} {i} {arm[0]} s{s} "
              f"{'ok' if ok else 'FAIL'} {msg}", flush=True)


todo = queue.Queue()
for j in jobs:
    (out / j[0]).mkdir(parents=True, exist_ok=True)
    done = os.path.exists(paths(*j) + "_summary.json") and check(*j)
    if done and done[0]:
        record(*j, True, done[2])
    else:
        todo.put(j)
gpus = a.gpus.split(",")
print(f"{len(jobs)} runs, {todo.qsize()} to do, {a.budget:g} s each on {len(gpus)} GPUs "
      f"(~{-(-todo.qsize() // len(gpus)) * a.budget / 3600:.1f} h)", flush=True)
if a.dry_run:
    print(" ".join(command(*jobs[0])))
else:
    ts = [threading.Thread(target=worker, args=(g, todo)) for g in gpus]
    [t.start() for t in ts]
    [t.join() for t in ts]
    bad = [r for r in rows if not r[4]]
    print(f"finished: {len(rows)} runs, {len(bad)} failed {bad}", flush=True)
