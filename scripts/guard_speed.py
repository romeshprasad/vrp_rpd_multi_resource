#!/usr/bin/env python3
"""Old guard, improved guard and no guard on one GPU, with the setting of the experiments.

1. Same seed, fixed number of generations: both guards must give the same best schedule and the
   same improvements, generation by generation.
2. Generations per second of the three, --seconds each. Run it on a GPU nobody else is using.
"""
import argparse, csv, json, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--old", required=True, help="mr_solver built with the old guard")
ap.add_argument("--new", default=str(ROOT / "build" / "mr_solver"))
ap.add_argument("--out", default=str(ROOT / "results" / "guard_speed"))
ap.add_argument("--seconds", type=float, default=60)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
SIZE = {"gr24": 23, "eil51": 50, "kroA100": 99, "eil101": 100}


def run(name, binary, i, gens, seconds, extra=()):
    d, pre = ROOT / "data" / i, out / f"{i}_{name}"
    cmd = [binary, f"{d}/distance_matrix/{i}_matrix.csv", f"{d}/job_times/base/job_times.csv", "6", "4", "1", "3",
           str(300 * SIZE[i]), str(gens), "1001", "--time-budget", str(seconds), "--elite-pct", "0.175",
           "--mutant-pct", "0.1", "--rhoe", "0.675", "--migration-interval", "100", "--migration-delay", "1",
           "--decoder-rule", "earliest", "--requirements", f"{d}/requirements/unif1to10_s1/requirements.csv",
           "--together-theta", "0.5", "--trace-prefix", str(pre), *extra]
    with open(f"{pre}.log", "w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    return json.load(open(f"{pre}_summary.json"))


def trace(name, i):
    with open(out / f"{i}_{name}_improvements.csv", newline="") as f:
        best = [(r["gen"], r["best"], r["island"]) for r in csv.DictReader(f)]
    return best, (out / f"{i}_{name}_routes.csv").read_text()


bad = 0
for i, gens in (("gr24", 1000), ("eil51", 300), ("eil101", 60)):
    done = [run(f"same_{v}", b, i, gens, 1200)["generations"] for v, b in (("old", a.old), ("new", a.new))]
    same = done == [gens, gens] and trace("same_old", i) == trace("same_new", i)
    bad += not same
    print(f"{i}: {gens} generations, same search: {'yes' if same else 'NO'}", flush=True)

rows = []
for i in SIZE:
    v = [run(name, b, i, 2000000000, a.seconds, x)["generations"] / a.seconds for name, b, x in
         (("old", a.old, ()), ("new", a.new, ()), ("noguard", a.new, ("--no-deadlock-guard",)))]
    rows.append([i, *(f"{x:.2f}" for x in v), f"{v[1] / v[0]:.1f}", f"{v[2] / v[1]:.1f}"])
    print(f"{i}: generations/s old guard {v[0]:.2f}, improved {v[1]:.2f}, no guard {v[2]:.2f}", flush=True)
with open(out / "speed.csv", "w", newline="") as f:
    csv.writer(f).writerows([["instance", "old_guard", "new_guard", "no_guard", "new_over_old", "noguard_over_new"], *rows])
print("PASS" if not bad else "FAIL")
sys.exit(bool(bad))
