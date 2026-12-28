#!/usr/bin/env python3
"""How the fleet uses its units and vehicles in a saved schedule.

Unit time   (all m*k units x makespan, sums to 100 %):
  vehicle   on a vehicle (or back at the depot)
  gather    at a customer, waiting for its remaining units
  process   being processed
  collect   finished, waiting to be picked up
Vehicle time (m x makespan, sums to 100 %): travel, wait (for a pickup), home (after the last return)
turns = units delivered / (m*k);  gap = mean time between first and last dropoff, customers with > 1 unit

  resource_metrics.py STUDY_DIR ARM SETS [--vehicles INSTANCE SET]
  e.g. resource_metrics.py results/deadlock/guard_study noguard 1,2,3
"""
import csv, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
INST = ["gr24", "bays29", "gr48", "eil51", "berlin52", "kroA100", "eil101"]
M, K = 6, 4


def raw(p):
    with open(p, newline="") as f:
        return [r for r in csv.reader(f) if r]


def metrics(routes, inst):
    D = [[float(x) for x in r if x.strip()] for r in raw(DATA / inst / f"distance_matrix/{inst}_matrix.csv")]
    P = {int(r[0]): float(r[1]) for r in raw(DATA / inst / "job_times/base/job_times.csv")[1:]}
    ops, home = defaultdict(list), {}
    for a, seq, op, c, t in raw(routes)[1:]:
        if op == "return_to_depot":
            home[int(a)] = float(t)
        else:
            ops[int(a)].append((int(seq), op, int(c), float(t)))
    drops, picks = defaultdict(list), defaultdict(list)
    mk, veh = max(home.values()), {}
    for a, q in ops.items():
        loc = now = travel = wait = nd = 0
        for _, op, c, t in sorted(q):
            travel += D[loc][c]
            wait += t - now - D[loc][c]
            (drops if op == "dropoff" else picks)[c].append(t)
            nd += op == "dropoff"
            loc, now = c, t
        travel += D[loc][0]
        assert abs(travel + wait - home[a]) < 0.01
        veh[a] = dict(units=nd, travel=travel / mk, wait=wait / mk, home=1 - home[a] / mk)
    gather = process = collect = 0.0
    gaps = []
    for c, d in drops.items():
        full, ready = max(d), max(d) + P[c]
        gather += sum(full - t for t in d)
        process += P[c] * len(d)
        collect += sum(t - ready for t in picks[c])
        assert len(d) == len(picks[c]) and min(picks[c]) >= ready - 0.01
        if len(d) > 1:
            gaps.append((full - min(d)) / mk)
    tot, n = M * K * mk, sum(map(len, drops.values()))
    r = dict(gather=gather / tot, process=process / tot, collect=collect / tot, turns=n / (M * K), gap=sum(gaps) / len(gaps))
    r["vehicle"] = 1 - r["gather"] - r["process"] - r["collect"]
    for k in ("travel", "wait", "home"):
        r["v_" + k] = sum(veh.get(a, dict(travel=0, wait=0, home=1))[k] for a in range(M)) / M
    return r, veh, mk


if __name__ == "__main__":
    study, arm, sets = Path(sys.argv[1]), sys.argv[2], sys.argv[3].split(",")
    cols = ["vehicle", "gather", "process", "collect", "v_travel", "v_wait", "v_home", "gap"]
    print(f"{'':9s}" + "".join(f"{c:>10s}" for c in cols + ["turns"]))
    allr = []
    for i in INST:
        rs = [metrics(study / i / f"r{s}_{arm}_routes.csv", i)[0] for s in sets]
        allr += rs
        print(f"{i:9s}" + "".join(f"{100 * sum(r[c] for r in rs) / len(rs):9.1f}%" for c in cols)
              + f"{sum(r['turns'] for r in rs) / len(rs):10.1f}")
    print(f"{'all':9s}" + "".join(f"{100 * sum(r[c] for r in allr) / len(allr):9.1f}%" for c in cols)
          + f"{sum(r['turns'] for r in allr) / len(allr):10.1f}")
    if "--vehicles" in sys.argv:
        j = sys.argv.index("--vehicles")
        _, veh, mk = metrics(study / sys.argv[j + 1] / f"r{sys.argv[j + 2]}_{arm}_routes.csv", sys.argv[j + 1])
        print(sys.argv[j + 1], "set", sys.argv[j + 2], "makespan", mk)
        for a in sorted(veh):
            v = veh[a]
            print(f"  V{a + 1} units {v['units']:3d}  travel {100 * v['travel']:.1f}%  wait {100 * v['wait']:.1f}%  home {100 * v['home']:.1f}%")
