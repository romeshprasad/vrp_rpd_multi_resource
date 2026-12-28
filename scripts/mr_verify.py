#!/usr/bin/env python3
"""
Verification of the multi-resource MILP (mr_milp.py) against the independent
evaluator / brute force (mr_sim.py).

  hand    hand-built scenarios with answers computed on paper
  random  random tiny instances: MILP (sym on / off / D1 forced) vs brute force
Every MILP solution is replayed through mr_sim.simulate; its makespan must equal
the MILP objective.

    GRB_LICENSE_FILE=~/gurobi.lic python3.10 mr_verify.py hand random
"""
import math
import random
import sys
import time

import mr_milp
from mr_sim import Infeasible, brute_force, patterns, simulate

TOL = 1e-6
FAILS = []


def check(cond, msg):
    print(("  ok    " if cond else "  FAIL  ") + msg)
    if not cond:
        FAILS.append(msg)


def replay(res, D, p, r, k, label):
    """MILP routes through the independent evaluator; makespans must match."""
    if res["routes"] is None:
        return None
    try:
        mk, _ = simulate(res["routes"], D, p, r, k)
    except Infeasible as e:
        check(False, f"{label}: MILP solution infeasible under the rules ({e})")
        return None
    check(abs(mk - res["obj"]) <= TOL * max(1, mk),
          f"{label}: replayed makespan {mk:g} == MILP objective {res['obj']:g}")
    return mk


def line(points):
    """Depot at 0; customer i at points[i-1] on a line; d = |a - b|."""
    xs = [0] + list(points)
    return [[abs(a - b) for b in xs] for a in xs]


# --------------------------------------------------------------------------- #
def part_hand():
    print("\n== hand scenarios (line metric, depot at 0) ==")
    cases = [
        # name, points, p, r, m, k, expected makespan (None = infeasible), expected patterns
        ("H1 one vehicle carries both units (D1/P1)",
         [10], {1: 5}, {1: 2}, 1, 2, 25, {"r2:D1": 1, "r2:P1": 1}),
        ("H2 k=1: two vehicles must each bring one unit (D2/P2)",
         [10], {1: 5}, {1: 2}, 2, 1, 25, {"r2:D2": 1, "r2:P2": 1}),
        ("H3 one vehicle with one unit can never serve r=2",
         [10], {1: 5}, {1: 2}, 1, 1, None, None),
        ("H4 two r=2 sites, two 1-unit vehicles: must convoy (splitting deadlocks)",
         [10, -10], {1: 5, 2: 5}, {1: 2, 2: 2}, 2, 1, 50, {"r2:D2": 2, "r2:P2": 2}),
        ("H5 r=1 only reduces to the base problem: wait on site",
         [10], {1: 5}, {1: 1}, 1, 1, 25, {"r1:wait": 1}),
    ]
    for name, pts, p, r, m, k, exp, exp_pat in cases:
        print(name)
        D = line(pts)
        res = mr_milp.solve(D, p, r, m, k)
        bf, bf_routes = brute_force(D, p, r, m, k)
        if exp is None:
            check(res["infeasible"], f"MILP infeasible (status {res['status']})")
            check(math.isinf(bf), "brute force infeasible")
            continue
        check(res["optimal"] and abs(res["obj"] - exp) < TOL, f"MILP optimum {res['obj']} == {exp}")
        check(abs(bf - exp) < TOL, f"brute force optimum {bf} == {exp}")
        replay(res, D, p, r, k, "replay")
        pat = dict(patterns(res["routes"], r))
        check(pat == exp_pat, f"patterns {pat} == {exp_pat}  routes {res['routes']}")


# --------------------------------------------------------------------------- #
def rand_instance(n, seed):
    rng = random.Random(seed)
    pts = [(0, 0)] + [(rng.randint(0, 40), rng.randint(0, 40)) for _ in range(n)]
    D = [[round(math.dist(a, b)) for b in pts] for a in pts]
    p = {c: rng.randint(3, 40) for c in range(1, n + 1)}
    return D, p


def _rest_ok(routes, r):
    """Every r=2 customer's two dropoffs are adjacent on one route."""
    for c, rc in r.items():
        if rc != 2:
            continue
        locs = [(i, j) for i, rt in enumerate(routes) for j, o in enumerate(rt) if o == ("D", c)]
        (a, b), (e, f) = sorted(locs)
        if a != e or f != b + 1:
            return False
    return True


def part_random(n_seeds=4):
    print("\n== random tiny instances: brute force vs MILP ==")
    configs = [  # (r vector, m, k)
        ((2,), 1, 1), ((2,), 1, 2), ((2,), 2, 1),
        ((2, 1), 1, 2), ((2, 1), 2, 1), ((2, 1), 2, 2), ((2, 1), 1, 3),
        ((2, 2), 1, 2), ((2, 2), 2, 1), ((2, 2), 2, 2), ((2, 2), 3, 1),
        ((2, 1, 1), 2, 1), ((2, 1, 1), 2, 2), ((2, 1, 1), 3, 1),
        ((1, 1, 1), 2, 1), ((1, 1, 1, 1), 2, 2),
    ]
    rows = []
    for rv, m, k in configs:
        for s in range(n_seeds):
            D, p = rand_instance(len(rv), seed=1000 * len(rv) + 37 * s + 7 * m + k)
            r = {c: rv[c - 1] for c in p}
            label = f"r={rv} m={m} k={k} seed={s}"
            t0 = time.time()
            bf, bf_routes = brute_force(D, p, r, m, k)
            tb = time.time() - t0
            for variant, kw in (("sym", {}), ("nosym", {"sym": False}),
                                ("nocuts", {"strengthen": False, "fleet_cut": False})):
                res = mr_milp.solve(D, p, r, m, k, **kw)
                if math.isinf(bf):
                    check(res["infeasible"], f"{label} [{variant}] both infeasible")
                else:
                    check(res["optimal"] and abs(res["obj"] - bf) <= TOL * bf,
                          f"{label} [{variant}] MILP {res['obj']} == brute {bf:g}")
                    replay(res, D, p, r, k, f"{label} [{variant}]")
            if 2 in rv:   # D1 forced: both dropoff units on one visit
                bf1, _ = brute_force(D, p, r, m, k, accept=lambda rt, r=r: _rest_ok(rt, r))
                res1 = mr_milp.solve(D, p, r, m, k, force_together=True)
                if math.isinf(bf1):
                    check(res1["infeasible"], f"{label} [D1 forced] both infeasible")
                else:
                    check(res1["optimal"] and abs(res1["obj"] - bf1) <= TOL * bf1,
                          f"{label} [D1 forced] MILP {res1['obj']} == brute {bf1:g}")
                    replay(res1, D, p, r, k, f"{label} [D1 forced]")
                rows.append((label, bf, bf1, dict(patterns(bf_routes, r)) if bf_routes else None, tb))
    print("\nvalue of free coordination (free optimum vs D1-forced optimum):")
    for label, bf, bf1, pat, tb in rows:
        gain = "" if math.isinf(bf) or math.isinf(bf1) else f"{100 * (bf1 - bf) / bf1:5.1f}%"
        print(f"  {label:32s} free {bf:7g}  D1-forced {bf1:7g}  {gain:>7s}  {pat}  [bf {tb:.1f}s]")


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    parts = sys.argv[1:] or ["hand", "random"]
    for part in parts:
        {"hand": part_hand, "random": part_random}[part]()
    print(f"\n{len(FAILS)} failure(s)")
    for f in FAILS:
        print("  -", f)
    sys.exit(1 if FAILS else 0)
