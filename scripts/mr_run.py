#!/usr/bin/env python3
"""
Solve multi-resource VRP-RPD instances from the requirements dataset and attach a
verification report to every result.

Per solve:
  replay       routes through the independent evaluator (mr_sim): feasibility + makespan
  table        per-customer schedule: who dropped/picked each unit and when, B_c, idle wait
  local        every single relocate / swap of an operation, scored by the evaluator;
               an improvement on a solution Gurobi calls optimal means something is wrong
  lb           closed-form bound max_c(d*_0c + p_c + d*_c0) <= Gurobi bound <= objective
Across solves of the same instance (valid with or without proven optimality):
  same problem (sym / nosym / nocuts):   bound_a <= obj_b for every pair; equal if both optimal
  restriction A of B (D1-forced of free; free(m,k) of m+1 or k+1):
                                          bound_B <= obj_A; and obj_B <= obj_A if both optimal

    GRB_LICENSE_FILE=~/gurobi.lic python3.10 mr_run.py --inst gr17 --time 300
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mr_milp
from mr_sim import Infeasible, patterns, simulate

TOL = 1e-6


# --------------------------------------------------------------------------- #
def customer_table(routes, det, p, r):
    t, B = det["t"], det["B"]
    rows = []
    for c in sorted(r):
        dr = [(i + 1, t[(i, j)]) for i, rt in enumerate(routes) for j, o in enumerate(rt) if o[:2] == ("D", c)]
        pk = [(i + 1, t[(i, j)]) for i, rt in enumerate(routes) for j, o in enumerate(rt) if o[:2] == ("P", c)]
        dr.sort(key=lambda v: v[1])
        pk.sort(key=lambda v: v[1])
        rows.append(dict(c=c, r=r[c], p=p[c], drops=dr, B=B[c], idle=B[c] - dr[0][1],
                         done=B[c] + p[c], picks=pk, pick_delay=pk[-1][1] - (B[c] + p[c])))
    return rows


def format_table(rows):
    out = [f"{'c':>3} {'r':>1} {'p':>5} | {'dropoffs (veh@t)':24s} {'B_c':>6} {'idle':>5} {'done':>6} | "
           f"{'pickups (veh@t)':24s} {'delay':>5}"]
    for w in rows:
        ds = " ".join(f"v{v}@{tt:g}" for v, tt in w["drops"])
        ps = " ".join(f"v{v}@{tt:g}" for v, tt in w["picks"])
        out.append(f"{w['c']:>3} {w['r']:>1} {w['p']:>5g} | {ds:24s} {w['B']:>6g} {w['idle']:>5g} "
                   f"{w['done']:>6g} | {ps:24s} {w['pick_delay']:>5g}")
    return "\n".join(out)


def local_search_check(routes, D, p, r, k, m, base):
    """Best makespan reachable by one relocate or one swap of an operation."""
    routes = [list(rt) for rt in routes]
    best, best_move, n_eval = base, None, 0

    def score(cand):
        nonlocal n_eval
        n_eval += 1
        try:
            return simulate([rt for rt in cand if rt], D, p, r, k)[0]
        except Infeasible:
            return None

    slots = routes + ([[]] if len(routes) < m else [])
    pos = [(i, j) for i, rt in enumerate(routes) for j in range(len(rt))]
    for i, j in pos:                                   # relocate
        for i2 in range(len(slots)):
            for j2 in range(len(slots[i2]) + 1):
                cand = [list(rt) for rt in slots]
                o = cand[i].pop(j)
                if i2 == i and j2 == j:
                    continue
                cand[i2].insert(j2 if not (i2 == i and j2 > j) else j2 - 1, o)
                v = score(cand)
                if v is not None and v < best - TOL:
                    best, best_move = v, f"relocate {o} from route {i + 1} to route {i2 + 1} pos {j2}"
    for a in range(len(pos)):                          # swap
        for b in range(a + 1, len(pos)):
            (i, j), (i2, j2) = pos[a], pos[b]
            cand = [list(rt) for rt in routes]
            if cand[i][j][:2] == cand[i2][j2][:2]:
                continue
            cand[i][j], cand[i2][j2] = cand[i2][j2], cand[i][j]
            v = score(cand)
            if v is not None and v < best - TOL:
                best, best_move = v, f"swap {routes[i][j]} <-> {routes[i2][j2]}"
    return dict(best=best, move=best_move, evaluated=n_eval)


def label_units(str_routes, D, p, r, k):
    """Routes saved as ["D2", "P14", ...] -> ops (type, c, unit) with unit 1 = the earlier
    of a customer's two dropoffs (pickups), ties broken by route order, as the MILP's
    symmetry breaking requires."""
    routes = [[(s[0], int(s[1:])) for s in rt] for rt in str_routes]
    _, det = simulate(routes, D, p, r, k)
    occ = {}
    for i, rt in enumerate(routes):
        for j, o in enumerate(rt):
            occ.setdefault(o, []).append((det["t"][(i, j)], i, j))
    lab = {}
    for o, lst in occ.items():
        for u, (_, i, j) in enumerate(sorted(lst), start=1):
            lab[(i, j)] = (o[0], o[1], u)
    return [[lab[(i, j)] for j in range(len(rt))] for i, rt in enumerate(routes)]


# --------------------------------------------------------------------------- #
def run_cell(cell):
    inst, n, tag, m, k, variant, tl, threads, start, log_file = cell
    data = mr_milp.load_instance(inst, n_customers=n)
    D, p = data["D"], data["p"]
    r = mr_milp.load_requirements(data, tag)
    kw = {"D1": dict(force_together=True), "nosym": dict(sym=False),
          "nocuts": dict(strengthen=False, fleet_cut=False)}.get(variant, {})
    if start:
        kw["start_routes"] = label_units(start, D, p, r, k)
    res = mr_milp.solve(D, p, r, m, k, time_limit=tl, threads=threads, mip_gap=1e-9,
                        log_file=log_file, **kw)
    Ds = mr_milp.shortest_paths(D)
    row = dict(inst=inst, n=n, tag=tag, m=m, k=k, variant=variant, R=sum(r.values()),
               r2=[c for c in sorted(r) if r[c] == 2], status=res["status"], optimal=res["optimal"],
               obj=res["obj"], bound=res["bound"], runtime=round(res["runtime"], 1),
               lb_closed=max(Ds[0][c] + p[c] + Ds[c][0] for c in p))
    if res["routes"] is None:
        return row
    try:
        mk, det = simulate(res["routes"], D, p, r, k)
    except Infeasible as e:
        row.update(replay_ok=False, replay_err=str(e))
        return row
    row["replay_ok"] = abs(mk - res["obj"]) <= TOL * max(1, mk)
    # hard: both bounds below the objective. info only: the no-cuts model's bound may be below lb_closed
    row["lb_ok"] = row["lb_closed"] <= mk + TOL * mk and res["bound"] <= res["obj"] + TOL * mk
    row["bound_ge_closed"] = res["bound"] >= row["lb_closed"] - TOL * mk
    row["patterns"] = dict(patterns(res["routes"], r))
    row["routes"] = [[f"{o[0]}{o[1]}" for o in rt] for rt in res["routes"]]
    tab = customer_table(res["routes"], det, p, r)
    row["table"] = tab
    row["idle_total"] = sum(w["idle"] for w in tab)
    t0 = time.time()
    ls = local_search_check(res["routes"], D, p, r, k, m, mk)
    row["local"] = dict(ls, seconds=round(time.time() - t0, 1),
                        improved=ls["best"] < mk - TOL)
    return row


def cross_checks(rows):
    """Consistency between solves that must agree (or be ordered) whatever the gap."""
    out = []
    by = {(w["n"], w["variant"]): w for w in rows if w["obj"] is not None}

    def ok(cond, msg):
        out.append(("ok  " if cond else "FAIL") + "  " + msg)

    for n in sorted({w["n"] for w in rows}):
        same = [by[(n, v)] for v in ("free", "nosym", "nocuts") if (n, v) in by]
        for a in same:
            for b in same:
                if a is not b:
                    ok(a["bound"] <= b["obj"] + TOL * b["obj"],
                       f"n={n} same problem: bound[{a['variant']}] {a['bound']:.1f} <= obj[{b['variant']}] {b['obj']:g}")
        opt = [w for w in same if w["optimal"]]
        if len(opt) > 1:
            ok(max(w["obj"] for w in opt) - min(w["obj"] for w in opt) <= TOL * opt[0]["obj"],
               f"n={n} same problem, all optimal: {[(w['variant'], w['obj']) for w in opt]}")
        # (restricted, relaxed): opt(relaxed) <= opt(restricted)
        for small, big in (("D1", "free"), ("free", "m+1"), ("free", "k+1")):
            if (n, small) in by and (n, big) in by:
                A, Bw = by[(n, small)], by[(n, big)]
                ok(Bw["bound"] <= A["obj"] + TOL * A["obj"],
                   f"n={n} {big} relaxes {small}: bound[{big}] {Bw['bound']:.1f} <= obj[{small}] {A['obj']:g}")
                if A["optimal"] and Bw["optimal"]:
                    ok(Bw["obj"] <= A["obj"] + TOL * A["obj"],
                       f"n={n} both optimal: opt[{big}] {Bw['obj']:g} <= opt[{small}] {A['obj']:g}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", default="gr17")
    ap.add_argument("--tag", default="rho50_random_s1")
    ap.add_argument("--sizes", default="10,16")
    ap.add_argument("--fleet", default="3x5")
    ap.add_argument("--time", type=float, default=300)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--variants", help="comma list from free,D1,m+1,k+1,nosym,nocuts (default: all)")
    ap.add_argument("--start", help="results.json of an earlier run: the best feasible routes of the "
                                    "same n with the same (m, k) are given to every free-model "
                                    "variant as a MIP start (D1-forced routes are feasible for free)")
    a = ap.parse_args()
    m, k = (int(v) for v in a.fleet.split("x"))
    prev = json.loads(Path(a.start).read_text()) if a.start else []
    outdir = Path(a.out) / f"{a.inst}_{a.tag}_{m}x{k}_t{int(a.time)}"
    outdir.mkdir(parents=True, exist_ok=True)
    cells = []
    for n in (int(s) for s in a.sizes.split(",")):
        variants = ["free", "D1", "m+1", "k+1"] + (["nosym", "nocuts"] if n <= 10 else [])
        if a.variants:
            variants = [v for v in a.variants.split(",")]
        for v in variants:
            mm, kk = (m + 1, k) if v == "m+1" else (m, k + 1) if v == "k+1" else (m, k)
            start = None
            if v in ("free", "nosym", "nocuts"):
                cands = [w for w in prev if w["n"] == n and w["m"] == mm and w["k"] == kk
                         and w.get("replay_ok") and w.get("routes")]
                if cands:
                    best = min(cands, key=lambda w: w["obj"])
                    start = best["routes"]
                    print(f"n={n} {v}: MIP start from earlier [{best['variant']}] obj {best['obj']:g}")
            cells.append((a.inst, n, a.tag, mm, kk, v, a.time, a.threads, start,
                          outdir / f"gurobi_n{n}_{v}.log"))
    with ProcessPoolExecutor(min(a.workers, len(cells))) as ex:
        rows = list(ex.map(run_cell, cells))

    (outdir / "results.json").write_text(json.dumps(rows, indent=1))
    lines = []
    for w in rows:
        gap = (100 * (w["obj"] - w["bound"]) / w["obj"]) if w["obj"] else float("nan")
        lines.append(f"\n=== {w['inst']} n={w['n']} m={w['m']} k={w['k']} [{w['variant']}]  R={w['R']}  "
                     f"r=2 customers {w['r2']}")
        lines.append(f"status={w['status']} optimal={w['optimal']} obj={w['obj']} bound={w['bound'] and round(w['bound'], 1)} "
                     f"gap={gap:.2f}% time={w['runtime']}s   closed-form LB={w['lb_closed']:g}")
        if w["obj"] is None:
            continue
        loc = w.get("local", {})
        lines.append(f"replay_ok={w.get('replay_ok')} lb_ok={w.get('lb_ok')} "
                     f"local: {loc.get('evaluated')} neighbours, improved={loc.get('improved')} "
                     f"{'-> ' + str(loc.get('best')) + ' by ' + str(loc.get('move')) if loc.get('improved') else ''}")
        lines.append(f"patterns {w.get('patterns')}   total first-unit idle {w.get('idle_total'):g}")
        for i, rt in enumerate(w.get("routes", [])):
            lines.append(f"  v{i + 1}: 0 -> {' -> '.join(rt)} -> 0")
        lines.append(format_table(w["table"]))
    lines.append("\n=== cross checks ===")
    lines += cross_checks(rows)
    report = "\n".join(lines)
    (outdir / "report.txt").write_text(report)
    print(report)
    print(f"\nwritten to {outdir}/")


if __name__ == "__main__":
    main()
