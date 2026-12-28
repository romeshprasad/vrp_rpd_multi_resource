#!/usr/bin/env python3
"""
VRP-RPD with multi-resource customers (r_c in {1, 2}): operation-graph MILP.

Extension of the single-resource operation-graph model. Every resource unit gets its own
dropoff and pickup node, so a customer with r_c = 2 has four nodes
D_c^1, D_c^2, P_c^1, P_c^2. All load changes stay +-1, which is what lets the
single-resource capacity constraints carry over unchanged, and every split pattern
(two units on one visit, on two vehicles, or on two visits of one vehicle)
falls out of the routing variables.

Rules encoded:
  - processing at c starts at B_c, when the last required unit is on site;
  - it lasts p_c regardless of r_c;
  - every unit may be picked up (separately, by any vehicle) once B_c + p_c has passed;
  - each used vehicle leaves the depot with k units; at most m vehicles.

    x[o,o']  binary, some vehicle performs o' right after o
    x0[o]    route starts with o;   xe[o] route ends with o
    S[o]     time operation o is performed
    B[c]     processing start at c
    q[o]     load after o;  u[o] MTZ order;  T makespan

With every r_c = 1 the model is exactly the single-resource model (B_c = S_{D_c}).
"""
import csv
import random
from pathlib import Path

DATA_ROOT = Path(__file__).resolve().parents[1] / "data"


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_instance(name, variant="base", n_customers=None, root=DATA_ROOT):
    d = Path(root) / name
    with open(d / "distance_matrix" / f"{name}_matrix.csv", newline="") as f:
        D = [[float(v) for v in row if v.strip() != ""] for row in csv.reader(f) if row]
    proc = {}
    with open(d / "job_times" / variant / "job_times.csv", newline="") as f:
        for row in csv.reader(f):
            if row and row[0].strip().isdigit():
                proc[int(row[0])] = float(row[1])
    n = len(D) - 1 if n_customers is None else min(n_customers, len(D) - 1)
    return {"name": name, "D": D, "p": {c: proc[c] for c in range(1, n + 1)}}


def load_requirements(data, tag="rho50_random_s1", root=DATA_ROOT):
    """r_c from <root>/<inst>/requirements/<tag>/requirements.csv
    (written by data/generate_requirements.py), restricted to the loaded customers."""
    path = Path(root) / data["name"] / "requirements" / tag / "requirements.csv"
    with open(path, newline="") as f:
        r = {int(row["customer_id"]): int(row["resources"]) for row in csv.DictReader(f)}
    return {c: r[c] for c in data["p"]}


def assign_requirements(data, rho, placement="random", seed=0):
    """r_c = 2 for round(rho * n) customers chosen by `placement`:
       random  : uniform sample
       far     : the customers farthest from the depot (d_0c + d_c0); seed breaks ties
       cluster : a random customer and its nearest neighbours"""
    D, C = data["D"], sorted(data["p"])
    n2 = round(rho * len(C))
    rng = random.Random(seed)
    if placement == "random":
        two = set(rng.sample(C, n2))
    elif placement == "far":
        two = set(sorted(C, key=lambda c: (-(D[0][c] + D[c][0]), rng.random()))[:n2])
    elif placement == "cluster":
        centre = rng.choice(C)
        two = set(sorted(C, key=lambda c: (D[centre][c] + D[c][centre], c))[:n2])
    else:
        raise ValueError(placement)
    return {c: (2 if c in two else 1) for c in C}


def shortest_paths(D):
    N = len(D)
    Ds = [row[:] for row in D]
    for l in range(N):
        for i in range(N):
            for j in range(N):
                if Ds[i][l] + Ds[l][j] < Ds[i][j]:
                    Ds[i][j] = Ds[i][l] + Ds[l][j]
    return Ds


def makespan_cap(D, p):
    """Upper bound used for big-M: customers served one at a time, all required
    units travelling together (one vehicle if k >= 2, two in convoy if k = 1)."""
    return sum(D[0][c] + p[c] + D[c][0] for c in p)


# --------------------------------------------------------------------------- #
# MILP
# --------------------------------------------------------------------------- #
def build_model(D, p, r, m, k, *, sym=True, strengthen=True, fleet_cut=True,
                force_together=False, time_limit=600, threads=8, log=False, name="mr"):
    import gurobipy as gp
    from gurobipy import GRB

    C = sorted(p)
    R = sum(r[c] for c in C)
    ops = [("D", c, j) for c in C for j in range(1, r[c] + 1)] + \
          [("P", c, j) for c in C for j in range(1, r[c] + 1)]
    delta = {o: -1 if o[0] == "D" else +1 for o in ops}
    d = lambda a, b: D[a[1]][b[1]]
    Tmax = makespan_cap(D, p)
    Ds = shortest_paths(D)

    def allowed(a, b):
        if a == b:
            return False
        if a[1] == b[1] and a[0] == "P" and b[0] == "D":
            return False                  # pickup before a dropoff at the same customer: never usable (p_c > 0)
        if a[1] == b[1] and a[0] == b[0] and a[2] > b[2]:
            return False                  # unit 2 -> unit 1 of the same kind: symmetry, relabel
        return True
    arcs = [(a, b) for a in ops for b in ops if allowed(a, b)]

    mdl = gp.Model(name)
    mdl.Params.OutputFlag = 1 if log else 0
    mdl.Params.TimeLimit = time_limit
    mdl.Params.Threads = threads
    x = mdl.addVars(arcs, vtype=GRB.BINARY, name="x")
    x0 = mdl.addVars(ops, vtype=GRB.BINARY, name="x0")
    xe = mdl.addVars(ops, vtype=GRB.BINARY, name="xe")
    S = mdl.addVars(ops, lb=0.0, ub=Tmax, name="S")
    B = mdl.addVars(C, lb=0.0, ub=Tmax, name="B")
    q = mdl.addVars(ops, lb=0.0, ub=k, name="q")
    u = mdl.addVars(ops, lb=1, ub=2 * R, name="u")
    T = mdl.addVar(lb=0.0, ub=Tmax, name="T")
    mdl.setObjective(T, GRB.MINIMIZE)

    # route structure
    for o in ops:
        mdl.addConstr(x0[o] + gp.quicksum(x[a, o] for a in ops if (a, o) in x) == 1)
        mdl.addConstr(xe[o] + gp.quicksum(x[o, b] for b in ops if (o, b) in x) == 1)
    mdl.addConstr(x0.sum() == xe.sum())
    mdl.addConstr(x0.sum() <= m)
    # timing along routes
    for a, b in arcs:
        mdl.addConstr(S[b] >= S[a] + d(a, b) - (Tmax + d(a, b)) * (1 - x[a, b]))
    for o in ops:
        mdl.addConstr(S[o] >= D[0][o[1]] * x0[o])
    # synchronisation: start when every unit is on site; pickups after completion
    for o in ops:
        if o[0] == "D":
            mdl.addConstr(B[o[1]] >= S[o])
        else:
            mdl.addConstr(S[o] >= B[o[1]] + p[o[1]])
    # load: leave depot with k, -1 per dropoff, +1 per pickup, stay in [0, k]
    for o in ops:
        mdl.addConstr(q[o] >= k + delta[o] - (k + 1) * (1 - x0[o]))
        mdl.addConstr(q[o] <= k + delta[o] + (k + 1) * (1 - x0[o]))
    for a, b in arcs:
        mdl.addConstr(q[b] >= q[a] + delta[b] - (k + 1) * (1 - x[a, b]))
        mdl.addConstr(q[b] <= q[a] + delta[b] + (k + 1) * (1 - x[a, b]))
    # MTZ on operations
    for a, b in arcs:
        mdl.addConstr(u[a] - u[b] + 2 * R * x[a, b] <= 2 * R - 1)
    # makespan
    for o in ops:
        back = D[o[1]][0]
        mdl.addConstr(T >= S[o] + back - (Tmax + back) * (1 - xe[o]))

    if sym:
        for c in C:
            if r[c] == 2:
                mdl.addConstr(S[("D", c, 1)] <= S[("D", c, 2)])
                mdl.addConstr(S[("P", c, 1)] <= S[("P", c, 2)])
    if strengthen:
        for o in ops:
            c = o[1]
            mdl.addConstr(S[o] >= Ds[0][c] + (p[c] if o[0] == "P" else 0.0))
            mdl.addConstr(T >= S[o] + Ds[c][0])
        for c in C:
            mdl.addConstr(T >= B[c] + p[c] + Ds[c][0])
    if fleet_cut:
        mdl.addConstr(m * T >= gp.quicksum(d(a, b) * x[a, b] for a, b in arcs)
                      + gp.quicksum(D[0][o[1]] * x0[o] + D[o[1]][0] * xe[o] for o in ops))
    if force_together:            # pattern D1 only: both dropoff units on one visit
        for c in C:
            if r[c] == 2:
                mdl.addConstr(x[("D", c, 1), ("D", c, 2)] == 1)

    mdl.update()
    return mdl, dict(x=x, x0=x0, xe=xe, S=S, B=B, T=T, ops=ops)


def extract_routes(V):
    succ = {a: b for (a, b), var in V["x"].items() if var.X > 0.5}
    routes = []
    for s in (o for o in V["ops"] if V["x0"][o].X > 0.5):
        rt, o = [s], s
        while V["xe"][o].X < 0.5:
            o = succ[o]
            rt.append(o)
        routes.append(rt)
    return routes


def solve(D, p, r, m, k, **kw):
    """Returns dict(status, obj, bound, routes, runtime) ; obj None if no solution."""
    from gurobipy import GRB
    mip_gap = kw.pop("mip_gap", 0.0)
    start_routes = kw.pop("start_routes", None)
    log_file = kw.pop("log_file", None)
    mdl, V = build_model(D, p, r, m, k, **kw)
    mdl.Params.MIPGap = mip_gap
    if log_file:                       # Gurobi log to a file only (watch with tail -f)
        mdl.Params.OutputFlag = 1
        mdl.Params.LogToConsole = 0
        mdl.Params.LogFile = str(log_file)
    if start_routes:
        # MIP start from routes of unit-labelled ops (type, c, unit); unit 1 must be the
        # earlier of the two (symmetry breaking), so the caller labels by time.
        for var in list(V["x"].values()) + list(V["x0"].values()) + list(V["xe"].values()):
            var.Start = 0.0
        for rt in start_routes:
            V["x0"][rt[0]].Start = 1.0
            V["xe"][rt[-1]].Start = 1.0
            for a, b in zip(rt, rt[1:]):
                V["x"][a, b].Start = 1.0
    mdl.Params.DualReductions = 0      # report INFEASIBLE, not INF_OR_UNBD
    mdl.optimize()
    out = dict(status=mdl.Status, runtime=mdl.Runtime, obj=None, bound=None, routes=None,
               optimal=mdl.Status == GRB.OPTIMAL,
               infeasible=mdl.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD))
    if mdl.SolCount:
        out.update(obj=mdl.ObjVal, bound=mdl.ObjBound, routes=extract_routes(V))
    return out
