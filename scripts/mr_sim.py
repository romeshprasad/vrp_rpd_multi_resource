#!/usr/bin/env python3
"""
Independent evaluator and brute-force solver for multi-resource VRP-RPD.
Written from the problem rules only; it does NOT import the MILP.

Rules:
  - each route starts at the depot at t = 0 with k units on board;
  - a dropoff happens on arrival and needs >= 1 unit on board;
  - processing at c starts when all r_c units are on site (B_c = last dropoff time),
    and lasts p_c;
  - a pickup happens at max(arrival, B_c + p_c) and needs a free slot;
  - each customer gets exactly r_c dropoffs and r_c pickups (units are identical,
    so only operation types matter, not unit labels);
  - makespan = latest return to the depot.
Times are earliest-possible (waiting before a dropoff never helps: the objective is
regular). Cross-route waits are resolved in topological order; a cycle means the
routes wait on each other forever (deadlock) and the plan is infeasible.
"""
import itertools
from collections import Counter, deque


class Infeasible(Exception):
    pass


def simulate(routes, D, p, r, k):
    """routes: list of lists of ops (type, c[, unit]). Returns (makespan, detail)."""
    need = Counter()
    for c, rc in r.items():
        need[("D", c)] += rc
        need[("P", c)] += rc
    got = Counter((o[0], o[1]) for rt in routes for o in rt)
    if got != need:
        raise Infeasible(f"operation counts {dict(got - need)} extra / {dict(need - got)} missing")
    for i, rt in enumerate(routes):
        load = k
        for o in rt:
            load += -1 if o[0] == "D" else +1
            if not 0 <= load <= k:
                raise Infeasible(f"route {i} load {load} after {o}")

    nodes = [(i, j) for i, rt in enumerate(routes) for j in range(len(rt))]
    drops_of = {}
    for i, j in nodes:
        o = routes[i][j]
        if o[0] == "D":
            drops_of.setdefault(o[1], []).append((i, j))
    deps = {v: [] for v in nodes}
    for i, j in nodes:
        if j > 0:
            deps[(i, j)].append((i, j - 1))
        o = routes[i][j]
        if o[0] == "P":
            deps[(i, j)].extend(drops_of[o[1]])
    succ = {v: [] for v in nodes}
    indeg = {v: len(deps[v]) for v in nodes}
    for v in nodes:
        for w in deps[v]:
            succ[w].append(v)
    t = {}
    Q = deque(v for v in nodes if indeg[v] == 0)
    while Q:
        i, j = v = Q.popleft()
        o = routes[i][j]
        arrive = D[0][o[1]] if j == 0 else t[(i, j - 1)] + D[routes[i][j - 1][1]][o[1]]
        if o[0] == "D":
            t[v] = arrive
        else:
            start = max(t[w] for w in drops_of[o[1]])
            t[v] = max(arrive, start + p[o[1]])
        for w in succ[v]:
            indeg[w] -= 1
            if indeg[w] == 0:
                Q.append(w)
    if len(t) < len(nodes):
        raise Infeasible("deadlock: routes wait on each other")
    ret = [t[(i, len(rt) - 1)] + D[rt[-1][1]][0] for i, rt in enumerate(routes) if rt]
    B = {c: max(t[w] for w in ws) for c, ws in drops_of.items()}
    return max(ret, default=0.0), {"t": t, "B": B, "returns": ret}


def unique_perms(items):
    cnt = Counter(items)
    keys = sorted(cnt)
    n = len(items)
    seq = []

    def rec():
        if len(seq) == n:
            yield tuple(seq)
            return
        for key in keys:
            if cnt[key]:
                cnt[key] -= 1
                seq.append(key)
                yield from rec()
                seq.pop()
                cnt[key] += 1
    yield from rec()


def brute_force(D, p, r, m, k, accept=None):
    """Exhaustive optimum over every sequence of operations and every split into
    <= m routes. Returns (makespan, routes) or (inf, None) if infeasible.
    accept(routes) -> bool optionally restricts the plans considered."""
    ops = [(t, c) for c in sorted(r) for t in ("D", "P") for _ in range(r[c])]
    n = len(ops)
    best = (float("inf"), None)
    for perm in unique_perms(ops):
        for nc in range(0, min(m, n)):
            for cuts in itertools.combinations(range(1, n), nc):
                bounds = (0,) + cuts + (n,)
                routes = [list(perm[a:b]) for a, b in zip(bounds, bounds[1:])]
                if accept is not None and not accept(routes):
                    continue
                try:
                    mk, _ = simulate(routes, D, p, r, k)
                except Infeasible:
                    continue
                if mk < best[0] - 1e-9:
                    best = (mk, routes)
    return best


def patterns(routes, r):
    """Classify how each customer's dropoffs and pickups are served.
       r=2 dropoffs: D1 same visit, D2 two vehicles, D3 one vehicle two visits (same for P).
       r=1: wait (D then P back-to-back on one route), return (same route, other ops between),
            cross (different routes)."""
    pos = {}
    for i, rt in enumerate(routes):
        for j, o in enumerate(rt):
            pos.setdefault((o[0], o[1]), []).append((i, j))
    out = Counter()
    for c, rc in r.items():
        if rc == 1:
            (di, dj), (pi, pj) = pos[("D", c)][0], pos[("P", c)][0]
            out["r1:" + ("cross" if di != pi else "wait" if pj == dj + 1 else "return")] += 1
        else:
            for typ in ("D", "P"):
                (a, b), (e, f) = sorted(pos[(typ, c)])
                out[f"r2:{typ}" + ("2" if a != e else "1" if f == b + 1 else "3")] += 1
    return out
