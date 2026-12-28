#!/usr/bin/env python3
"""
Check BRKGA multi-resource results with the independent evaluator (mr_sim.py).

  replay PREFIX...   replay <PREFIX>_routes.csv under the rules and compare with
                     the best makespan in <PREFIX>_summary.json. The instance is
                     found from the summary's "requirements" path (base job times).
  tiny               solve random tiny instances (and the forced-deadlock case)
                     with the solver and compare with brute force.
"""
import argparse, csv, json, math, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
from mr_sim import simulate, brute_force, patterns, Infeasible  # noqa: E402


def read_routes(path):
    routes = {}
    ret = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            a = int(row["agent"])
            if row["op_type"] == "return_to_depot":
                ret[a] = float(row["arrival_time"])
            else:
                routes.setdefault(a, []).append(({"dropoff": "D", "pickup": "P"}[row["op_type"]], int(row["customer"])))
    return [routes[a] for a in sorted(routes)], max(ret.values())


def read_matrix(path):
    with open(path, newline="") as f:
        return [[float(v) for v in row if v.strip()] for row in csv.reader(f) if row]


def read_pairs(path, typ):
    with open(path, newline="") as f:
        return {int(row[0]): typ(row[1]) for row in list(csv.reader(f))[1:] if row}


def replay_prefix(prefix, D, p, r, k, m):
    """Returns (ok, message)."""
    s = json.load(open(prefix + "_summary.json"))
    best = s["reported_best"]
    if s.get("best_undone_ops"):      # only possible without the deadlock guard
        ok = s["deadlock_guard"] is False and s["verified_matches_reported"]
        return ok, f"best schedule DEADLOCKED, {s['best_undone_ops']} operations undone"
    routes, ret = read_routes(prefix + "_routes.csv")
    if len(routes) > m:
        return False, f"{len(routes)} routes for {m} vehicles"
    try:
        mk, _ = simulate(routes, D, p, r, k)
    except Infeasible as e:
        return False, f"infeasible: {e}"
    ok = abs(mk - best) < 0.01 and abs(ret - best) < 0.01 and s["verified_matches_reported"]
    return ok, f"replay {mk:g}  reported {best:g}  gens {s.get('generations')}  {dict(patterns(routes, r)) if max(r.values()) <= 2 else ''}"


def cmd_replay(a):
    bad = 0
    for prefix in a.prefix:
        s = json.load(open(prefix + "_summary.json"))
        req = Path(s["requirements"])
        inst = req.parents[2]
        ok, msg = replay_prefix(prefix, read_matrix(inst / "distance_matrix" / f"{inst.name}_matrix.csv"),
                                read_pairs(inst / "job_times" / "base" / "job_times.csv", float),
                                read_pairs(req, int), a.k, a.m)
        print("ok  " if ok else "FAIL", os.path.basename(prefix), msg)
        bad += not ok
    return bad


def cmd_tiny(a):
    from mr_verify import rand_instance, line
    cases = [("deadlock", line([10, -10]), {1: 5.0, 2: 5.0}, (2, 2), 2, 1)]
    for rv, m, k in [((2,), 1, 2), ((2,), 2, 1), ((2, 1), 2, 1), ((2, 1), 2, 2), ((2, 2), 1, 2), ((2, 2), 2, 1),
                     ((2, 2), 2, 2), ((2, 2), 3, 1), ((2, 1, 1), 2, 1), ((2, 1, 1), 2, 2), ((2, 1, 1), 3, 1), ((3, 1), 2, 2), ((4,), 1, 4), ((4,), 2, 2), ((3, 2), 1, 3),
                     ((5,), 2, 3), ((5,), 3, 2), ((6,), 2, 3), ((5, 1), 2, 3)]:
        for seed in range(2):
            D, p = rand_instance(len(rv), seed=1000 * len(rv) + 37 * seed + 7 * m + k)
            cases.append((f"r{''.join(map(str, rv))}_m{m}_k{k}_s{seed}", D, p, rv, m, k))
    tmp = tempfile.mkdtemp(prefix="mr_tiny_", dir=a.workdir)

    def one(job):
        i, (name, D, p, rv, m, k), rule = job
        pre = f"{tmp}/{name}_{rule}"
        with open(pre + "_matrix.csv", "w") as f:
            f.writelines(",".join(map(str, row)) + "\n" for row in D)
        with open(pre + "_proc.csv", "w") as f:
            f.write("customer_id,processing_time\n" + "".join(f"{c},{v}\n" for c, v in p.items()))
        with open(pre + "_req.csv", "w") as f:
            f.write("customer_id,resources\n" + "".join(f"{c + 1},{v}\n" for c, v in enumerate(rv)))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpus.split(",")[i % len(a.gpus.split(","))])
        run = subprocess.run([a.binary, pre + "_matrix.csv", pre + "_proc.csv", str(m), str(k), "1", "1", "2048",
                              "300", "1", "--decoder-rule", rule,
                              "--requirements", pre + "_req.csv", "--trace-prefix", pre],
                             env=env, capture_output=True, text=True)
        if run.returncode:
            return name, rule, None, run.stderr[-300:]
        ok, msg = replay_prefix(pre, D, p, dict(enumerate(rv, 1)), k, m)
        return name, rule, json.load(open(pre + "_summary.json"))["reported_best"] if ok else None, msg

    jobs = [(i, c, rule) for i, (c, rule) in enumerate((c, rule) for c in cases for rule in ("hint", "earliest"))]
    with ThreadPoolExecutor(len(a.gpus.split(","))) as ex:
        results = {(n, rule): (v, msg) for n, rule, v, msg in ex.map(one, jobs)}
    bad = 0
    for name, D, p, rv, m, k in cases:
        opt = brute_force(D, p, dict(enumerate(rv, 1)), m, k)[0]
        out = []
        for rule in ("hint", "earliest"):
            v, msg = results[name, rule]
            if v is None or v < opt - 0.01 or (rule == "hint" and v > opt + 0.01):
                bad += 1                      # hint-first can reach every schedule; earliest may not
                out.append(f"{rule} FAIL ({msg})")
            else:
                out.append(f"{rule} {v:g}" + ("" if v <= opt + 0.01 else " (above optimum)"))
        print(f"{name:18s} optimum {opt:g}  " + "  ".join(out))
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("replay"); q.add_argument("prefix", nargs="+")
    q.add_argument("-m", type=int, required=True); q.add_argument("-k", type=int, required=True)
    q = sub.add_parser("tiny"); q.add_argument("--gpus", default="0"); q.add_argument("--workdir")
    q.add_argument("--binary", default=str(HERE.parent / "build" / "mr_solver"))
    a = ap.parse_args()
    bad = cmd_replay(a) if a.cmd == "replay" else cmd_tiny(a)
    print("PASS" if not bad else f"FAIL ({bad})")
    sys.exit(bool(bad))
