#!/usr/bin/env python3
"""
Collect a study written by scripts/unity/l40s_study.sbatch (one directory per array task).

  python3 scripts/collect_study.py results/l40s/main [--base guard]

Writes <study>/all.csv, reports missing runs, and prints per instance and requirement
range the mean makespan of every arm over the blocks (set, seed) in which all arms are
finished with a complete schedule, the number of deadlocked runs, and the change against
--base with the number of blocks won, lost and tied.
"""
import argparse, csv
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("study")
ap.add_argument("--base", default="guard")
a = ap.parse_args()
study = Path(a.study)
rows = []
for f in sorted(study.glob("*/results.csv")):
    rng = f.parent.name.split("_")[1]                    # <instance>_1to<N>_s<set>_seed<seed>
    with open(f, newline="") as h:
        rows += [{"range": rng, **r} for r in csv.DictReader(h)]
if not rows:
    raise SystemExit(f"no results in {study}")
with open(study / "all.csv", "w", newline="") as h:
    w = csv.DictWriter(h, rows[0].keys())
    w.writeheader()
    w.writerows(rows)

arms = list(dict.fromkeys(r["arm"] for r in rows))
runs = {(r["instance"], r["range"], r["set"], r["seed"], r["arm"]): r for r in rows}
blocks = {k[:4] for k in runs}
if (study / "jobs.txt").exists():
    blocks |= {(i, f"1to{q}", s, x) for i, q, s, x in (l.split() for l in open(study / "jobs.txt"))}
missing = [b + (m,) for b in sorted(blocks) for m in arms if b + (m,) not in runs]
print(f"{len(runs)} runs, {len(missing)} missing" + "".join("\n  missing " + " ".join(x) for x in missing[:10]))

groups = defaultdict(list)
for b in sorted(blocks):
    groups[b[1], b[0]].append(b)
for (rng, inst), bs in sorted(groups.items(), key=lambda g: (g[0][0], int(runs[next(k for k in runs if k[0] == g[0][1])]["n"]))):
    val = {(b, m): float(runs[b + (m,)]["makespan"]) for b in bs for m in arms
           if b + (m,) in runs and runs[b + (m,)]["makespan"]}
    full = [b for b in bs if all((b, m) in val for m in arms)]
    print(f"\n{inst} {rng}: {len(bs)} blocks, {len(full)} with a complete schedule from every arm")
    for m in arms:
        dead = sum(runs[b + (m,)]["best_deadlocked"] == "1" for b in bs if b + (m,) in runs)
        mean = f"{sum(val[b, m] for b in full) / len(full):9.1f}" if full else "        -"
        pair = [(val[b, m], val[b, a.base]) for b in bs if (b, m) in val and (b, a.base) in val]
        line = f"  {m:11s} mean {mean}  deadlocked {dead}/{sum(b + (m,) in runs for b in bs)}"
        if pair and m != a.base:
            change = sum(x / y - 1 for x, y in pair) / len(pair)
            line += (f"  vs {a.base} {100 * change:+6.1f}%  won {sum(x < y for x, y in pair)}"
                     f" lost {sum(x > y for x, y in pair)} tied {sum(x == y for x, y in pair)}")
        print(line)
