#!/usr/bin/env python3
"""
Generate resource-requirement files for the multi-resource VRP-RPD variant,
in which a customer needs r_c in {1, 2} identical resources. Processing times
are unchanged (job_times/base/ is reused as is); only the requirement differs.

A fraction rho of the customers gets r_c = 2, the rest r_c = 1. The number of
r = 2 customers is floor(rho * n + 0.5) (round half up, so odd n are handled the
same way for every instance). Which customers are chosen depends on --placement:

  random   uniform sample without replacement (Python random.Random(seed))
  far      the customers with the largest round trip d_0c + d_c0
           (ties broken by the seeded RNG)
  cluster  a seeded random customer and its nearest neighbours by d_xc + d_cx

With --uniform-max K every customer instead gets r_c uniform on {1..K}. The RNG is
seeded with "<dataset>:<seed>", so instances do not share a requirement sequence.
Tag: unif1to<K>_s<seed>.

  input:  <dataset>/job_times/base/job_times.csv          (customer ids)
          <dataset>/distance_matrix/<dataset>_matrix.csv  (far / cluster only)
  output: <dataset>/requirements/rho<NN>_<placement>_s<seed>/requirements.csv
          columns customer_id,resources

Usage
  python generate_requirements.py                               # rho 0.5, random, seed 1, all datasets
  python generate_requirements.py --rho 0.25 --placement far
  python generate_requirements.py --uniform-max 4 --seed 3 --datasets gr24,bays29
  python generate_requirements.py --datasets gr17,gr21 --force  # overwrite existing files
"""
import argparse
import csv
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent


def customers_of(ds):
    with open(ds / "job_times" / "base" / "job_times.csv", newline="") as f:
        return [int(row["customer_id"]) for row in csv.DictReader(f)]


def load_matrix(ds):
    with open(ds / "distance_matrix" / f"{ds.name}_matrix.csv", newline="") as f:
        return [[float(v) for v in row if v.strip() != ""] for row in csv.reader(f) if row]


def choose(ds, C, n2, placement, seed):
    rng = random.Random(seed)
    if placement == "random":
        return set(rng.sample(C, n2))
    D = load_matrix(ds)
    if placement == "far":
        keys = {c: rng.random() for c in C}
        return set(sorted(C, key=lambda c: (-(D[0][c] + D[c][0]), keys[c]))[:n2])
    if placement == "cluster":
        centre = rng.choice(C)
        return set(sorted(C, key=lambda c: (D[centre][c] + D[c][centre], c))[:n2])
    raise ValueError(placement)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rho", type=float, default=0.5, help="fraction of customers needing 2 resources")
    ap.add_argument("--placement", default="random", choices=["random", "far", "cluster"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--uniform-max", type=int, help="draw r_c uniformly from 1..K (ignores --rho, --placement)")
    ap.add_argument("--datasets", help="comma list (default: every folder with job_times/base)")
    ap.add_argument("--force", action="store_true", help="overwrite existing requirement files")
    a = ap.parse_args()

    if a.datasets:
        dsets = [HERE / d for d in a.datasets.split(",")]
    else:
        dsets = sorted(p.parent.parent.parent for p in HERE.glob("*/job_times/base/job_times.csv"))
    tag = f"unif1to{a.uniform_max}_s{a.seed}" if a.uniform_max else \
        f"rho{round(a.rho * 100):02d}_{a.placement}_s{a.seed}"
    for ds in dsets:
        C = customers_of(ds)
        n2 = int(a.rho * len(C) + 0.5)
        out = ds / "requirements" / tag / "requirements.csv"
        if out.exists() and not a.force:
            print(f"{ds.name:12s} exists, skipped ({out.relative_to(HERE)})")
            continue
        if a.uniform_max:
            rng = random.Random(f"{ds.name}:{a.seed}")
            r = {c: rng.randint(1, a.uniform_max) for c in C}
        else:
            two = choose(ds, C, n2, a.placement, a.seed)
            r = {c: 2 if c in two else 1 for c in C}
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["customer_id", "resources"])
            for c in C:
                w.writerow([c, r[c]])
        print(f"{ds.name:12s} n={len(C):4d}  R={sum(r.values()):5d}  sum(r-1)={sum(r.values()) - len(C):4d}  -> {out.relative_to(HERE)}")


if __name__ == "__main__":
    main()
