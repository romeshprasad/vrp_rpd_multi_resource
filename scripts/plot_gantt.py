#!/usr/bin/env python3
"""Customer Gantt chart of one saved schedule: who brings and who collects each customer's units.

One row per customer, all the same height, ordered by processing start. Every vehicle visit is
one box of the same height, stacked by time; the label gives the units.
  blue box, right edge = arrival      dropoff, labelled vehicle x units
  pale blue                           units on site, waiting for the customer's remaining units
  red                                 processing
  pale green                          finished, waiting for pickup
  green box, left edge = pickup time  pickup, labelled vehicle x units
Dropoff and pickup take no time in the model, so the width of the labelled boxes has no meaning.

  plot_gantt.py ROUTES.csv INSTANCE REQUIREMENT_TAG OUT_PREFIX
"""
import csv, sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

BLUE, RED, GREEN = "#2a78d6", "#e34948", "#008300"
PBLUE, PGREEN = "#cde2fb", "#c4e6c4"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
LANE, GAP = 0.165, 0.75          # inches per vehicle box; gap between customers, in boxes

ROOT = Path(__file__).resolve().parents[1]
routes, inst, tag, out = sys.argv[1:5]


def raw(p):
    with open(p, newline="") as f:
        return [r for r in csv.reader(f) if r][1:]


need = {int(c): int(r) for c, r in raw(ROOT / f"data/{inst}/requirements/{tag}/requirements.csv")}
proc = {int(r[0]): float(r[1]) for r in raw(ROOT / f"data/{inst}/job_times/base/job_times.csv")}
ops, makespan = defaultdict(list), 0.0
for a, seq, op, c, t in raw(routes):
    if op == "return_to_depot":
        makespan = max(makespan, float(t))
    else:
        ops[int(a) + 1].append((int(seq), op, int(c), float(t)))
visits = defaultdict(list)                       # (op, customer) -> [time, vehicle, units]
for v, q in ops.items():
    prev = None
    for _, op, c, t in sorted(q):
        if prev == (op, c, t):
            visits[op, c][-1][2] += 1
        else:
            visits[op, c].append([t, v, 1])
        prev = (op, c, t)
start = {c: max(t for t, _, _ in visits["dropoff", c]) for c in need}
for c in need:
    for op in ("dropoff", "pickup"):
        assert sum(u for _, _, u in visits[op, c]) == need[c]
    assert min(t for t, _, _ in visits["pickup", c]) >= start[c] + proc[c] - 0.01

order = sorted(need, key=lambda c: (start[c], c))
ROW = max(3, max(len(q) for q in visits.values()))   # boxes that fit in a row
lanes = (ROW + GAP) * len(need)
fig, ax = plt.subplots(figsize=(17, lanes * LANE + 1.7))
plt.rcParams["font.family"] = "DejaVu Sans"
box = makespan * 0.034                           # width of a labelled box
box_h = 0.10


def rect(x, y, w, h, color, z=2):
    ax.add_patch(Rectangle((x, y + box_h / 2), w, h - box_h, facecolor=color, edgecolor="none", zorder=z))


y, ticks, names = GAP / 2, [], []
for c in order:
    r, s, f = ROW, start[c], start[c] + proc[c]
    ticks.append(y + r / 2)
    names.append(f"C{c}  (needs {need[c]})")
    rect(s, y, proc[c], r, RED)
    ax.text(s + proc[c] / 2, y + r / 2, f"{proc[c]:g}", ha="center", va="center", color="white", fontsize=7.5, zorder=4)
    for op, color, pale in (("dropoff", BLUE, PBLUE), ("pickup", GREEN, PGREEN)):
        lane = y + (ROW - len(visits[op, c])) / 2
        for t, v, u in sorted(visits[op, c]):
            x = t - box if op == "dropoff" else t
            a, b = (t, s) if op == "dropoff" else (f, t)
            if b > a:
                rect(a, lane, b - a, 1, pale, 1)
            rect(x, lane, box, 1, color, 3)
            ax.text(x + box / 2, lane + 0.5, f"V{v}×{u}", ha="center", va="center", color="white",
                    fontsize=7.5, fontweight="bold", zorder=4)
            lane += 1
    y += r + GAP
    ax.axhline(y - GAP / 2, color=GRID, lw=0.7, zorder=0)

ax.axvline(makespan, color=INK, lw=1, ls=(0, (4, 3)), zorder=0)
ax.text(makespan, -0.4, f"makespan {makespan:g}", ha="center", va="bottom", fontsize=9, color=INK)
ax.set_ylim(y - GAP / 2, 0)
ax.set_xlim(min(0, min(t for k in visits if k[0] == "dropoff" for t, _, _ in visits[k]) - box) - box * 0.2, max(makespan, max(t for k in visits for t, _, _ in visits[k]) + box) * 1.01)
ax.set_yticks(ticks, names, fontsize=8.5, color=INK)
ax.set_xlabel("Time", color=MUTED)
ax.grid(axis="x", color=GRID, lw=0.7); ax.set_axisbelow(True)
ax.tick_params(length=0, labelcolor=INK)
for sp in ax.spines.values():
    sp.set_visible(False)
top = lanes * LANE
ax.set_title(f"{inst}: how each customer gets and returns its units", loc="left", fontsize=13, color=INK, pad=42)
ax.legend(handles=[Patch(color=BLUE, label="Dropoff (box ends at arrival)"),
                   Patch(color=PBLUE, label="Units waiting for the rest"),
                   Patch(color=RED, label="Processing (number = duration)"),
                   Patch(color=PGREEN, label="Finished, waiting for pickup"),
                   Patch(color=GREEN, label="Pickup (box starts at pickup)")],
          loc="lower left", bbox_to_anchor=(0, 1 + 0.12 / top), ncol=5, frameon=False, fontsize=9, borderaxespad=0)
fig.tight_layout()
Path(out).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=110)
print(out, "makespan", makespan)
