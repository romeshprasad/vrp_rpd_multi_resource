#!/usr/bin/env python3
"""Gantt chart of one saved schedule, everything to the time scale.

Customer panel (always drawn), one row per customer, ordered by processing start:
  blue        a vehicle travelling here to drop off; the bar ends when it arrives
  pale blue   units on site, waiting for the customer's remaining units
  red         processing
  pale green  finished, waiting for pickup
  green       a vehicle taking units away; the bar starts at pickup and ends at its next stop
Labels are vehicle x units.
Vehicle panel (only with --vehicles, drawn above), one row per vehicle: travelling, waiting, and every stop (dropoffs above the bar,
pickups below it, labelled customer x units).

  plot_gantt.py ROUTES.csv INSTANCE REQUIREMENT_TAG OUT_PREFIX [--vehicles] [--xmax TIME]

--xmax sets the end of the time axis, so that two schedules can be drawn on the same scale.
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
TRAVEL, WAIT = "#8a8984", "#f3dfa8"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
LANE, GAP, PAD = 0.165, 0.75, 0.05       # inches per box; gap between customers, box margin (in boxes)
VROW = 0.72                              # inches per vehicle row

ROOT = Path(__file__).resolve().parents[1]
routes, inst, tag, out = sys.argv[1:5]
show_vehicles = "--vehicles" in sys.argv[5:]
xmax = float(sys.argv[sys.argv.index("--xmax") + 1]) if "--xmax" in sys.argv else 0.0


def raw(p, skip=1):
    with open(p, newline="") as f:
        return [r for r in csv.reader(f) if r][skip:]


D = [[float(x) for x in r if x.strip()] for r in raw(ROOT / f"data/{inst}/distance_matrix/{inst}_matrix.csv", 0)]
need = {int(c): int(r) for c, r in raw(ROOT / f"data/{inst}/requirements/{tag}/requirements.csv")}
proc = {int(r[0]): float(r[1]) for r in raw(ROOT / f"data/{inst}/job_times/base/job_times.csv")}
ops, home = defaultdict(list), {}
for a, seq, op, c, t in raw(routes):
    if op == "return_to_depot":
        home[int(a) + 1] = float(t)
    else:
        ops[int(a) + 1].append((int(seq), op, int(c), float(t)))
makespan = max(home.values())
xmax = 1.01 * max(xmax, makespan)

# Stops of each vehicle: consecutive equal operations at one customer are one visit.
stops = {}
for v, q in ops.items():
    s = []
    for _, op, c, t in sorted(q):
        if s and s[-1][:3] == [op, c, t]:
            s[-1][3] += 1
        else:
            s.append([op, c, t, 1])
    stops[v] = s
visits = defaultdict(list)               # (op, customer) -> (time, vehicle, units, bar start, bar end)
for v, s in stops.items():
    for i, (op, c, t, u) in enumerate(s):
        if op == "dropoff":
            leave = t - D[s[i - 1][1] if i else 0][c]
            assert abs(leave - (s[i - 1][2] if i else 0.0)) < 0.01       # vehicles never idle before a dropoff
            visits[op, c].append((t, v, u, leave, t))
        else:
            visits[op, c].append((t, v, u, t, t + D[c][s[i + 1][1] if i + 1 < len(s) else 0]))
start = {c: max(x[0] for x in visits["dropoff", c]) for c in need}
for c in need:
    for op in ("dropoff", "pickup"):
        assert sum(x[2] for x in visits[op, c]) == need[c]
    assert min(x[0] for x in visits["pickup", c]) >= start[c] + proc[c] - 0.01

order = sorted(need, key=lambda c: (start[c], c))
ROW = max(3, max(len(q) for q in visits.values()))       # boxes that fit in a customer row
h_veh, h_cust = VROW * len(stops) if show_vehicles else 0, (ROW + GAP) * len(need) * LANE
W, TOP, BOT, MID, LEFT, RIGHT = 17, 1.0 if show_vehicles else 0.75, 0.55, 1.05 if show_vehicles else 0, 1.25, 0.35
H = TOP + h_veh + MID + h_cust + BOT
fig = plt.figure(figsize=(W, H))
wfrac = (W - LEFT - RIGHT) / W
ax = fig.add_axes([LEFT / W, BOT / H, wfrac, h_cust / H])
av = fig.add_axes([LEFT / W, (BOT + h_cust + MID) / H, wfrac, h_veh / H], sharex=ax) if show_vehicles else None
unit = xmax / ((W - LEFT - RIGHT) * 72)       # time per point


def text_width(s, size):
    return len(s) * size * 0.68 * unit


def rect(axis, x0, x1, y, h, color, z=2):
    axis.add_patch(Rectangle((x0, y + PAD), x1 - x0, h - 2 * PAD, facecolor=color, edgecolor="none", zorder=z))


# ---- vehicles
for i, v in enumerate(sorted(stops) if show_vehicles else []):
    loc, now = 0, 0.0
    last = {"dropoff": [-1e9] * 2, "pickup": [-1e9] * 2}      # right end of the labels on each level
    for op, c, t, u in stops[v]:
        arrive = now + D[loc][c]
        if arrive > now:
            rect(av, now, arrive, i + 0.38, 0.24, TRAVEL)
        if t > arrive + 1e-6:
            rect(av, arrive, t, i + 0.38, 0.24, WAIT)
        color, sgn = (BLUE, -1) if op == "dropoff" else (GREEN, 1)
        label = f"C{c}×{u}"
        w = text_width(label, 7) + 4 * unit
        lev = 0 if t - w / 2 >= last[op][0] else 1
        last[op][lev] = t + w / 2
        tip = i + 0.5 + sgn * (0.17 + 0.17 * lev)
        av.plot([t, t], [i + 0.5 - 0.12 * sgn, tip], color=color, lw=1.8, solid_capstyle="butt", zorder=4)
        av.text(t, tip, label, ha="center", va="bottom" if sgn < 0 else "top", fontsize=7, color=INK, zorder=5)
        loc, now = c, t
    rect(av, now, home[v], i + 0.38, 0.24, TRAVEL)
    av.axhline(i + 1, color=GRID, lw=0.7, zorder=0)
if show_vehicles:
    av.set_ylim(len(stops), 0)
    av.set_yticks([i + 0.5 for i in range(len(stops))], [f"V{v}" for v in sorted(stops)])

# ---- customers
y, ticks, names = GAP / 2, [], []
for c in order:
    s, f = start[c], start[c] + proc[c]
    ticks.append(y + ROW / 2)
    names.append(f"C{c}  (needs {need[c]})")
    rect(ax, s, f, y, ROW, RED)
    ax.text((s + f) / 2, y + ROW / 2, f"{proc[c]:g}", ha="center", va="center", color="white", fontsize=7.5, zorder=4)
    for op, color, pale in (("dropoff", BLUE, PBLUE), ("pickup", GREEN, PGREEN)):
        lane = y + (ROW - len(visits[op, c])) / 2
        for t, v, u, b0, b1 in sorted(visits[op, c]):
            w0, w1 = (t, s) if op == "dropoff" else (f, t)
            if w1 > w0:
                rect(ax, w0, w1, lane, 1, pale, 1)
            rect(ax, b0, max(b1, b0 + 1.5 * unit), lane, 1, color, 3)
            label, kw = f"V{v}×{u}", dict(va="center", fontsize=7.5, fontweight="bold", zorder=5)
            if b1 - b0 >= text_width(label, 7.5):
                ax.text((b0 + b1) / 2, lane + 0.5, label, ha="center", color="white", **kw)
            elif op == "dropoff":
                ax.text(b0 - 3 * unit, lane + 0.5, label, ha="right", color=INK, **kw)
            else:
                ax.text(b1 + 3 * unit, lane + 0.5, label, ha="left", color=INK, **kw)
            lane += 1
    y += ROW + GAP
    ax.axhline(y - GAP / 2, color=GRID, lw=0.7, zorder=0)
ax.set_ylim(y - GAP / 2, 0)
ax.set_yticks(ticks, names)

for axis, height, title, handles in (
        (av, h_veh, "Vehicles", [Patch(color=TRAVEL, label="Travelling"), Patch(color=WAIT, label="Waiting for processing to finish"),
                                 Patch(color=BLUE, label="Dropoff (customer × units)"), Patch(color=GREEN, label="Pickup (customer × units)")]),
        (ax, h_cust, "Customers", [Patch(color=BLUE, label="Travelling here to drop off"), Patch(color=PBLUE, label="Units waiting for the rest"),
                                   Patch(color=RED, label="Processing (duration)"), Patch(color=PGREEN, label="Finished, waiting for pickup"),
                                   Patch(color=GREEN, label="Picked up, travelling to the next stop")])):
    if axis is None:
        continue
    axis.set_xlim(0, xmax)
    axis.axvline(makespan, color=INK, lw=1, ls=(0, (4, 3)), zorder=1)
    axis.grid(axis="x", color=GRID, lw=0.7)
    axis.set_axisbelow(True)
    axis.tick_params(length=0, labelcolor=INK, labelsize=8.5)
    for sp in axis.spines.values():
        sp.set_visible(False)
    if show_vehicles:
        axis.text(0, 1 + 0.38 / height, title, transform=axis.transAxes, fontsize=11, fontweight="bold", color=INK, va="bottom")
    axis.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1 + 0.06 / height), ncol=5, frameon=False,
                fontsize=9, borderaxespad=0, borderpad=0)
top, h_top = (av, h_veh) if show_vehicles else (ax, h_cust)
top.text(makespan, 1 + 0.06 / h_top, f"makespan {makespan:g}", transform=top.get_xaxis_transform(), ha="right", va="bottom", fontsize=9, color=INK)
ax.set_xlabel("Time", color=MUTED)
fig.text(LEFT / W, 1 - 0.12 / H, f"{inst}: " + ("one schedule seen by vehicle and by customer" if show_vehicles else "how each customer gets and returns its units"), fontsize=13, color=INK, va="top")
Path(out).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=110)
print(out, "makespan", makespan)
