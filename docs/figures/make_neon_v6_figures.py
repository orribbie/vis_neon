"""Report figures for neon_v6 (docs/assets/neon_v6/*.png) from docs/figures/figure_data/*.json.

    python3 docs/figures/make_neon_v6_figures.py        # any Python with numpy + matplotlib

Colours (validated categorical slots, light surface): neon_v6 #257de0, neon_v4 #f47230,
neon_v1 #00b894; everything else neutral grey. Every series is also labelled directly.
"""
import json, math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/figures/figure_data"
OUT = ROOT / "docs/assets/neon_v6"
OUT.mkdir(parents=True, exist_ok=True)

C = {"neon_v6": "#257de0", "neon_v4": "#f47230", "neon_v1": "#00b894", "grey": "#9a9a9a", "dark": "#5c5c5c"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 15, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "figure.dpi": 100, "savefig.dpi": 200,
    "savefig.facecolor": "white", "axes.facecolor": "white"})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print("wrote", OUT / name)


def mm_fmt(ax, axis="x"):
    f = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(f)


runs = json.load(open(DATA / "server_runs.json"))

# 1. final challenge: the three attempts --------------------------------------------------------
fin = {r["session"]: r for r in runs if r["challenge"] == "8869523a7415"}
att = [("#1  neon_v4", fin["ebd92e8dfadf"], C["neon_v4"]), ("#2  neon_v5", fin["de7781b5b449"], C["grey"]),
       ("#3  neon_v6 (selected)", fin["30f7986ee19c"], C["neon_v6"])]
fig, ax = plt.subplots(figsize=(10, 3.6))
for i, (lab, r, col) in enumerate(att[::-1]):
    d = 1000 * r["distance_m"]
    ax.plot([0.1, d], [i, i], color=GRID, lw=2, zorder=1)
    ax.scatter([d], [i], s=130, color=col, zorder=3, edgecolor="white", linewidth=2)
    ax.text(d * 1.18, i, f"{d:.2f} mm  ·  {r['steps']} steps  ·  {r['heading_deg']:.1f}°  ·  10/10, SPL 1.0",
            va="center", fontsize=12, color=INK)
ax.set_yticks(range(3)); ax.set_yticklabels([a[0] for a in att[::-1]], fontsize=13, color=INK)
ax.set_xscale("log"); ax.set_xlim(0.1, 400); mm_fmt(ax)
for v, lab in ((0.12, "1st 0.12"), (0.58, "3rd 0.58"), (2.75, "5th 2.75")):
    ax.axvline(v, color="#c9c9c9", lw=1, ls=(0, (3, 3)), zorder=0)
    ax.text(v, 2.55, lab, ha="center", fontsize=10, color=INK2)
ax.set_xlabel("arrival distance from the goal (mm, log scale); dashed: final leaderboard positions")
ax.grid(axis="y", visible=False); ax.set_ylim(-0.6, 2.85)
ax.set_title("Final challenge: neon_v6 arrived 3.18 mm from the goal, 13x closer than neon_v4", loc="left")
save(fig, "fig_final_attempts.png")

# 2. practice challenges: neon_v1 vs neon_v4 vs neon_v6 ---------------------------------------
grids = ["21x21", "31x31", "41x41", "51x51"]
fig, ax = plt.subplots(figsize=(10, 4.8))
off = {"neon": -0.22, "neon_v4": 0.0, "neon_v6": 0.22}
lab = {"neon": "neon_v1", "neon_v4": "neon_v4", "neon_v6": "neon_v6"}
for prof, dx in off.items():
    col = C[lab[prof]]
    for gi, g in enumerate(grids):
        rs = [r for r in runs if r["grid"] == g and r["profile"] == prof]
        ok = [1000 * r["distance_m"] for r in rs if r["distance_m"] is not None and r["points"] == 10]
        bad = [r for r in rs if r["points"] != 10]
        ax.scatter(np.full(len(ok), gi + dx), ok, s=90, color=col, edgecolor="white", linewidth=1.5, zorder=3)
        for _ in bad:
            ax.scatter([gi + dx], [40], marker="x", s=90, color=col, linewidth=2.5, zorder=3)
            ax.text(gi + dx + 0.06, 40, "0/10 (goal 0.4 m off)", fontsize=10, color=INK2, va="center")
ax.set_xticks(range(4)); ax.set_xticklabels([g.replace("x", "×") + " practice" for g in grids], color=INK)
ax.set_yscale("log"); ax.set_ylim(0.3, 60); mm_fmt(ax, "y")
ax.set_ylabel("arrival distance (mm, log scale)")
for prof, y, txt in (("neon", 3.4, "neon_v1"), ("neon_v4", 7.2, "neon_v4"), ("neon_v6", 0.62, "neon_v6")):
    pass
handles = [plt.Line2D([], [], marker="o", ls="", color=C[k], markersize=10, label=k) for k in ("neon_v1", "neon_v4", "neon_v6")]
ax.legend(handles=handles, loc="upper left", frameon=False, ncol=3, fontsize=12)
for r in runs:
    if r["profile"] == "neon_v6" and r["grid"] in grids:
        gi = grids.index(r["grid"])
        ax.text(gi + 0.30, 1000 * r["distance_m"], f"{1000 * r['distance_m']:.2f} mm", va="center", fontsize=10.5, color=INK)
ax.set_title("On the practice mazes neon_v6 arrives under 1 mm; neon_v1 and neon_v4 arrive 3-15 mm away", loc="left")
ax.grid(axis="x", visible=False)
save(fig, "fig_practice_server.png")

# 3. local paired test: CDF of true arrival error ----------------------------------------------
loc = json.load(open(DATA / "local_ab.json"))
series = [("neon_v4 (+goal tour, opus_v6)", "neon_v4 baseline", C["neon_v4"], "-"),
          ("opus_v7 (photo consensus)", "+ photo consensus", C["grey"], (0, (4, 2))),
          ("neon_v5.5", "+ DVO restart, fine docking (neon_v5.5)", C["dark"], (0, (1, 1.5))),
          ("neon_v6", "neon_v6: + calibration, corrective steps", C["neon_v6"], "-")]
fig, ax = plt.subplots(figsize=(10, 5.2))
for key, name, col, ls in series:
    d = np.sort([1000 * v["distance_m"] for v in loc[key].values()])
    y = np.arange(1, len(d) + 1) / len(d)
    ax.step(np.r_[0.05, d], np.r_[0, y], where="post", color=col, lw=2.2, ls=ls, label=f"{name}  (median {np.median(d):.1f} mm)")
ax.set_xscale("log"); ax.set_xlim(0.2, 20); mm_fmt(ax)
ax.set_ylim(0, 1.02); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
ax.set_xlabel("true arrival distance (mm, log scale)"); ax.set_ylabel("share of runs at or below")
ax.axvline(1.0, color="#c9c9c9", lw=1, ls=(0, (3, 3))); ax.text(1.03, 0.52, "1 mm", color=INK2, fontsize=10)
ax.legend(loc="upper left", frameon=False, fontsize=11)
ax.set_title("Local test, 27 paired runs: median arrival 7.8 mm (neon_v4) to 1.4 mm (neon_v6)", loc="left")
save(fig, "fig_local_cdf.png")

# 4. photo estimators vs the server's measured arrival (12 saved check-in frames) ----------------
est = json.load(open(DATA / "estimator_vs_server.json"))
fig, ax = plt.subplots(figsize=(10, 3.8))
for row, (key, name, face) in enumerate((("sift", "RootSIFT", "white"), ("dvo", "DVO (neon_v4 trusts this)", C["dark"]))):
    errs = [abs(r[key][0] - r["server"][0]) * 10 for r in est if r[key][0] is not None]
    ax.scatter(np.clip(errs, 0.05, None), np.full(len(errs), row) + np.linspace(-0.12, 0.12, len(errs)), s=90,
               facecolor=face, edgecolor=C["dark"], linewidth=1.6, zorder=3)
    ax.text(0.06, row + 0.33, f"{name}: median {np.median(errs):.1f} mm, worst {max(errs):.1f} mm", fontsize=12, color=INK)
fr = next(r for r in est if r["session"] == "ebd92e8dfadf")
ax.annotate("final attempt #1: DVO said 14.7 mm,\nserver measured 40.9 mm", xy=(abs(fr["dvo"][0] - fr["server"][0]) * 10, 1.0),
            xytext=(4.5, 0.45), fontsize=11, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
ax.set_xscale("log"); ax.set_xlim(0.05, 100); mm_fmt(ax)
ax.set_yticks([]); ax.set_ylim(-0.45, 1.65)
ax.set_xlabel("|estimated distance - server distance| at check-in (mm, log scale), 12 server runs")
ax.set_title("DVO is usually precise but fails badly; RootSIFT is never off by more than 4 mm", loc="left")
ax.grid(axis="y", visible=False)
save(fig, "fig_estimator_vs_server.png")

# 5. final attempt #1: what each estimator said on the last approach frames ----------------------
a1 = json.load(open(DATA / "final_attempt1_estimates.json"))
rows = [r for r in a1["rows"] if r["tick"] >= 544]
t = [r["tick"] for r in rows]
fig, ax = plt.subplots(figsize=(10, 4.8))
ax.plot(t, [r["dvo_tracker_seed_cm"] for r in rows], color=C["neon_v4"], lw=2, marker="o", ms=4, label="DVO from the tracked pose (what neon_v4 used)")
ts = [r["tick"] for r in rows if r["rootsift_cm"] is not None]
ax.scatter(ts, [r["rootsift_cm"] for r in rows if r["rootsift_cm"] is not None], s=60, facecolor="white", edgecolor=C["dark"], linewidth=1.6, zorder=3, label="RootSIFT")
tr = [r["tick"] for r in rows if r["dvo_restart_cm"] is not None]
ax.scatter(tr, [r["dvo_restart_cm"] for r in rows if r["dvo_restart_cm"] is not None], s=70, color=C["neon_v6"], zorder=4, edgecolor="white", linewidth=1.2, label="DVO restarted from RootSIFT (neon_v6)")
ax.scatter([580], [a1["server_truth_at_580_cm"]], marker="*", s=320, color=INK, zorder=5, label="server: 4.09 cm at check-in")
ax.set_xlabel("tick"); ax.set_ylabel("estimated distance to goal (cm)")
ax.set_ylim(0, 14); ax.set_xlim(546.5, 581.5)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=11)
ax.annotate("tick 579: DVO says 1.9 cm in front,\nrobot steps back 3 cm and checks in", xy=(579, 1.93), xytext=(561.5, 0.5),
            fontsize=11, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
ax.set_title("Attempt #1 checked in on a stuck DVO estimate; the restart finds 3.96 cm", loc="left")
save(fig, "fig_attempt1_estimates.png")

# 6. calibration accuracy (ground truth) -------------------------------------------------------
cal = sorted(json.load(open(DATA / "calibration.json")), key=lambda r: r["offset_mm"])
fig, ax = plt.subplots(figsize=(10, 5.2))
for i, r in enumerate(cal):
    ax.plot([r["offset_mm"], r["residual_mm"]], [i, i], color=GRID, lw=2.5, zorder=1)
ax.scatter([r["offset_mm"] for r in cal], range(len(cal)), s=70, color=C["grey"], zorder=3, label="photo-0 offset before calibration")
ax.scatter([r["residual_mm"] for r in cal], range(len(cal)), s=70, color=C["neon_v6"], zorder=4, label="left after 4-photo calibration")
ax.set_yticks([]); ax.set_xlim(0, max(max(r["offset_mm"], r["residual_mm"]) for r in cal) + 0.25)
ax.set_xlabel("estimate offset at the goal (mm), 23 local runs with ground truth")
med0, med1 = np.median([r["offset_mm"] for r in cal]), np.median([r["residual_mm"] for r in cal])
ax.legend(loc="lower right", frameon=False, fontsize=11)
ax.set_title(f"The 360° four-photo calibration halves the estimate offset: median {med0:.2f} to {med1:.2f} mm", loc="left")
ax.grid(axis="y", visible=False)
save(fig, "fig_calibration.png")

# 7. final attempt #3 tick budget -----------------------------------------------------------------
a3 = json.load(open(DATA / "final_attempt3.json"))
fig, ax = plt.subplots(figsize=(10, 3.2))
segs = [(0, a3["first_photo_tick"], "route following", "#d9d9d9"),
        (a3["first_photo_tick"], a3["fine_start_tick"], "photo approach", "#b8b8b8"),
        (a3["fine_start_tick"], a3["checkin_tick"], "fine docking", C["neon_v6"])]
pos = {"route following": (283, "center"), "photo approach": (600, "right"), "fine docking": (650, "left")}
for a, b, name, col in segs:
    ax.barh(0, b - a, left=a, height=0.42, color=col, edgecolor="white", linewidth=2)
    x, ha = pos[name]
    ax.text(x, 0.3, f"{name}\n{a}-{b}", ha=ha, va="bottom", fontsize=11, color=INK)
cut = round(0.90 * a3["reference_ticks"] - a3["calib_need"])
for x, txt, ha in ((cut, f"calibration cut-off ~{cut}\n(needs 220 ticks before relax)", "right"),
                   (round(0.90 * a3["reference_ticks"]), "relax 850", "right"),
                   (a3["reference_ticks"], "reference 944\n(SPL 1.0 limit)", "left")):
    ax.axvline(x, color=INK2, lw=1, ls=(0, (3, 3)))
    ax.text(x + (6 if ha == "left" else -6), -0.38, txt, ha=ha, va="top", fontsize=10.5, color=INK)
ax.set_xlim(0, 1060); ax.set_ylim(-1.05, 1.0); ax.set_yticks([])
ax.set_xlabel("tick")
ax.set_title(f"Attempt #3 started fine docking at tick {a3['fine_start_tick']}, about 11 ticks too late to calibrate", loc="left")
ax.grid(False)
save(fig, "fig_attempt3_timeline.png")

# 8. final map, planned route and the driven path of attempt #3 ----------------------------------
z = np.load(ROOT / "cache/8869523a7415/gridnav-map.npz")
occ = z["occ"] > 0.5; n = occ.shape[0]
fig = plt.figure(figsize=(11, 6.2))
ax = fig.add_axes([0.0, 0.0, 0.56, 1.0])
ax.imshow(np.where(occ, 0.15, 1.0), cmap="gray", vmin=0, vmax=1, origin="lower",
          extent=(-0.1, (n - 1) * 0.2 + 0.1, -0.1, (n - 1) * 0.2 + 0.1), interpolation="nearest")
P = np.array(a3["plan_poses"]); D = np.array(a3["driven"])
ax.plot(P[:, 0], P[:, 1], color="#8f8f8f", lw=2.2, ls=(0, (2, 1.5)), label="planned route (567 ticks)")
ax.plot(D[:, 0], D[:, 1], color=C["neon_v6"], lw=2.2, label="driven path, attempt #3 (698 ticks)")
ax.scatter([a3["start"][0]], [a3["start"][1]], s=110, color=INK, zorder=5)
ax.text(a3["start"][0] + 0.15, a3["start"][1] - 0.32, "start", fontsize=12, color=INK,
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
gx, gy, gth = a3["goal"]
ax.scatter([gx], [gy], s=160, facecolor="white", edgecolor=C["neon_v6"], linewidth=2.5, zorder=6)
ax.text(gx - 1.0, gy + 0.25, "goal", fontsize=12, color=INK, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
ax.legend(loc="lower right", frameon=True, fontsize=10.5, facecolor="white", edgecolor="#dddddd")
ax2 = fig.add_axes([0.66, 0.12, 0.33, 0.72])
gx, gy, gth = a3["goal_final"]                      # the photo-corrected goal the robot docked to
c, s_ = math.cos(gth), math.sin(gth)
last = D[a3["first_photo_tick"]:]
rel = np.stack([(last[:, 0] - gx) * c + (last[:, 1] - gy) * s_, -(last[:, 0] - gx) * s_ + (last[:, 1] - gy) * c], 1) * 1000
k0 = a3["fine_start_tick"] - a3["first_photo_tick"]
ax2.plot(rel[:k0 + 1, 0], rel[:k0 + 1, 1], color="#b8b8b8", lw=1.6, label="photo approach")
ax2.plot(rel[k0:, 0], rel[k0:, 1], color=C["neon_v6"], lw=1.8, marker="o", ms=3, label="fine docking")
ax2.scatter([0], [0], marker="+", s=200, color=INK, zorder=5, linewidth=2)
ax2.set_xlim(-60, 60); ax2.set_ylim(-60, 60); ax2.set_aspect("equal")
ax2.set_xlabel("along goal heading (mm)"); ax2.set_ylabel("to the goal's left (mm)")
ax2.set_title("Last 132 ticks, relative to the\nphoto-corrected goal (tracked pose)", fontsize=12, loc="left")
ax2.legend(loc="lower left", frameon=False, fontsize=10.5)
save(fig, "fig_final_map_path.png")

# 9. neon_v6 pipeline flow diagram -----------------------------------------------------------------
fig = plt.figure(figsize=(13, 6.4)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
ax.set_xlim(0, 13); ax.set_ylim(0, 6.4)


def box(x, y, w, h, title, sub, new=False):
    fc = "#e9f1fb" if new else "#f3f3f3"; ec = C["neon_v6"] if new else "#c4c4c4"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.6))
    ax.text(x + 0.12, y + h - 0.16, title, fontsize=12.5, fontweight="bold", color=INK, va="top")
    ax.text(x + 0.12, y + h - 0.5, sub, fontsize=10.5, color=INK2, va="top", linespacing=1.35)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#8a8a8a", lw=1.4))


ax.text(0.25, 6.15, "Offline, once per challenge (no session)", fontsize=13, fontweight="bold", color=INK)
W, H = 2.95, 1.35
off_boxes = [("Exploration data", "27,760 frames, 3 routes\nactions, no poses"),
             ("Lattice SLAM map", "wall-edge depth + EKF tracking\nmulti-pass, slip-trimmed, 41×41"),
             ("Goal localization", "4 goal photos: depth raycast\n+ RootSIFT refine (0.39 cm)"),
             ("C99 A* plan + gate", "continuous actions, 10 cm\nclearance; map quality checks")]
for i, (t_, s__) in enumerate(off_boxes):
    box(0.25 + i * 3.2, 4.45, W, H, t_, s__)
    if i:
        arrow(0.25 + i * 3.2 - 0.25, 5.12, 0.25 + i * 3.2, 5.12)
ax.text(0.25, 3.95, "Online, every tick", fontsize=13, fontweight="bold", color=INK)
on_boxes = [("Perceive + localize", "320-ray depth scan; EKF\nscan-to-map, 360° recovery", False),
            ("Follow / replan", "C99 A*, local repair,\n5 mm micro-dock near goal", False),
            ("Photo approach (<40 cm)", "DVO + RootSIFT must agree;\non conflict restart DVO from\nRootSIFT, keep lower RMSE", True),
            ("Fine docking (<12 mm)", "360° 4-photo calibration if\n≥ 220 ticks left; nudges,\nre-rolls, corrective steps", True)]
for i, (t_, s__, nw) in enumerate(on_boxes):
    box(0.25 + i * 3.2, 1.85, W, 1.7, t_, s__, nw)
    if i:
        arrow(0.25 + i * 3.2 - 0.25, 2.7, 0.25 + i * 3.2, 2.7)
arrow(11.65, 4.45, 11.65, 4.05); ax.plot([11.65, 11.65], [4.05, 3.85], color="#8a8a8a", lw=1.4)
ax.annotate("", xy=(1.7, 3.55), xytext=(1.7, 3.85), arrowprops=dict(arrowstyle="-|>", color="#8a8a8a", lw=1.4))
ax.plot([1.7, 11.65], [3.85, 3.85], color="#8a8a8a", lw=1.4)
box(9.85, 0.25, W, 1.2, "Check-in", "verified estimate ≤ 1.0 mm\n(1.5, 2.5, 4 mm as ticks pass)", True)
arrow(11.3, 1.85, 11.3, 1.45)
ax.add_patch(FancyBboxPatch((0.25, 0.45), 0.35, 0.3, boxstyle="round,pad=0.01", fc="#e9f1fb", ec=C["neon_v6"], lw=1.4))
ax.text(0.7, 0.6, "new in neon_v6 (this report)", fontsize=11, color=INK, va="center")
ax.add_patch(FancyBboxPatch((0.25, 0.05), 0.35, 0.3, boxstyle="round,pad=0.01", fc="#f3f3f3", ec="#c4c4c4", lw=1.4))
ax.text(0.7, 0.2, "inherited from neon_v4", fontsize=11, color=INK, va="center")
save(fig, "fig_flow_neon_v6.png")

# 10. slide 4 versions: the map with route and path, and the docking path, as separate figures -------
fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.imshow(np.where(occ, 0.15, 1.0), cmap="gray", vmin=0, vmax=1, origin="lower",
          extent=(-0.1, (n - 1) * 0.2 + 0.1, -0.1, (n - 1) * 0.2 + 0.1), interpolation="nearest")
ax.plot(P[:, 0], P[:, 1], color="#8f8f8f", lw=2.2, ls=(0, (2, 1.5)), label="planned route (567 ticks)")
ax.plot(D[:, 0], D[:, 1], color=C["neon_v6"], lw=2.2, label="driven path, attempt #3 (698 ticks)")
ax.scatter([a3["start"][0]], [a3["start"][1]], s=90, color=INK, zorder=5)
ax.scatter([a3["goal"][0]], [a3["goal"][1]], s=140, facecolor="white", edgecolor=C["neon_v6"], linewidth=2.5, zorder=6)
ax.text(a3["start"][0] + 0.15, a3["start"][1] - 0.35, "start", fontsize=12, color=INK, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
ax.text(a3["goal"][0] - 1.0, a3["goal"][1] + 0.25, "goal", fontsize=12, color=INK, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
for s in ax.spines.values():
    s.set_visible(False)
ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=11)
save(fig, "fig_map_route.png")

fig, ax2 = plt.subplots(figsize=(7.2, 4.6))
gx, gy, gth = a3["goal_final"]
c, s_ = math.cos(gth), math.sin(gth)
last = D[a3["first_photo_tick"]:]
rel = np.stack([(last[:, 0] - gx) * c + (last[:, 1] - gy) * s_, -(last[:, 0] - gx) * s_ + (last[:, 1] - gy) * c], 1) * 1000
k0 = a3["fine_start_tick"] - a3["first_photo_tick"]
ax2.plot(rel[:k0 + 1, 0], rel[:k0 + 1, 1], color="#b8b8b8", lw=1.6, label=f"photo approach, ticks {a3['first_photo_tick']}-{a3['fine_start_tick']}")
ax2.plot(rel[k0:, 0], rel[k0:, 1], color=C["neon_v6"], lw=1.8, marker="o", ms=3.5, label=f"fine docking, ticks {a3['fine_start_tick']}-{a3['checkin_tick']}")
ax2.scatter([rel[-1, 0]], [rel[-1, 1]], s=120, facecolor="white", edgecolor=C["neon_v6"], linewidth=2.2, zorder=6, label="check-in")
ax2.scatter([0], [0], marker="+", s=220, color=INK, zorder=5, linewidth=2, label="photo-corrected goal")
ax2.set_xlim(-60, 60); ax2.set_ylim(-45, 45); ax2.set_aspect("equal")
ax2.set_xlabel("along the goal heading (mm)"); ax2.set_ylabel("to the goal's left (mm)")
ax2.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=10.5)
save(fig, "fig_dock_path.png")
