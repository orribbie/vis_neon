#!/usr/bin/env python3
"""Regenerate docs/assets/report_fig3_failure_analysis.png (Slide 6 failure figure).

Recovered from the original inline plotting command (2026-12-01) and relabelled
to match the code:
  * agent.py GridNavAgent._localize: rms > 2.5 (or rms > 1.5 with jump > 6 cm)
    only triggers a lattice heading retry; the pose is REJECTED only if, after the
    retry, rms > 3.0 (or rms > 1.6 with jump > 7 cm) or fewer than 15 points.
  * Ticks whose fit returned no valid RMS (NaN) are drawn clipped at 5.9 and
    labelled "no valid fit (clipped)"; ticks with < 15 scan points are skipped by
    the tracker and leave gaps.

Inputs (not committed; produced by the live runs):
  cache/70594c50463a/runs/20261124-161952-gridnav  (4014f8c1b137, Attempt 1, 0/10)
  cache/70594c50463a/runs/20261124-192805-gridnav  (545f81b75788, neon_v4, 10/10)
Usage (repo root):  python docs/figures/make_fig3_failure.py
"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CID = "70594c50463a"
CLIP = 5.9

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.labelsize": 9.5, "figure.facecolor": "white",
    "axes.facecolor": "#f8fafc", "axes.edgecolor": "#cbd5e1", "grid.color": "#e2e8f0",
})


def load_trace(session_id):
    for rdir in sorted((ROOT / "cache" / CID / "runs").glob("*-gridnav")):
        s = json.loads((rdir / "run-summary.json").read_text())
        if s["result"]["session_id"] == session_id:
            return [json.loads(l) for l in (rdir / "gridnav-trace.jsonl").read_text().splitlines() if l.strip()]
    raise FileNotFoundError(session_id)


def rms_series(tr):
    t, r, t_nan, t_rej, r_rej = [], [], [], [], []
    for rec in tr:
        loc = rec.get("loc") or {}
        v = loc.get("rms")
        if not isinstance(v, (int, float)):
            continue
        if math.isnan(v):
            t_nan.append(rec["tick"])
            t.append(rec["tick"]); r.append(CLIP)
        else:
            t.append(rec["tick"]); r.append(min(CLIP, v))
        if loc.get("rejected"):
            t_rej.append(rec["tick"]); r_rej.append(CLIP if math.isnan(v) else min(CLIP, v))
    return t, r, t_nan, t_rej, r_rej


tr_f1 = load_trace("4014f8c1b137")
tr_v4 = load_trace("545f81b75788")
t1, rms1, t1_nan, rej1_t, rej1_r = rms_series(tr_f1)
t4, rms4, _, rej4_t, _ = rms_series(tr_v4)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7), dpi=220)
ax1.axvspan(112, 480, color="#fee2e2", alpha=0.45,
            label="Attempt 1 ticks 112-480: <15 scan pts (skipped) or no valid fit")
ax1.plot(t1, rms1, color="#dc2626", lw=1.2, alpha=0.85,
         label=f"Attempt 1 (4014f8c1, 0/10): {len(rej1_t)} rejected")
ax1.scatter(rej1_t, rej1_r, s=18, c="#dc2626", marker="x", zorder=5)
ax1.scatter(t1_nan, [CLIP] * len(t1_nan), s=10, c="#7f1d1d", marker="s", zorder=6,
            label=f"no valid fit (clipped at {CLIP})")
ax1.plot(t4, rms4, color="#16a34a", lw=1.5,
         label=f"Fixed neon_v4 (545f81b7, 10/10): {len(rej4_t)} rejected")
ax1.axhline(2.5, color="#f59e0b", ls=":", lw=1.3, label="2.5 = lattice retry")
ax1.axhline(3.0, color="#b45309", ls="--", lw=1.3, label="3.0 (or 1.6 + 7 cm jump) = reject")
ax1.annotate("Tick 104: first rejection (rms=3.57)\nentering -0.40 m shortened corridor\n"
             "-> checked in at [31,20], 0 photos",
             xy=(104, 3.57), xytext=(135, 3.65),
             arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3), fontsize=7.9, color="#991b1b",
             bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#dc2626", alpha=0.95))
ax1.set_xlim(0, 600); ax1.set_ylim(0, 8.3)
ax1.set_yticks(range(0, 7))
ax1.set_xlabel("Online navigation tick"); ax1.set_ylabel("EKF scan-to-map RMS")
ax1.set_title("Failure 1: Full-FOV Scrape -> -0.40 m Corridor Error")
ax1.grid(ls="--", alpha=0.6)
ax1.legend(loc="upper center", ncol=2, fontsize=6.4, framealpha=0.97, columnspacing=1.0)

ax2.set_xlim(-0.095, 0.095); ax2.set_ylim(0, 2.25)
ax2.set_yticks([0.55, 1.55]); ax2.set_yticklabels(["v4 fix\ntol = 0.032", "v3 bug\ntol = 0.024"], fontweight="bold")
ax2.set_xlabel("Heading error  wrap(theta0 + n*0.06 - theta_goal)  [rad]")
ax2.set_title("Failure 2: Discrete Turn Lattice (TURN = 0.06 rad)")
ax2.grid(axis="x", ls="--", alpha=0.5)
ax2.add_patch(Rectangle((-0.024, 1.25), 0.048, 0.58, fc="#bbf7d0", ec="#16a34a", lw=1.4))
ax2.add_patch(Rectangle((0.024, 1.25), 0.012, 0.58, fc="#fecaca", ec="#dc2626", lw=1.0, ls="--"))
ax2.add_patch(Rectangle((-0.036, 1.25), 0.012, 0.58, fc="#fecaca", ec="#dc2626", lw=1.0, ls="--"))
for n in (-2, -1, 0, 1):
    th = 0.030 + n * 0.060
    if -0.092 <= th <= 0.092:
        ax2.scatter([th], [1.55], s=70, c="#dc2626", edgecolors="white", lw=1.2, zorder=5)
        ax2.text(th, 1.92, f"n={n:+d} ({th:+.2f})", ha="center", fontsize=7.4, color="#991b1b", fontweight="bold")
ax2.text(0.0, 1.12, "UNREACHABLE (20% dead zone) -> 80,000-node timeout / CHECKIN-noplan",
         ha="center", fontsize=7.7, color="#b91c1c", fontweight="bold")
ax2.add_patch(Rectangle((-0.032, 0.25), 0.064, 0.58, fc="#bbf7d0", ec="#16a34a", lw=1.4))
for n in (-2, -1, 0, 1):
    th = 0.030 + n * 0.060
    if -0.092 <= th <= 0.092:
        inside = abs(th) <= 0.032
        ax2.scatter([th], [0.55], s=70, c="#16a34a" if inside else "#64748b", edgecolors="white", lw=1.2, zorder=5)
        ax2.text(th, 0.92, f"n={n:+d} ({th:+.2f})", ha="center", fontsize=7.4,
                 color="#166534" if inside else "#475569", fontweight="bold")
ax2.text(0.0, 0.10, "100% REACHABLE (tol >= TURN/2) -> C99 5 mm micro_dock_c: 0.06 ms (60 nodes)",
         ha="center", fontsize=7.7, color="#15803d", fontweight="bold")

fig.tight_layout()
out = ROOT / "docs/assets/report_fig3_failure_analysis.png"
fig.savefig(out, dpi=220, bbox_inches="tight")
print("wrote", out.relative_to(ROOT), "| attempt1 rejected:", len(rej1_t), "nan:", len(t1_nan), "| v4 rejected:", len(rej4_t))
