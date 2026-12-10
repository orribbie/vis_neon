"""Render a run folder into an MP4 for the report: camera, goal photos, top-down map, status.

    python source/gridnav/make_run_video.py cache/<challenge>/runs/<run>
    python source/gridnav/make_run_video.py <run_dir> --out /path/to/video.mp4 --fps 20 --stills

Everything is read from the run folder and its challenge cache; nothing is sent anywhere.

  gridnav-trace.jsonl   per-step estimated pose, goal estimate and action (agent.finish)
  NNNNN.jpg             camera frames saved during the run. Supports both every-step captures
                        (00000.jpg, 00001.jpg, ...) and sparse legacy captures (e.g. every
                        5th step: 00000.jpg, 00005.jpg, ...), holding the latest frame in
                        between.
  mission.json, session.json, result.json, run-summary.json
                        mission metadata, challenge/session ids and server/local result
  ../../gridnav-map.npz occupancy map used for the run
  ../../gridnav-mission[-<profile>].json
                        matching planned route, visual_target metadata and optimistic_opened
                        cells (skipped if it no longer matches the run's mission.json)

Poses, distances and headings in the video are the agent's own estimates, not ground truth.
The closing card shows result.json: the server's result for an online run, or the local
simulator's result (labelled as local, scored with the course tiers) for a rehearsal.
``FrameSaver`` is used by ``run_challenge.py`` to persist camera frames asynchronously.

Writes ``<run_dir>/run-video.mp4`` by default (H.264 via ``ffmpeg`` with ``libx264`` when
available, otherwise MPEG-4 Part 2 via OpenCV ``mp4v``) and, with ``--stills``, PNG key
frames alongside the video.
"""
from __future__ import annotations

import argparse
import json
import math
import queue
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CELL = 0.20                 # metres per map cell (cell (r, c) is centred on x = c*CELL, y = r*CELL)
APPROACH = 0.40             # metres: matches records.APPROACH / agent.SERVO_RANGE
W, H = 1280, 720

# BGR palette
BG = (34, 30, 28)
PANEL = (52, 47, 44)
TEXT = (235, 235, 235)
DIM = (170, 170, 170)
FREE = (238, 238, 238)
WALL = (70, 64, 60)
UNKNOWN = (150, 150, 150)
OPENED = (232, 224, 192)        # cells optimistically opened in the mission planner
OPENED_EDGE = (180, 145, 70)
ROUTE = (225, 160, 70)          # planned route (blue)
TRAIL = (40, 140, 255)          # driven path (orange)
GOAL = (80, 190, 60)            # goal estimate (green)
GEO_PRIOR = (195, 175, 95)      # pre-visual geometric target prior
ALERT = (60, 200, 255)          # events / warnings (amber)
FONT = cv2.FONT_HERSHEY_SIMPLEX
BOLD = cv2.FONT_HERSHEY_DUPLEX

ACTION_BITS = [(1, "FORWARD"), (2, "BACKWARD"), (4, "LEFT"), (8, "RIGHT")]
VIEW_LABELS = ("front", "left", "back", "right")


class FrameSaver:
    """Save camera frames as ``<run_dir>/NNNNN.jpg`` on a background daemon thread so the
    control loop only pays for one array copy per kept tick.

    ``every=1`` keeps every step, ``every=5`` matches historical runs, ``every=0`` disables.
    """

    def __init__(self, run_dir: Path | str, every: int = 1) -> None:
        self.run_dir = Path(run_dir)
        self.every = max(0, int(every))
        self.saved = 0
        self.failed = 0
        self._closed = False
        self.q: queue.Queue = queue.Queue()
        self.thread = threading.Thread(target=self._loop, name="frame-saver", daemon=True)
        if self.every:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self.thread.start()

    def put(self, step: int, image) -> None:
        if self._closed or not self.every or image is None or int(step) % self.every:
            return
        self.q.put((int(step), np.array(image, copy=True)))

    def _loop(self) -> None:
        while True:
            item = self.q.get()
            if item is None:
                return
            step, img = item
            try:
                ok = cv2.imwrite(str(self.run_dir / f"{step:05d}.jpg"), img)
                self.saved += int(bool(ok))
                self.failed += int(not ok)
            except Exception:
                self.failed += 1

    def close(self, timeout: float = 120.0) -> None:
        if self._closed:
            return
        self._closed = True
        if self.every and self.thread.is_alive():
            self.q.put(None)
            self.thread.join(timeout)


def action_name(a) -> str:
    if isinstance(a, str):
        return "CHECK-IN" if a.upper().startswith("CHECKIN") else a
    a = int(a)
    if a & 16:
        return "CHECK-IN"
    if a & 32:
        return "QUIT"
    parts = [name for bit, name in ACTION_BITS if a & bit]
    return " + ".join(parts) if parts else "WAIT"


def text(img, s: str, org: tuple[int, int], scale: float = 0.55, color=TEXT, font=FONT, thick: int = 1) -> None:
    cv2.putText(img, s, org, font, scale, color, thick, cv2.LINE_AA)


def text_width(s: str, scale: float = 0.55, font=FONT, thick: int = 1) -> int:
    return cv2.getTextSize(s, font, scale, thick)[0][0]


def fit_scale(s: str, max_w: int, scale: float, min_scale: float = 0.36, font=FONT, thick: int = 1) -> float:
    w = text_width(s, scale, font, thick)
    if w <= max_w or w <= 0:
        return scale
    return max(min_scale, scale * max_w / w)


def truncate_text(s: str, max_w: int, scale: float = 0.44, font=FONT, thick: int = 1) -> str:
    if text_width(s, scale, font, thick) <= max_w:
        return s
    ell = "..."
    lo, hi = 0, len(s)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if text_width(s[:mid] + ell, scale, font, thick) <= max_w:
            lo = mid
        else:
            hi = mid - 1
    return s[:lo] + ell


def _fmt_num(val, spec: str, mult: float = 1.0, default: str = "?") -> str:
    if val is None or isinstance(val, bool):
        return default
    try:
        f = float(val) * mult
    except (TypeError, ValueError):
        return default
    return format(f, spec) if math.isfinite(f) else default


class View:
    """World (metres, y up) to pixel mapping for one rectangle of a canvas."""

    def __init__(self, ox: int, oy: int, scale: float, x0: float, y1: float) -> None:
        self.ox, self.oy, self.s, self.x0, self.y1 = ox, oy, scale, x0, y1

    def px(self, x: float, y: float) -> tuple[int, int]:
        return (int(round(self.ox + (x - self.x0) * self.s)), int(round(self.oy + (self.y1 - y) * self.s)))


def draw_cells(img, occ, known, view: View, x_range=None, y_range=None, opened: set[tuple[int, int]] | None = None):
    n_r, n_c = occ.shape
    for r in range(n_r):
        y = r * CELL
        if y_range and not (y_range[0] - CELL < y < y_range[1] + CELL):
            continue
        for c in range(n_c):
            x = c * CELL
            if x_range and not (x_range[0] - CELL < x < x_range[1] + CELL):
                continue
            is_opened = bool(opened and (r, c) in opened)
            if is_opened:
                col = OPENED
            elif not known[r, c]:
                col = UNKNOWN
            else:
                col = WALL if occ[r, c] > 0.5 else FREE
            p0 = view.px(x - CELL / 2, y + CELL / 2)
            p1 = view.px(x + CELL / 2, y - CELL / 2)
            x1 = max(p0[0], p1[0] - 1)
            y1 = max(p0[1], p1[1] - 1)
            cv2.rectangle(img, p0, (x1, y1), col, -1)
            if is_opened and (x1 - p0[0]) >= 3 and (y1 - p0[1]) >= 3:
                cv2.rectangle(img, p0, (x1, y1), OPENED_EDGE, 1)


def draw_pose(img, view: View, pose, color, radius: int, length: float, outline=(255, 255, 255)) -> None:
    x, y, th = pose
    p = view.px(x, y)
    q = view.px(x + length * math.cos(th), y + length * math.sin(th))
    cv2.line(img, p, q, outline, 4, cv2.LINE_AA)
    cv2.line(img, p, q, color, 2, cv2.LINE_AA)
    cv2.circle(img, p, radius + 2, outline, -1, cv2.LINE_AA)
    cv2.circle(img, p, radius, color, -1, cv2.LINE_AA)


def draw_goal(img, view: View, goal, radius: int, length: float) -> None:
    x, y, th = goal
    p = view.px(x, y)
    q = view.px(x + length * math.cos(th), y + length * math.sin(th))
    cv2.circle(img, p, radius, GOAL, 2, cv2.LINE_AA)
    cv2.line(img, p, q, GOAL, 2, cv2.LINE_AA)


def polyline(img, view: View, pts, color, thick: int) -> None:
    if len(pts) < 2:
        return
    arr = np.array([view.px(x, y) for x, y in pts], np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [arr], False, color, thick, cv2.LINE_AA)


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _mission_path(cache: Path, profile: str | None) -> Path | None:
    if not profile:
        return None
    return cache / ("gridnav-mission.json" if profile == "v1" else f"gridnav-mission-{profile}.json")


def _frame_cadence(steps: list[int]) -> tuple[bool, int]:
    if len(steps) < 2:
        return False, 1
    diffs = np.diff(steps)
    if not np.any(diffs > 1):
        return False, 1
    uniq = set(int(d) for d in diffs)
    if len(uniq) == 1:
        return True, next(iter(uniq))
    med = int(np.median(diffs))
    return True, med if med > 1 else 0


def load_run(run_dir: Path | str, target: Path | str | None = None) -> dict:
    run_dir = Path(run_dir)
    trace_path = run_dir / "gridnav-trace.jsonl"
    if not trace_path.exists():
        raise FileNotFoundError(f"{trace_path}: trace file not found")
    trace = [json.loads(line) for line in trace_path.read_text().splitlines() if line.strip()]
    trace = [r for r in trace if "pose" in r]
    summary = _read_json(run_dir / "run-summary.json") or {}
    mission = _read_json(run_dir / "mission.json") or dict(summary.get("mission") or {})
    session = _read_json(run_dir / "session.json") or {}
    result = _read_json(run_dir / "result.json")
    if result is None and isinstance(summary.get("result"), dict):
        result = summary["result"]
    result_kind = None
    if result is not None:
        result_kind = "server" if ("points" in result and "session_id" in result) else "local"

    cache = run_dir.parent.parent if run_dir.parent.name == "runs" else run_dir.parent
    map_path = cache / "gridnav-map.npz"
    if not map_path.exists():
        raise FileNotFoundError(f"{map_path}: map file not found")
    with np.load(map_path) as z:
        occ = np.asarray(z["occ"], dtype=float)
        known = np.asarray(z["known"], dtype=bool)

    route = None
    optimistic_opened: set[tuple[int, int]] = set()
    visual_target = None
    mfile = _mission_path(cache, mission.get("profile"))
    if mfile and mfile.exists():
        full = json.loads(mfile.read_text())
        fg, mg = full.get("goal"), mission.get("goal")
        same = (
            full.get("plan_ticks") == mission.get("plan_ticks")
            and isinstance(fg, list) and isinstance(mg, list) and len(fg) == 3 and len(mg) == 3
            and np.allclose(fg, mg, atol=1e-6)
        )
        if same:
            if full.get("poses"):
                route = [(float(p[0]), float(p[1])) for p in full["poses"]]
            for rc in full.get("optimistic_opened") or ():
                if len(rc) == 2:
                    r_i, c_i = int(rc[0]), int(rc[1])
                    if 0 <= r_i < occ.shape[0] and 0 <= c_i < occ.shape[1]:
                        optimistic_opened.add((r_i, c_i))
            if isinstance(full.get("visual_target"), dict):
                visual_target = full["visual_target"]
        else:
            print(f"note: {mfile.name} no longer matches this run's mission.json; planned route not drawn")

    challenge = session.get("challenge_id") or summary.get("challenge_id") or mission.get("challenge_id") or ""
    if not challenge and run_dir.parent.name == "runs":
        challenge = cache.name
    session_id = session.get("session_id") or summary.get("session_id") or (result or {}).get("session_id") or ""

    tgt = None
    cands = ([Path(target)] if target else []) + [
        ROOT / "data" / challenge / "target.jpg" if challenge else None,
        cache / "target.jpg",
    ]
    for cand in cands:
        if cand and cand.exists():
            tgt = cv2.imread(str(cand))
            if tgt is not None:
                break

    frames = {int(f.stem): f for f in run_dir.glob("[0-9][0-9][0-9][0-9][0-9].jpg")}
    return dict(
        trace=trace,
        mission=mission,
        session=session,
        session_id=session_id,
        summary=summary,
        result=result,
        result_kind=result_kind,
        occ=occ,
        known=known,
        route=route,
        optimistic_opened=optimistic_opened,
        visual_target=visual_target,
        target=tgt,
        frames=frames,
        challenge=challenge,
    )


class Renderer:
    def __init__(self, run: dict, title: str | None = None) -> None:
        self.run = run
        self.trace = run["trace"]
        self.n_ticks = int(self.trace[-1].get("tick", len(self.trace) - 1))
        occ = run["occ"]
        n_r, n_c = occ.shape
        self.cell_px = max(4, min(574 // n_r, 574 // n_c))
        map_w, map_h = self.cell_px * n_c, self.cell_px * n_r
        mx = 660 + (610 - map_w) // 2
        my = 52 + (574 - map_h) // 2
        self.map_rect = (mx, my, map_w, map_h)
        # x spans [-CELL/2, (n_c-1)*CELL + CELL/2]; y likewise across rows, y up on screen
        self.view = View(mx, my, self.cell_px / CELL, -CELL / 2, (n_r - 1) * CELL + CELL / 2)

        self.base = np.full((H, W, 3), BG, np.uint8)
        cv2.rectangle(self.base, (0, 0), (W, 44), PANEL, -1)
        cv2.rectangle(self.base, (mx - 6, my - 6), (mx + map_w + 5, my + map_h + 5), PANEL, -1)
        draw_cells(self.base, occ, run["known"], self.view, opened=run["optimistic_opened"])
        if run["route"]:
            polyline(self.base, self.view, run["route"], ROUTE, 2)
        self.start_px = self.view.px(self.trace[0]["pose"][0], self.trace[0]["pose"][1])

        ses = run["session_id"]
        mis = run["mission"]
        size_s = f"{n_r}x{n_c}"
        self.title = title or (
            f"Autonomous run  |  challenge {run['challenge'] or '?'} ({size_s})"
            + (f"  |  session {ses}" if ses else "")
            + f"  |  profile {mis.get('profile', '?')}"
        )
        step_reserve = text_width(f"Step {self.n_ticks} / {self.n_ticks}", 0.64, BOLD) + 40
        t_scale = fit_scale(self.title, W - 16 - step_reserve, 0.58, min_scale=0.38, font=BOLD)
        text(self.base, self.title, (16, 29), t_scale, TEXT, BOLD)

        self._draw_target_strip()
        self._draw_legend()

        self.fallback_goal = next(
            (r["goal"] for r in reversed(self.trace) if r.get("goal") is not None),
            mis.get("goal"),
        )
        self.near = next((r["tick"] for r in self.trace if r.get("dg", math.inf) < APPROACH), None)
        self.frame_steps = sorted(run["frames"])
        self.sparse, self.frame_stride = _frame_cadence(self.frame_steps)
        self._cam_cache: tuple[int | None, np.ndarray | None] = (None, None)

        inset_sz = 200
        self.inset_size = inset_sz if (map_w >= inset_sz + 16 and map_h >= inset_sz + 16) else 0
        if self.inset_size and self.fallback_goal is not None:
            gx, gy = self.fallback_goal[0], self.fallback_goal[1]
            corners = [
                (mx + 8, my + 8),
                (mx + map_w - inset_sz - 8, my + 8),
                (mx + 8, my + map_h - inset_sz - 8),
                (mx + map_w - inset_sz - 8, my + map_h - inset_sz - 8),
            ]
            gp = self.view.px(gx, gy)
            self.inset_at = max(corners, key=lambda c: math.hypot(c[0] + inset_sz / 2 - gp[0], c[1] + inset_sz / 2 - gp[1]))
        else:
            self.inset_at = (mx + 8, my + 8)

    def _draw_target_strip(self) -> None:
        tgt = self.run["target"]
        if tgt is None:
            return
        y0 = 568
        max_w, max_h = 640, H - y0 - 28
        scale = min(max_w / tgt.shape[1], max_h / tgt.shape[0])
        sw = max(1, int(round(tgt.shape[1] * scale)))
        sh = max(1, int(round(tgt.shape[0] * scale)))
        strip = cv2.resize(tgt, (sw, sh), interpolation=cv2.INTER_AREA)
        x0 = (640 - sw) // 2
        self.base[y0:y0 + sh, x0:x0 + sw] = strip
        if tgt.shape[1] >= 3 * tgt.shape[0] and sw >= 240:
            qw = sw / 4.0
            for k, lbl in enumerate(VIEW_LABELS):
                lx = x0 + int(round(k * qw))
                if k > 0:
                    cv2.line(self.base, (lx, y0), (lx, y0 + sh - 1), BG, 1)
                tw = text_width(lbl, 0.36)
                cv2.rectangle(self.base, (lx + 2, y0 + 2), (lx + tw + 8, y0 + 16), (0, 0, 0), -1)
                text(self.base, lbl, (lx + 5, y0 + 12), 0.36, TEXT)
        src = "the server" if self.run["session"] else "the simulator"
        cap = f"Goal photos ({src}): front, left, back, right"
        vt = self.run["visual_target"]
        vt_tag = ""
        if vt and vt.get("used"):
            bits = []
            if vt.get("reranked"):
                bits.append("reranked")
            elif vt.get("refined"):
                bits.append("refined")
            if vt.get("vis_inliers") is not None:
                bits.append(f"{int(vt['vis_inliers'])} inl")
            if vt.get("vis_shift_cm") is not None:
                bits.append(f"{_fmt_num(vt['vis_shift_cm'], '.1f')} cm")
            if bits:
                vt_tag = "vis-target: " + ", ".join(bits)
        if vt_tag:
            vw = text_width(vt_tag, 0.42)
            if text_width(cap, 0.46) + vw + 16 > 632:
                cap = f"Goal photos ({src})"
            text(self.base, cap, (6, y0 - 10), 0.46, DIM)
            text(self.base, vt_tag, (636 - vw, y0 - 10), 0.42, GOAL)
        else:
            text(self.base, cap, (6, y0 - 10), 0.48, DIM)

    def _draw_legend(self) -> None:
        mx, my, _, map_h = self.map_rect
        ly = my + map_h + 23
        has_opened = bool(self.run["optimistic_opened"])
        scale = 0.42 if has_opened else 0.45
        gap = 12 if has_opened else 18
        lx = mx
        cv2.line(self.base, (lx, ly - 4), (lx + 22, ly - 4), ROUTE, 3, cv2.LINE_AA)
        text(self.base, "planned route", (lx + 27, ly), scale, DIM)
        lx += 27 + text_width("planned route", scale) + gap
        cv2.line(self.base, (lx, ly - 4), (lx + 22, ly - 4), TRAIL, 3, cv2.LINE_AA)
        trail_lbl = "driven path (est.)" if has_opened else "driven path (estimated)"
        text(self.base, trail_lbl, (lx + 27, ly), scale, DIM)
        lx += 27 + text_width(trail_lbl, scale) + gap
        cv2.circle(self.base, (lx + 7, ly - 4), 6, GOAL, 2, cv2.LINE_AA)
        goal_lbl = "goal est." if has_opened else "goal estimate"
        text(self.base, goal_lbl, (lx + 19, ly), scale, DIM)
        if has_opened:
            lx += 19 + text_width(goal_lbl, scale) + gap
            cv2.rectangle(self.base, (lx, ly - 10), (lx + 12, ly + 2), OPENED, -1)
            cv2.rectangle(self.base, (lx, ly - 10), (lx + 12, ly + 2), OPENED_EDGE, 1)
            text(self.base, "opened gap", (lx + 17, ly), scale, DIM)

    def camera(self, tick: int) -> tuple[int | None, np.ndarray | None]:
        idx = int(np.searchsorted(self.frame_steps, tick, side="right")) - 1
        if idx < 0:
            return None, None
        step = self.frame_steps[idx]
        if self._cam_cache[0] != step:
            img = cv2.imread(str(self.run["frames"][step]))
            img = cv2.resize(img, (640, 480), interpolation=cv2.INTER_LINEAR) if img is not None else None
            self._cam_cache = (step, img)
        return self._cam_cache

    def _cam_label(self, step: int, tick: int) -> str:
        if not self.sparse:
            return f"Robot camera, step {step}"
        if self.frame_stride == 5:
            return f"Robot camera, step {step}  (saved every 5th step)"
        if self.frame_stride > 1:
            return f"Robot camera, step {step}  (saved every {self.frame_stride} steps)"
        return f"Robot camera, step {step}" + ("  (held)" if step != tick else "")

    def phase(self, i: int) -> tuple[str, tuple[int, int, int]]:
        r = self.trace[i]
        if action_name(r.get("action", 0)) == "CHECK-IN":
            return "Check-in: agent declares arrival", ALERT
        if "wall_backup" in r:
            return "Recovery: backing away from wall", ALERT
        recent = self.trace[max(0, i - 12): i + 1]
        if any("tour" in x or "tour_begin" in x for x in recent):
            return "Goal search: visiting shifted goal hypotheses", ALERT
        if "confirming" in r:
            return "Final approach: confirming arrival with goal photos", ALERT
        if self.near is not None and r["tick"] >= self.near:
            if "direct" in r:
                suffix = " (relaxed)" if r.get("relaxed") else ""
                return f"Final approach: matching camera to goal photos{suffix}", GOAL
            return "Final approach (within 0.4 m of the goal)", GOAL
        return "Following the planned route", TEXT

    def events(self, i: int) -> list[str]:
        out = []
        for x in self.trace[max(0, i - 15): i + 1]:
            t = x.get("tick", "?")
            if "replan" in x:
                out.append(("route repaired" if x.get("repair") else "replanned") + f" at step {t}")
            if x.get("loc", {}).get("rejected"):
                out.append(f"localisation rejected at step {t}")
            if "wall_backup" in x:
                out.append(f"wall backup #{x['wall_backup']} at step {t}")
            if x.get("fallback"):
                out.append(f"fallback turn at step {t}")
            if "search_meas" in x:
                out.append(f"goal photo matched at step {t}")
        return out[-2:]

    def _draw_start_marker(self, img) -> None:
        mx, my, map_w, map_h = self.map_rect
        sx, sy = self.start_px
        cv2.rectangle(img, (sx - 7, sy - 7), (sx + 7, sy + 7), (255, 255, 255), -1)
        cv2.rectangle(img, (sx - 5, sy - 5), (sx + 5, sy + 5), (90, 90, 90), -1)
        lw = text_width("start", 0.45)
        bx0 = min(max(sx + 10, mx + 4), mx + map_w - lw - 8)
        by0 = min(max(sy - 26, my + 4), my + map_h - 22)
        cv2.rectangle(img, (bx0, by0), (bx0 + lw + 4, by0 + 18), (255, 255, 255), -1)
        text(img, "start", (bx0 + 2, by0 + 14), 0.45, (60, 60, 60))

    def inset(self, canvas, i: int, trail, goal) -> None:
        if not self.inset_size or goal is None:
            return
        r = self.trace[i]
        gx, gy, gth = goal
        half = 0.5
        size = self.inset_size
        sub = np.full((size, size, 3), FREE, np.uint8)
        v = View(0, 0, size / (2 * half), gx - half, gy + half)
        draw_cells(
            sub, self.run["occ"], self.run["known"], v,
            (gx - half, gx + half), (gy - half, gy + half),
            opened=self.run["optimistic_opened"],
        )
        cv2.circle(sub, v.px(gx, gy), int(APPROACH * v.s), (195, 195, 195), 1, cv2.LINE_AA)
        vt = self.run["visual_target"]
        if vt and vt.get("used") and isinstance(vt.get("geo_pose"), list) and len(vt["geo_pose"]) >= 2:
            px_g, py_g = float(vt["geo_pose"][0]), float(vt["geo_pose"][1])
            if math.hypot(px_g - gx, py_g - gy) >= 0.02:
                gp = v.px(px_g, py_g)
                cv2.line(sub, (gp[0] - 5, gp[1]), (gp[0] + 5, gp[1]), GEO_PRIOR, 1, cv2.LINE_AA)
                cv2.line(sub, (gp[0], gp[1] - 5), (gp[0], gp[1] + 5), GEO_PRIOR, 1, cv2.LINE_AA)
        if self.run["route"]:
            polyline(sub, v, self.run["route"], ROUTE, 2)
        polyline(sub, v, trail, TRAIL, 2)
        draw_goal(sub, v, (gx, gy, gth), 9, 0.12)
        draw_pose(sub, v, r["pose"], TRAIL, 5, 0.10)
        x0, y0 = self.inset_at
        canvas[y0:y0 + size, x0:x0 + size] = sub
        cv2.rectangle(canvas, (x0 - 1, y0 - 1), (x0 + size, y0 + size), PANEL, 2)
        cv2.rectangle(canvas, (x0, y0 + size - 20), (x0 + size - 1, y0 + size - 1), PANEL, -1)
        text(canvas, "zoom: 1 m x 1 m around goal", (x0 + 6, y0 + size - 6), 0.39, TEXT)

    def frame(self, i: int) -> np.ndarray:
        r = self.trace[i]
        img = self.base.copy()
        tick = int(r.get("tick", i))

        step, cam = self.camera(tick)
        if cam is not None:
            img[52:532, 0:640] = cam
            lab = self._cam_label(step, tick)
            cv2.rectangle(img, (0, 52), (min(640, text_width(lab, 0.48) + 16), 76), (0, 0, 0), -1)
            text(img, lab, (8, 69), 0.48, TEXT)
        else:
            cv2.rectangle(img, (0, 52), (639, 531), (24, 21, 20), -1)
            text(img, "no camera frame saved", (215, 290), 0.68, DIM)

        # status band over the bottom of the camera view + thin progress bar
        band = img[468:532, 0:640].astype(np.float32)
        img[468:532, 0:640] = (band * 0.34).astype(np.uint8)
        prog_w = int(round(640 * i / max(1, len(self.trace) - 1)))
        cv2.rectangle(img, (0, 466), (639, 468), PANEL, -1)
        if prog_w > 0:
            cv2.rectangle(img, (0, 466), (prog_w, 468), TRAIL, -1)

        ph, pcol = self.phase(i)
        ph_scale = fit_scale(ph, 620, 0.58, min_scale=0.40, font=BOLD)
        text(img, ph, (10, 493), ph_scale, pcol, BOLD)
        act_str = f"Action: {action_name(r.get('action', 0))}"
        tag = " [cross-track]" if r.get("ct_steer") else (" [MPC]" if r.get("mpc") else (" [fallback]" if r.get("fallback") else ""))
        text(img, act_str, (10, 520), 0.54, TEXT)
        if tag:
            text(img, tag, (10 + text_width(act_str, 0.54), 520), 0.46, DIM)

        sc = f"Step {tick} / {self.n_ticks}"
        text(img, sc, (W - 16 - text_width(sc, 0.64, BOLD), 30), 0.64, TEXT, BOLD)

        trail = [(x["pose"][0], x["pose"][1]) for x in self.trace[: i + 1]]
        polyline(img, self.view, trail, TRAIL, 2)
        self._draw_start_marker(img)
        goal = r.get("goal") or self.fallback_goal
        if goal is not None:
            draw_goal(img, self.view, goal, max(6, int(self.cell_px * 0.6)), 0.25)
        draw_pose(img, self.view, r["pose"], TRAIL, max(4, int(self.cell_px * 0.35)), 0.22)
        if r.get("dg", math.inf) < 0.8 or (self.near is not None and tick >= self.near):
            self.inset(img, i, trail, goal)

        mx, my, _, map_h = self.map_rect
        y = my + map_h + 49
        dg, dyaw = r.get("dg"), r.get("dyaw")
        if dg is not None:
            ds = f"{100 * dg:.1f} cm" if dg < 1.0 else f"{dg:.2f} m"
            hs = f"    heading vs goal: {abs(math.degrees(dyaw)):.1f} deg" if (dg < 0.8 and dyaw is not None) else ""
            text(img, f"Distance to goal (agent's estimate): {ds}{hs}", (mx, y), 0.49, TEXT)
        elif "wall_backup" in r:
            text(img, f"Distance to goal (agent's estimate): -- (wall backup #{r['wall_backup']})", (mx, y), 0.49, ALERT)

        loc = r.get("loc") or {}
        if "direct" in r:
            d = r["direct"]
            inl = f" ({int(d[3])} inliers)" if len(d) >= 4 else ""
            ls = f"Photo match: {100 * math.hypot(d[0], d[1]):.1f} cm, {abs(math.degrees(d[2])):.1f} deg{inl}"
        elif loc.get("skipped"):
            ls = "Localisation: skipped (initial frame)" if tick == 0 else "Localisation: not run on this step"
        elif loc.get("rejected"):
            ls = "Localisation: update rejected (kept motion estimate)"
        elif "n" in loc:
            ls = f"Localisation: {loc['n']} wall points, fit error {_fmt_num(loc.get('rms'), '.2f', default='0.00')}"
        else:
            ls = ""
        if ls:
            text(img, truncate_text(ls, W - mx - 12, 0.48), (mx, y + 23), 0.48, DIM)

        ev = self.events(i)
        if ev:
            text(img, truncate_text("  |  ".join(ev), 636, 0.44), (8, 711), 0.44, ALERT)
        return img

    def end_card(self, img: np.ndarray) -> np.ndarray:
        res, kind = self.run["result"], self.run["result_kind"]
        if not res:
            return img
        out = img.copy()
        x0, y0, x1, y1 = 140, 226, 1140, 474
        roi = out[y0:y1, x0:x1].astype(np.float32)
        out[y0:y1, x0:x1] = (roi * 0.14 + np.array(PANEL, np.float32) * 0.86).astype(np.uint8)
        cv2.rectangle(out, (x0, y0), (x1, y1), TRAIL, 2)

        if kind == "server" and "points" in res:
            aw = res.get("awarded") or {}
            arr = res.get("arrival") or {}
            think = res.get("think") or {}
            tier = f"  ({res['goal_tier']})" if res.get("goal_tier") else ""
            head = f"Server result: {_fmt_num(res.get('points'), '.1f')} / {_fmt_num(res.get('max_points', 10), '.0f')}{tier}"
            plan_t = self.run["mission"].get("plan_ticks")
            plan_s = f" (plan {plan_t})" if plan_t is not None else ""
            think_s = _fmt_num(think.get("total_ms"), ".2f", mult=0.001, default="?")
            mean_s = _fmt_num(think.get("mean_ms"), ".1f", default=None)
            think_note = f"think time {think_s} s" + (f" (mean {mean_s} ms)" if mean_s is not None else "")
            lines = [
                f"Distance to goal: {_fmt_num(arr.get('distance_m'), '.2f', mult=100.0)} cm   ({_fmt_num(aw.get('Distance'), '.0f')} / 3 points)",
                f"Heading error: {_fmt_num(arr.get('heading_deg'), '.2f')} deg   ({_fmt_num(aw.get('Heading'), '.0f')} / 3 points)",
                f"SPL: {_fmt_num(res.get('spl'), '.3f')}   ({_fmt_num(aw.get('SPL'), '.0f')} / 4 points)    steps: {res.get('nav_steps', '?')}{plan_s}",
                f"session {res.get('session_id', self.run['session_id'])}   |   {think_note}",
            ]
        else:
            d, h, spl = res.get("distance_m"), res.get("heading_deg"), res.get("spl")
            if d is None or h is None:
                head = "Local simulator run (not a server score)"
                lines = [f"status: {res.get('status', '?')}"]
            else:
                d_f, h_f = float(d), abs(float(h))
                spl_f = float(spl) if spl is not None else 0.0
                pd = 0 if d_f > 0.2 or h_f > 20 else 3 if d_f <= 0.1 else 2 if d_f <= 0.15 else 1
                ph = 0 if d_f > 0.2 or h_f > 20 else 3 if h_f <= 10 else 2 if h_f <= 15 else 1
                ps = 0 if d_f > 0.2 or h_f > 20 else (
                    4 if spl_f >= 0.95 else 3 if spl_f >= 0.85 else 2 if spl_f >= 0.75 else 1 if spl_f >= 0.5 else 0
                )
                head = f"Local simulator: {pd + ph + ps} / 10 by course tiers (not a server score)"
                lines = [
                    f"Distance to goal (simulator truth): {100 * d_f:.2f} cm   ({pd} / 3)",
                    f"Heading error (simulator truth): {h_f:.2f} deg   ({ph} / 3)",
                    f"SPL: {_fmt_num(spl, '.3f')}   ({ps} / 4)    steps: {res.get('ticks', '?')}, reference {res.get('oracle', '?')}",
                    f"seed {res.get('seed', '?')}   |   profile {res.get('profile', self.run['mission'].get('profile', '?'))}",
                ]

        max_w = x1 - x0 - 60
        h_scale = fit_scale(head, max_w, 0.95, min_scale=0.55, font=BOLD, thick=2)
        text(out, head, (x0 + 30, y0 + 54), h_scale, TEXT, BOLD, 2)
        for k, s in enumerate(lines):
            l_scale = fit_scale(s, max_w, 0.63 if k < 3 else 0.56, min_scale=0.40)
            text(out, s, (x0 + 30, y0 + 106 + 35 * k), l_scale, TEXT if k < 3 else DIM)
        return out


def _find_ffmpeg_h264() -> str | None:
    cands = [shutil.which("ffmpeg"), str(Path(sys.executable).with_name("ffmpeg"))]
    for cand in cands:
        if not cand or not Path(cand).is_file():
            continue
        try:
            proc = subprocess.run(
                [cand, "-hide_banner", "-encoders"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=5, check=False,
            )
        except OSError:
            continue
        if proc.returncode == 0 and "libx264" in proc.stdout:
            return cand
    return None


class Writer:
    """Write 1280x720 BGR24 frames to an MP4 using ffmpeg libx264 when available, else OpenCV mp4v."""

    def __init__(self, path: Path, fps: int) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.ff = _find_ffmpeg_h264()
        self.proc: subprocess.Popen | None = None
        self.vw: cv2.VideoWriter | None = None
        if self.ff:
            self.proc = subprocess.Popen(
                [
                    self.ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                    "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(self.path),
                ],
                stdin=subprocess.PIPE,
            )
            self.codec = "H.264 (ffmpeg libx264)"
        else:
            self.vw = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
            if not self.vw.isOpened():
                raise RuntimeError(f"OpenCV could not open MP4 writer for {self.path}")
            self.codec = "MPEG-4 Part 2 (OpenCV mp4v; no ffmpeg+libx264 found)"

    def write(self, img: np.ndarray) -> None:
        if self.proc is not None:
            assert self.proc.stdin is not None
            self.proc.stdin.write(img.tobytes())
        elif self.vw is not None:
            self.vw.write(img)

    def close(self) -> None:
        if self.proc is not None:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
            rc = self.proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg exited with code {rc} writing {self.path}")
        elif self.vw is not None:
            self.vw.release()
        if not self.path.exists() or self.path.stat().st_size == 0:
            raise RuntimeError(f"output video is empty or missing: {self.path}")


def render(
    run_dir: Path | str,
    out: Path | str | None = None,
    fps: int = 20,
    hold_start: float = 1.5,
    hold_end: float = 4.0,
    stills: bool = False,
    target: Path | str | None = None,
    title: str | None = None,
) -> Path:
    """Render ``run_dir`` into an MP4 (default ``<run_dir>/run-video.mp4``) and return its path."""
    run_dir = Path(run_dir)
    fps = max(1, int(fps))
    run = load_run(run_dir, target)
    if not run["trace"]:
        raise ValueError(f"{run_dir}: empty trace")
    rd = Renderer(run, title)
    out_path = Path(out) if out is not None else run_dir / "run-video.mp4"
    start_reps = max(1, int(round(max(0.0, hold_start) * fps)))
    end_reps = max(0, int(round(max(0.0, hold_end) * fps)))
    n = len(rd.trace)
    keys = {0: "start", n // 2: "midway", n - 1: "checkin"}
    if rd.near is not None:
        keys.setdefault(next(i for i, r in enumerate(rd.trace) if r["tick"] >= rd.near), "approach")

    w = Writer(out_path, fps)
    last = None
    try:
        for i in range(n):
            img = rd.frame(i)
            reps = start_reps if i == 0 else 1
            for _ in range(reps):
                w.write(img)
            if stills and i in keys:
                cv2.imwrite(str(out_path.with_name(f"run-still-{keys[i]}.png")), img)
            last = img
        end = rd.end_card(last)
        for _ in range(end_reps):
            w.write(end)
        if stills and run["result"]:
            cv2.imwrite(str(out_path.with_name("run-still-result.png")), end)
    except Exception:
        if w.proc is not None and w.proc.poll() is None:
            w.proc.kill()
            w.proc.wait()
        elif w.vw is not None:
            w.vw.release()
        raise
    w.close()

    total_frames = (n - 1) + start_reps + end_reps
    secs = total_frames / fps
    if rd.sparse:
        cadence = f" (every {rd.frame_stride} steps)" if rd.frame_stride > 1 else " (sparse)"
    else:
        cadence = ""
    print(
        f"wrote {out_path} ({n} steps, {secs:.1f} s at {fps} fps, {w.codec}); "
        f"camera frames: {len(run['frames'])}{cadence}"
    )
    return out_path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="default: <run_dir>/run-video.mp4")
    ap.add_argument("--fps", type=int, default=20, help="video frames per second; one frame per step")
    ap.add_argument("--hold-start", type=float, default=1.5)
    ap.add_argument("--hold-end", type=float, default=4.0)
    ap.add_argument("--stills", action="store_true", help="also write PNG key frames next to the video")
    ap.add_argument("--target", type=Path, default=None, help="goal photo strip (default: data/<challenge>/target.jpg)")
    ap.add_argument("--title", default=None)
    a = ap.parse_args(argv)
    try:
        render(a.run_dir, a.out, a.fps, a.hold_start, a.hold_end, a.stills, a.target, a.title)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc
    return 0


if __name__ == "__main__":
    sys.exit(main())
