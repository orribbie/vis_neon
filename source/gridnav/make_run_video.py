"""Render a run folder into an MP4 for the report: camera, goal photos, top-down map, status.

    python source/gridnav/make_run_video.py cache/<challenge>/runs/<run>
    python source/gridnav/make_run_video.py <run_dir> --fps 20 --stills

Everything is read from the run folder and its cache; nothing is sent anywhere.

  gridnav-trace.jsonl   per-step estimated pose, goal estimate and action (agent.finish)
  NNNNN.jpg             camera frames saved during the run. Runs before 2026-12-09 saved
                        every 5th step; the latest saved frame is held in between.
  mission.json, session.json, result.json   mission, challenge id, server result
  ../../gridnav-map.npz                     the map the run used
  ../../gridnav-mission-<profile>.json      the planned route (skipped if it no longer
                                            matches the run's mission.json)

Poses, distances and headings in the video are the agent's own estimates, not ground truth.
The closing card shows result.json: the server's result for an online run, or the local
simulator's result (labelled as local, scored with the course tiers) for a rehearsal.
``FrameSaver`` is what the run scripts use to save the camera frames.

Writes ``run-video.mp4`` (H.264 when an ``ffmpeg`` binary is on PATH, else MPEG-4 Part 2 via
OpenCV) and, with ``--stills``, four PNG key frames for slides.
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
APPROACH = 0.40             # metres: records.py / agent SERVO_RANGE, start of the final approach
W, H = 1280, 720

BG = (34, 30, 28)
PANEL = (52, 47, 44)
TEXT = (235, 235, 235)
DIM = (165, 165, 165)
FREE = (238, 238, 238)
WALL = (70, 64, 60)
UNKNOWN = (150, 150, 150)
ROUTE = (225, 160, 70)      # planned route (blue)
TRAIL = (40, 140, 255)      # driven path (orange)
GOAL = (80, 190, 60)        # goal estimate (green)
ALERT = (60, 200, 255)      # events (amber)
FONT = cv2.FONT_HERSHEY_SIMPLEX
BOLD = cv2.FONT_HERSHEY_DUPLEX

ACTION_BITS = [(1, "FORWARD"), (2, "BACKWARD"), (4, "LEFT"), (8, "RIGHT")]


class FrameSaver:
    """Save camera frames as <run_dir>/NNNNN.jpg on a background thread, so the control loop
    only pays for one array copy per step. every=1 keeps every step, 5 matches runs before
    2026-12-09, 0 saves nothing."""

    def __init__(self, run_dir: Path, every: int = 1):
        self.run_dir, self.every = Path(run_dir), max(0, int(every))
        self.saved, self.failed = 0, 0
        self.q: queue.Queue = queue.Queue()
        self.thread = threading.Thread(target=self._loop, name="frame-saver", daemon=True)
        if self.every:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self.thread.start()

    def put(self, step: int, image) -> None:
        if not self.every or image is None or int(step) % self.every:
            return
        self.q.put((int(step), np.array(image, copy=True)))

    def _loop(self):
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
        if self.every and self.thread.is_alive():
            self.q.put(None)
            self.thread.join(timeout)


def action_name(a) -> str:
    if isinstance(a, str):
        return "CHECK-IN" if a.upper().startswith("CHECKIN") else a
    a = int(a)
    if a & 16:
        return "CHECK-IN"
    parts = [n for b, n in ACTION_BITS if a & b]
    return " + ".join(parts) if parts else "WAIT"


def text(img, s, org, scale=0.55, color=TEXT, font=FONT, thick=1):
    cv2.putText(img, s, org, font, scale, color, thick, cv2.LINE_AA)


def text_width(s, scale=0.55, font=FONT, thick=1) -> int:
    return cv2.getTextSize(s, font, scale, thick)[0][0]


class View:
    """World (metres, y up) to pixel mapping for one rectangle of a canvas."""

    def __init__(self, ox, oy, scale, x0, y1):
        self.ox, self.oy, self.s, self.x0, self.y1 = ox, oy, scale, x0, y1

    def px(self, x, y):
        return (int(round(self.ox + (x - self.x0) * self.s)), int(round(self.oy + (self.y1 - y) * self.s)))


def draw_cells(img, occ, known, view, x_range=None, y_range=None):
    n_r, n_c = occ.shape
    for r in range(n_r):
        for c in range(n_c):
            x, y = c * CELL, r * CELL
            if x_range and not (x_range[0] - CELL < x < x_range[1] + CELL):
                continue
            if y_range and not (y_range[0] - CELL < y < y_range[1] + CELL):
                continue
            col = UNKNOWN if not known[r, c] else (WALL if occ[r, c] > 0.5 else FREE)
            p0 = view.px(x - CELL / 2, y + CELL / 2)
            p1 = view.px(x + CELL / 2, y - CELL / 2)
            cv2.rectangle(img, p0, (p1[0] - 1, p1[1] - 1), col, -1)


def draw_pose(img, view, pose, color, radius, length, outline=(255, 255, 255)):
    x, y, th = pose
    p = view.px(x, y)
    q = view.px(x + length * math.cos(th), y + length * math.sin(th))
    cv2.line(img, p, q, outline, 4, cv2.LINE_AA)
    cv2.line(img, p, q, color, 2, cv2.LINE_AA)
    cv2.circle(img, p, radius + 2, outline, -1, cv2.LINE_AA)
    cv2.circle(img, p, radius, color, -1, cv2.LINE_AA)


def draw_goal(img, view, goal, radius, length):
    x, y, th = goal
    p = view.px(x, y)
    q = view.px(x + length * math.cos(th), y + length * math.sin(th))
    cv2.circle(img, p, radius, GOAL, 2, cv2.LINE_AA)
    cv2.line(img, p, q, GOAL, 2, cv2.LINE_AA)


def polyline(img, view, pts, color, thick):
    if len(pts) < 2:
        return
    arr = np.array([view.px(x, y) for x, y in pts], np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [arr], False, color, thick, cv2.LINE_AA)


def load_run(run_dir: Path, target: Path | None):
    trace = [json.loads(line) for line in (run_dir / "gridnav-trace.jsonl").read_text().splitlines() if line.strip()]
    trace = [r for r in trace if "pose" in r]
    mission = json.loads((run_dir / "mission.json").read_text()) if (run_dir / "mission.json").exists() else {}
    session = json.loads((run_dir / "session.json").read_text()) if (run_dir / "session.json").exists() else {}
    result, result_kind = None, None
    if (run_dir / "result.json").exists():
        result = json.loads((run_dir / "result.json").read_text())
        result_kind = "server" if ("points" in result and "session_id" in result) else "local"
    cache = run_dir.parent.parent if run_dir.parent.name == "runs" else run_dir.parent
    z = np.load(cache / "gridnav-map.npz")
    occ, known = np.asarray(z["occ"], float), np.asarray(z["known"], bool)
    route = None
    prof = mission.get("profile")
    mfile = cache / f"gridnav-mission-{prof}.json" if prof else None
    if mfile and mfile.exists():
        full = json.loads(mfile.read_text())
        same = (full.get("plan_ticks") == mission.get("plan_ticks")
                and np.allclose(full.get("goal", [0, 0, 0]), mission.get("goal", [1, 1, 1]), atol=1e-6))
        if same and full.get("poses"):
            route = [(p[0], p[1]) for p in full["poses"]]
        elif not same:
            print(f"note: {mfile.name} no longer matches this run's mission.json; planned route not drawn")
    challenge = session.get("challenge_id") or mission.get("challenge_id") or ""
    tgt = None
    for cand in ([target] if target else []) + [ROOT / "data" / challenge / "target.jpg", cache / "target.jpg"]:
        if cand and Path(cand).exists():
            tgt = cv2.imread(str(cand))
            if tgt is not None:
                break
    frames = {}
    for f in run_dir.glob("[0-9][0-9][0-9][0-9][0-9].jpg"):
        frames[int(f.stem)] = f
    return dict(trace=trace, mission=mission, session=session, result=result, result_kind=result_kind,
                occ=occ, known=known, route=route, target=tgt, frames=frames, challenge=challenge)


class Renderer:
    def __init__(self, run: dict, title: str | None):
        self.run = run
        self.trace = run["trace"]
        self.n_ticks = self.trace[-1]["tick"]
        occ = run["occ"]
        n = max(occ.shape)
        self.cell_px = max(4, 574 // n)
        size = self.cell_px * n
        self.map_rect = (660 + (610 - size) // 2, 52, size, size)
        mx, my, _, _ = self.map_rect
        # x spans [-CELL/2, (n-1)*CELL + CELL/2]; y likewise (rows), y up on screen
        self.view = View(mx, my, self.cell_px / CELL, -CELL / 2, (occ.shape[0] - 1) * CELL + CELL / 2)
        self.base = np.full((H, W, 3), BG, np.uint8)
        cv2.rectangle(self.base, (0, 0), (W, 44), PANEL, -1)
        cv2.rectangle(self.base, (mx - 6, my - 6), (mx + size + 5, my + size + 5), PANEL, -1)
        draw_cells(self.base, occ, run["known"], self.view)
        if run["route"]:
            polyline(self.base, self.view, run["route"], ROUTE, 2)
        self.start_px = self.view.px(*self.trace[0]["pose"][:2])
        ses = run["session"].get("session_id") or ""
        mis = run["mission"]
        size_s = f"{occ.shape[0]}x{occ.shape[1]}"
        self.title = title or (f"Autonomous run  |  challenge {run['challenge'] or '?'} ({size_s})"
                               + (f"  |  session {ses}" if ses else "") + f"  |  profile {mis.get('profile', '?')}")
        text(self.base, self.title, (16, 29), 0.6, TEXT, BOLD)
        # goal photos strip
        tgt = run["target"]
        if tgt is not None:
            strip = cv2.resize(tgt, (640, int(round(640 * tgt.shape[0] / tgt.shape[1]))), interpolation=cv2.INTER_AREA)
            y0 = 572
            self.base[y0:y0 + strip.shape[0], 0:640] = strip[: H - y0]
            src = "the server" if run["session"] else "the simulator"
            text(self.base, f"Goal photos given by {src}: front, left, back, right", (4, y0 - 10), 0.5, DIM)
        # legend under the map
        ly = my + size + 24
        lx = mx
        cv2.line(self.base, (lx, ly - 4), (lx + 24, ly - 4), ROUTE, 3, cv2.LINE_AA)
        text(self.base, "planned route", (lx + 30, ly), 0.45, DIM)
        lx += 30 + text_width("planned route", 0.45) + 18
        cv2.line(self.base, (lx, ly - 4), (lx + 24, ly - 4), TRAIL, 3, cv2.LINE_AA)
        text(self.base, "driven path (estimated)", (lx + 30, ly), 0.45, DIM)
        lx += 30 + text_width("driven path (estimated)", 0.45) + 18
        cv2.circle(self.base, (lx + 8, ly - 4), 7, GOAL, 2, cv2.LINE_AA)
        text(self.base, "goal estimate", (lx + 22, ly), 0.45, DIM)
        # first step where the agent is within the approach radius (as records.py counts it)
        self.near = next((r["tick"] for r in self.trace if r.get("dg", math.inf) < APPROACH), None)
        steps = sorted(run["frames"])
        self.frame_steps = steps
        self.sparse = len(steps) > 1 and (steps[1] - steps[0]) > 1
        self._cam_cache = (None, None)
        gx, gy, _ = self.trace[-1].get("goal", mis.get("goal", [0, 0, 0]))
        corners = [(mx + 8, my + 8), (mx + size - 208, my + 8), (mx + 8, my + size - 208), (mx + size - 208, my + size - 208)]
        gp = self.view.px(gx, gy)
        self.inset_at = max(corners, key=lambda c: math.hypot(c[0] + 100 - gp[0], c[1] + 100 - gp[1]))

    def camera(self, tick):
        idx = np.searchsorted(self.frame_steps, tick, side="right") - 1
        if idx < 0:
            return None, None
        step = self.frame_steps[idx]
        if self._cam_cache[0] != step:
            img = cv2.imread(str(self.run["frames"][step]))
            img = cv2.resize(img, (640, 480), interpolation=cv2.INTER_LINEAR) if img is not None else None
            self._cam_cache = (step, img)
        return self._cam_cache

    def phase(self, i):
        r = self.trace[i]
        if action_name(r.get("action", 0)) == "CHECK-IN":
            return "Check-in: the agent declares it has arrived", ALERT
        recent = self.trace[max(0, i - 12): i + 1]
        if any("tour" in x or "tour_begin" in x for x in recent) or "tour" in r:
            return "Goal search: visiting grid-shifted goal hypotheses", ALERT
        if self.near is not None and r["tick"] >= self.near:
            if "direct" in r:
                return "Final approach: matching the camera to the goal photos", GOAL
            return "Final approach (within 0.4 m of the goal)", GOAL
        return "Following the planned route", TEXT

    def events(self, i):
        out = []
        for x in self.trace[max(0, i - 15): i + 1]:
            if "replan" in x:
                out.append(("route repaired" if x.get("repair") else "replanned") + f" at step {x['tick']}")
            if x.get("loc", {}).get("rejected"):
                out.append(f"localisation update rejected at step {x['tick']}")
            if "search_meas" in x:
                out.append(f"goal photo matched at step {x['tick']}")
        return out[-2:]

    def inset(self, canvas, i, trail):
        r = self.trace[i]
        gx, gy, gth = r.get("goal", self.trace[-1]["goal"])
        half = 0.5
        size = 200
        sub = np.full((size, size, 3), FREE, np.uint8)
        v = View(0, 0, size / (2 * half), gx - half, gy + half)
        draw_cells(sub, self.run["occ"], self.run["known"], v, (gx - half, gx + half), (gy - half, gy + half))
        cv2.circle(sub, v.px(gx, gy), int(APPROACH * v.s), (200, 200, 200), 1, cv2.LINE_AA)
        if self.run["route"]:
            polyline(sub, v, self.run["route"], ROUTE, 2)
        polyline(sub, v, trail, TRAIL, 2)
        draw_goal(sub, v, (gx, gy, gth), 9, 0.12)
        draw_pose(sub, v, r["pose"], TRAIL, 5, 0.10)
        x0, y0 = self.inset_at
        canvas[y0:y0 + size, x0:x0 + size] = sub
        cv2.rectangle(canvas, (x0 - 1, y0 - 1), (x0 + size, y0 + size), PANEL, 2)
        cv2.rectangle(canvas, (x0, y0 + size - 20), (x0 + size - 1, y0 + size - 1), PANEL, -1)
        text(canvas, "zoom: 1 m x 1 m around the goal", (x0 + 6, y0 + size - 6), 0.4, TEXT)

    def frame(self, i):
        r = self.trace[i]
        img = self.base.copy()
        tick = r["tick"]
        # camera
        step, cam = self.camera(tick)
        if cam is not None:
            img[52:532, 0:640] = cam
            lab = f"Robot camera, step {step}" + ("  (saved every 5th step in this run)" if self.sparse else "")
            cv2.rectangle(img, (0, 52), (text_width(lab, 0.5) + 16, 76), (0, 0, 0), -1)
            text(img, lab, (8, 69), 0.5, TEXT)
        else:
            text(img, "no camera frame saved", (220, 290), 0.7, DIM)
        # status band over the bottom of the camera image
        band = img[468:532, 0:640].astype(np.float32)
        img[468:532, 0:640] = (band * 0.35).astype(np.uint8)
        ph, pcol = self.phase(i)
        text(img, ph, (10, 492), 0.6, pcol, BOLD)
        text(img, f"Action: {action_name(r.get('action', 0))}", (10, 520), 0.55, TEXT)
        # step counter
        sc = f"Step {tick} / {self.n_ticks}"
        text(img, sc, (W - 16 - text_width(sc, 0.65, BOLD), 30), 0.65, TEXT, BOLD)
        # map: trail, goal, robot
        trail = [(x["pose"][0], x["pose"][1]) for x in self.trace[: i + 1]]
        polyline(img, self.view, trail, TRAIL, 2)
        sx, sy = self.start_px
        cv2.rectangle(img, (sx - 7, sy - 7), (sx + 7, sy + 7), (255, 255, 255), -1)
        cv2.rectangle(img, (sx - 5, sy - 5), (sx + 5, sy + 5), (90, 90, 90), -1)
        cv2.rectangle(img, (sx + 10, sy - 26), (sx + 14 + text_width("start", 0.45), sy - 8), (255, 255, 255), -1)
        text(img, "start", (sx + 12, sy - 12), 0.45, (60, 60, 60))
        goal = r.get("goal", self.run["mission"].get("goal"))
        if goal:
            draw_goal(img, self.view, goal, max(6, int(self.cell_px * 0.6)), 0.25)
        draw_pose(img, self.view, r["pose"], TRAIL, max(4, int(self.cell_px * 0.35)), 0.22)
        if r.get("dg", math.inf) < 0.8 or (self.near is not None and tick >= self.near):
            self.inset(img, i, trail)
        # numbers under the legend
        mx, my, _, size = self.map_rect
        y = my + size + 50
        dg, dyaw = r.get("dg"), r.get("dyaw")
        if dg is not None:
            ds = f"{100 * dg:.1f} cm" if dg < 1.0 else f"{dg:.2f} m"
            hs = f"    heading vs goal: {abs(math.degrees(dyaw or 0)):.1f} deg" if dg < 0.8 else ""
            text(img, f"Distance to goal (agent's estimate): {ds}{hs}", (mx, y), 0.5, TEXT)
        loc = r.get("loc", {})
        if loc.get("skipped"):
            ls = "Localisation: not run on this step"
        elif loc.get("rejected"):
            ls = "Localisation: update rejected (kept the motion estimate)"
        elif "n" in loc:
            ls = f"Localisation: {loc['n']} wall points, fit error {loc.get('rms', 0):.2f}"
        else:
            ls = ""
        if "direct" in r:
            d = r["direct"]
            ls = f"Photo match: {100 * math.hypot(d[0], d[1]):.1f} cm, {abs(math.degrees(d[2])):.1f} deg from the goal photo"
        text(img, ls, (mx, y + 24), 0.5, DIM)
        ev = self.events(i)
        if ev:
            text(img, "  |  ".join(ev), (16, 712), 0.45, ALERT)
        return img

    def end_card(self, img):
        res, kind = self.run["result"], self.run["result_kind"]
        if not res:
            return img
        out = img.copy()
        x0, y0, x1, y1 = 140, 230, 1140, 470
        roi = out[y0:y1, x0:x1].astype(np.float32)
        out[y0:y1, x0:x1] = (roi * 0.15 + np.array(PANEL, np.float32) * 0.85).astype(np.uint8)
        cv2.rectangle(out, (x0, y0), (x1, y1), TRAIL, 2)
        if kind == "server" and "points" in res:
            aw = res.get("awarded", {})
            arr = res.get("arrival", {})
            head = f"Server result: {res['points']:.1f} / {res.get('max_points', 10):.0f}  ({res.get('goal_tier', '')})"
            lines = [
                f"Distance to goal: {100 * arr.get('distance_m', float('nan')):.2f} cm   ({aw.get('Distance', '?'):.0f} / 3 points)",
                f"Heading error: {arr.get('heading_deg', float('nan')):.2f} deg   ({aw.get('Heading', '?'):.0f} / 3 points)",
                f"SPL: {res.get('spl', float('nan')):.3f}   ({aw.get('SPL', '?'):.0f} / 4 points)    steps: {res.get('nav_steps', '?')}",
                f"session {res.get('session_id', '')}   |   total think time {res.get('think', {}).get('total_ms', 0) / 1000:.2f} s",
            ]
        else:
            d, h, spl = res.get("distance_m"), res.get("heading_deg"), res.get("spl")
            if d is None or h is None:
                head = "Local simulator run (not a server score)"
                lines = [f"status: {res.get('status', '?')}"]
            else:
                h = abs(h)
                pd = 0 if d > 0.2 or h > 20 else 3 if d <= 0.1 else 2 if d <= 0.15 else 1
                ph = 0 if d > 0.2 or h > 20 else 3 if h <= 10 else 2 if h <= 15 else 1
                ps = 0 if d > 0.2 or h > 20 else (4 if spl >= 0.95 else 3 if spl >= 0.85 else 2 if spl >= 0.75
                                                  else 1 if spl >= 0.5 else 0)
                head = f"Local simulator: {pd + ph + ps} / 10 by the course tiers (not a server score)"
                lines = [
                    f"Distance to goal (simulator truth): {100 * d:.2f} cm   ({pd} / 3)",
                    f"Heading error (simulator truth): {h:.2f} deg   ({ph} / 3)",
                    f"SPL: {spl:.3f}   ({ps} / 4)    steps: {res.get('ticks', '?')}, reference {res.get('oracle', '?')}",
                    f"seed {res.get('seed', '?')}   |   profile {res.get('profile', '?')}",
                ]
        text(out, head, (x0 + 30, y0 + 52), 1.0, TEXT, BOLD, 2)
        for k, s in enumerate(lines):
            text(out, s, (x0 + 30, y0 + 102 + 34 * k), 0.65, TEXT if k < 3 else DIM)
        return out


class Writer:
    def __init__(self, path: Path, fps: int):
        self.path = path
        self.ff = shutil.which("ffmpeg")
        if self.ff:
            self.proc = subprocess.Popen(
                [self.ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                 "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                 "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
            self.codec = "H.264 (ffmpeg)"
        else:
            self.vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
            if not self.vw.isOpened():
                raise RuntimeError("OpenCV could not open an MP4 writer")
            self.codec = "MPEG-4 Part 2 (OpenCV mp4v; no ffmpeg binary found)"

    def write(self, img):
        if self.ff:
            self.proc.stdin.write(img.tobytes())
        else:
            self.vw.write(img)

    def close(self):
        if self.ff:
            self.proc.stdin.close()
            self.proc.wait()
        else:
            self.vw.release()


def render(run_dir: Path, out: Path | None = None, fps: int = 20, hold_start: float = 1.5,
           hold_end: float = 4.0, stills: bool = False, target: Path | None = None, title: str | None = None):
    run = load_run(run_dir, target)
    if not run["trace"]:
        raise SystemExit(f"{run_dir}: empty trace")
    rd = Renderer(run, title)
    out = out or run_dir / "run-video.mp4"
    w = Writer(out, fps)
    n = len(rd.trace)
    keys = {0: "start", n // 2: "midway", (n - 1): "checkin"}
    if rd.near is not None:
        keys.setdefault(next(i for i, r in enumerate(rd.trace) if r["tick"] >= rd.near), "approach")
    last = None
    for i in range(n):
        img = rd.frame(i)
        reps = int(round(hold_start * fps)) if i == 0 else 1
        for _ in range(reps):
            w.write(img)
        if stills and i in keys:
            cv2.imwrite(str(out.with_name(f"run-still-{keys[i]}.png")), img)
        last = img
    end = rd.end_card(last)
    for _ in range(int(round(hold_end * fps))):
        w.write(end)
    if stills and run["result"]:
        cv2.imwrite(str(out.with_name("run-still-result.png")), end)
    w.close()
    secs = (n + int(round(hold_start * fps)) - 1 + int(round(hold_end * fps))) / fps
    print(f"wrote {out} ({n} steps, {secs:.1f} s at {fps} fps, {w.codec}); "
          f"camera frames: {len(run['frames'])}{' (every 5th step)' if rd.sparse else ''}")
    return out


def main(argv=None):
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
    render(a.run_dir, a.out, a.fps, a.hold_start, a.hold_end, a.stills, a.target, a.title)


if __name__ == "__main__":
    sys.exit(main())
