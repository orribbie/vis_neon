"""Run an explicitly seeded, strictly local visual-navigation benchmark.

Uses vis_nav_sim directly with cached textures. No SDK client, network session,
credential loader, or submission/check-in method is used. A local seed is not
the unpublished seed of an online challenge.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from vis_nav_sdk import Action, Observation, SessionInfo
from vis_nav_sdk.session import Camera, Limits


def _drive_local(world, agent, budget: int, info: SessionInfo, *, validate_initial_route=False) -> dict:
    """Give the agent only images/public camera data; evaluate after it stops."""
    agent.setup(info)
    # The simulator's cached startup render has a transient camera scale.
    # One stationary tick produces the same calibrated image geometry as later
    # observations; use that frame for both preflight and the first agent call.
    before_warmup = int(world.steps)
    frame = world.step(int(Action.IDLE), repeat=1)[-1]
    warmup_ticks = int(world.steps) - before_warmup
    if warmup_ticks != 1:
        raise RuntimeError("Local simulator did not advance exactly one warmup tick")
    if validate_initial_route:
        from wall_localization import extract_features

        initial = agent.map.localize(extract_features(frame, info.camera.intrinsic_matrix))
        if initial is None:
            raise RuntimeError("Cannot localize the initial local simulator image")
        if int(initial["index"]) not in agent.goal_costs:
            raise RuntimeError("No verified route connects the local simulator start to the target")
    calls = 0
    status = "budget_exhausted"
    while world.steps < budget:
        observation = Observation(
            image=frame, step=int(world.steps), steps_left=budget-int(world.steps)
        )
        decision = agent.act(observation)
        calls += 1
        if isinstance(decision, tuple):
            action, repeat = decision
        else:
            action, repeat = decision, 1
        action = Action(action)
        # Terminal bits are intercepted even if combined with a movement bit.
        # They are never forwarded to Simulator.step or any other transport.
        if action & Action.CHECKIN:
            status = "local_checkin_intercepted"
            break
        if action & Action.QUIT:
            status = "agent_quit"
            break
        if int(action) & ~15:
            raise ValueError(f"Unsupported local movement flags: {int(action)}")
        if int(repeat) != repeat or repeat < 1:
            raise ValueError("Action repeat must be a positive integer")
        repeat = min(int(repeat), int(info.limits.max_repeat), budget-int(world.steps))
        before = int(world.steps)
        frame = world.step(int(action), repeat=repeat)[-1]
        if int(world.steps) <= before:
            raise RuntimeError("Local simulator did not advance its tick counter")
    # Evaluation-only simulator truth: never included in agent.setup/act inputs.
    distance_m, heading_deg = world.distance_heading()
    path_efficiency = float(world.spl())
    position_tolerance_m = 0.075
    heading_tolerance_deg = float(np.degrees(0.075))
    local_success = bool(
        status == "local_checkin_intercepted"
        and distance_m < position_tolerance_m
        and abs(heading_deg) < heading_tolerance_deg
    )
    return {
        "status": status,
        "ticks_used": int(world.steps),
        "warmup_ticks": warmup_ticks,
        "agent_calls": calls,
        "local_distance_m": float(distance_m),
        "local_heading_error_deg": float(heading_deg),
        # Simulator.spl() alone does not test goal arrival. Keep it separate.
        "local_path_efficiency": path_efficiency,
        "local_success": local_success,
        "local_position_tolerance_m": position_tolerance_m,
        "local_heading_tolerance_deg": heading_tolerance_deg,
        "counted_attempts": 0,
        "submitted": False,
    }


def run_local(
    seed: int,
    budget: int,
    data_root: Path = Path("data"),
    cache_root: Path = Path("cache"),
    *,
    routes: int = 3,
    capture_every: int = 3,
    motion_noise: bool = False,
    motion_seed: int = 42,
    target_height: float = 0.14,
) -> dict:
    """Record/reuse permitted local exploration, then benchmark PerceptionAgent.

    The required seed selects a locally generated maze; this function cannot
    reproduce an online challenge without its publicly supplied seed/config.
    Exploration is generated with Simulator.record(student_files=True). Runtime
    motion noise is optional and has an explicit reproducible seed.
    """
    if isinstance(seed, bool) or int(seed) != seed or seed < 0:
        raise ValueError("seed must be an explicit nonnegative integer")
    if isinstance(budget, bool) or int(budget) != budget or budget < 1:
        raise ValueError("budget must be a positive integer")
    if routes < 1 or capture_every < 1:
        raise ValueError("routes and capture_every must be positive")
    import vis_nav_sim as sim
    from autonomous_agent import PerceptionAgent

    started = time.time()
    name = f"local-benchmark-{int(seed)}-r{int(routes)}-c{int(capture_every)}"
    data_dir = Path(data_root) / name
    cache_dir = Path(cache_root) / name
    run_dir = cache_dir / "local-runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir.mkdir(parents=True, exist_ok=True)
    report_path = run_dir / "local-benchmark.json"
    manifest_path = data_dir / "local-benchmark-dataset.json"
    manifest = {
        "kind": "local_benchmark_dataset",
        "seed": int(seed),
        "routes": int(routes),
        "capture_every": int(capture_every),
        "recording_seed": int(seed),
        "recording_noise": True,
        "student_files": True,
        "simulator_version": sim.__version__,
    }
    # Cached-texture-only lookup deliberately fails instead of downloading.
    textures = sim.Textures.find(download=False)
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError(f"Local dataset settings differ from {manifest_path}")
    elif data_dir.exists() and any(data_dir.iterdir()):
        raise ValueError(f"Unverified existing local dataset at {data_dir}; choose another data_root")
    else:
        data_dir.mkdir(parents=True, exist_ok=True)
        print(f"Recording LOCAL benchmark exploration: seed {seed}, {data_dir}", flush=True)
        recorder = sim.Simulator(textures, int(seed), msaa=4)
        recorder.record(
            data_dir,
            routes=int(routes),
            seed=int(seed),
            capture_every=int(capture_every),
            noisy=True,
            student_files=True,
        )
        manifest_path.write_text(json.dumps(manifest, indent=2)+"\n")
        del recorder
    if not (data_dir / "target.jpg").exists() or not list(data_dir.glob("traj_*/data_info.json")):
        raise RuntimeError(f"Local exploration recording is incomplete: {data_dir}")

    # A fresh world gives the benchmark its own zero-based navigation budget.
    world = sim.Simulator(
        textures, int(seed), msaa=4,
        motion_noise=sim.DEFAULT_NOISE if motion_noise else None,
        motion_seed=int(motion_seed),
    )
    camera = Camera(
        width=int(world.width), height=int(world.height), color_order="BGR",
        encoding="raw", intrinsic_matrix=np.asarray(world.intrinsic_matrix),
    )
    limits = Limits(
        max_steps=int(budget), max_repeat=int(sim.MAX_REPEAT),
        attempts_used=0, attempts_allowed=None,
        silence_timeout_s=float("inf"), grace_s=0.0, session_timeout_s=float("inf"),
    )
    info = SessionInfo(
        session_id="local-benchmark-only",
        challenge={"id": "local-benchmark-only", "kind": "offline_local_benchmark"},
        camera=camera, limits=limits, targets=world.targets(),
    )
    report = {
        "kind": "local_benchmark",
        "seed": int(seed),
        "budget": int(budget),
        "motion_noise": bool(motion_noise),
        "motion_seed": int(motion_seed),
        "target_height_above_camera": float(target_height),
        "online_challenge": None,
        "reproduces_online_challenge": False,
        "data_dir": str(data_dir.resolve()),
        "cache_dir": str(cache_dir.resolve()),
        "run_dir": str(run_dir.resolve()),
        "report_path": str(report_path.resolve()),
        "counted_attempts": 0,
        "submitted": False,
    }
    agent = None
    try:
        agent = PerceptionAgent(
            data_dir, cache_dir, run_dir=run_dir, target_height=float(target_height)
        )
        report.update(_drive_local(world, agent, int(budget), info, validate_initial_route=True))
    except Exception as exc:
        report.update(status="local_error", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        try:
            if agent is not None:
                try:
                    # There is deliberately no SDK score/result for a local check-in.
                    agent.finish(None)
                finally:
                    log = getattr(agent, "log", None)
                    if log is not None:
                        log.close()
        finally:
            # Preserve startup accounting even when preflight rejects the route.
            report.setdefault("ticks_used", int(world.steps))
            report.setdefault("warmup_ticks", min(int(world.steps), 1))
            report["elapsed_seconds"] = time.time()-started
            report_path.write_text(json.dumps(report, indent=2)+"\n")
            print("LOCAL BENCHMARK", json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, help="Explicit local simulator seed")
    parser.add_argument("--budget", type=int, default=1500, help="Local navigation tick limit")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--cache-root", type=Path, default=Path("cache"))
    parser.add_argument("--routes", type=int, default=3)
    parser.add_argument("--capture-every", type=int, default=3)
    parser.add_argument("--motion-noise", action="store_true")
    parser.add_argument("--motion-seed", type=int, default=42)
    parser.add_argument("--target-height", type=float, default=.14)
    args = parser.parse_args()
    run_local(
        args.seed, args.budget, args.data_root, args.cache_root,
        routes=args.routes, capture_every=args.capture_every,
        motion_noise=args.motion_noise, motion_seed=args.motion_seed,
        target_height=args.target_height,
    )


if __name__ == "__main__":
    main()

