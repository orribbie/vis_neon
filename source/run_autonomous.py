"""Validate challenge recordings offline by default; online attempts require explicit approval."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import cli
import cv2
import numpy as np
from autonomous_agent import PerceptionAgent
from vis_nav_sdk import Action, connect
from wall_localization import extract_features


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--challenge", required=True, help="challenge ID whose downloaded recordings to validate")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--cache", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--validate-only", action="store_true", help="offline validation (the default)")
    mode.add_argument(
        "--online-approved", action="store_true",
        help="start a counted online attempt and submit on arrival; requires explicit user approval for this attempt",
    )
    parser.add_argument("--budget", type=int, default=10000)
    args = parser.parse_args(argv)
    if args.online_approved:
        cli.load_dotenv()
    data = args.data or Path("data") / args.challenge
    cache = args.cache or Path("cache") / args.challenge
    run_dir = cache / "runs" / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    agent = PerceptionAgent(data, cache, run_dir=run_dir)
    target = cv2.imread(str(data / "target.jpg"))
    if target is None or target.shape[1] % 4:
        raise RuntimeError("Exploration target panorama missing or malformed")
    camera = SimpleNamespace(
        intrinsic_matrix=np.array([[92.0, 0.0, 160.0], [0.0, 92.0, 120.0], [0.0, 0.0, 1.0]])
    )
    offline_info = SimpleNamespace(
        camera=camera, targets=np.split(target, 4, axis=1), limits=SimpleNamespace(max_repeat=256)
    )
    agent.setup(offline_info)
    sample_path = sorted(data.glob("traj_*/0.jpg"))[0]
    sample = cv2.imread(str(sample_path))
    initial = agent.map.localize(extract_features(sample, camera.intrinsic_matrix))
    if initial is None:
        raise RuntimeError("Cannot localize the first exploration image")
    print(
        "Offline initial localization:",
        json.dumps(
            {
                k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in initial.items()
                if k in ("pose", "index", "inliers", "error")
            }
        ),
        flush=True,
    )
    initial_index = int(initial["index"])
    if initial_index not in agent.goal_costs:
        agent.log.close()
        raise RuntimeError("No verified route connects the initial image to the localized target")
    validation = {
        "kind": "offline_challenge_validation",
        "challenge_id": args.challenge,
        "goal_pose": agent.goal.tolist(),
        "initial_index": initial_index,
        "route_nodes": len(agent.goal_paths[initial_index]),
        "estimated_route_ticks": float(agent.goal_costs[initial_index]),
        "online_session_started_by_validation": False,
        "submitted_by_validation": False,
    }
    (run_dir / "offline-validation.json").write_text(json.dumps(validation, indent=2))
    print("Offline route validation:", json.dumps(validation), flush=True)
    print("Run directory:", run_dir, flush=True)
    if not args.online_approved:
        print("Offline validation complete. No online session started; no attempt spent.", flush=True)
        agent.log.close()
        return
    result = None
    with connect(args.challenge) as session:
        safe_info = {
            "session_id": session.info.session_id,
            "camera_matrix": session.info.camera.intrinsic_matrix.tolist(),
            "limits": asdict(session.info.limits),
            "challenge": session.info.challenge,
        }
        (run_dir / "session.json").write_text(json.dumps(safe_info, indent=2))
        print("SESSION", session.info.session_id, flush=True)
        agent.setup(session.info)
        obs = session.initial_observation
        if obs.steps_left > 0 and obs.step < args.budget:
            obs = session.step(Action.IDLE, 1)  # Counted camera warm-up, as tested locally.
        while obs.steps_left > 0 and obs.step < args.budget:
            decision = agent.act(obs)
            if isinstance(decision, tuple):
                action, repeat = decision
            else:
                action, repeat = decision, 1
            if action == Action.CHECKIN:
                result = session.checkin()
                break
            if action == Action.QUIT:
                session.abort("Agent quit")
                break
            obs = session.step(action, min(int(repeat), obs.steps_left, args.budget - obs.step))
        else:
            session.abort("Development run stopped at navigation budget")
    agent.finish(result)


if __name__ == "__main__":
    main()
