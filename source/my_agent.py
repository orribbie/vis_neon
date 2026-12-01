"""Image-based challenge agent with offline validation as the default.

    python source/my_agent.py --challenge 16df84b0fa07 --validate-only

Online execution requires --online-approved and explicit user approval for that
individual attempt. Offline validation does not load credentials or open a session.
"""

from pathlib import Path

from autonomous_agent import PerceptionAgent


class MyAgent(PerceptionAgent):
    def __init__(self, data_dir: Path, cache_dir: Path | None = None, *, run_dir=None):
        data_dir = Path(data_dir)
        if not list(data_dir.glob("traj_*/data_info.json")):
            raise FileNotFoundError(f"Exploration dataset not found: {data_dir}")
        super().__init__(data_dir, cache_dir or Path("cache") / data_dir.name, run_dir=run_dir)


if __name__ == "__main__":
    from run_autonomous import main

    main()
