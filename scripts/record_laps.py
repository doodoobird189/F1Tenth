"""Replay episodes of the final evaluation and save their trajectories, for figures.

Each episode is identified as ``family:seed:track:start_index`` (``seed`` is ``-`` for a
baseline), exactly as in ``results/final/<experiment>/episodes.jsonl``. The replay rebuilds the
same start pose and noise seed as the final evaluation (``evaluation.runner.start_poses`` with
``FINAL_PROTOCOL``), and **refuses to save unless it reproduces the logged outcome, progress and
lap time**. A figure made from a replay is therefore a picture of an episode that was part of
the reported results, not a fresh (and possibly luckier) run.

Writes one ``.npz`` per episode to ``results/replays/<experiment>/`` with, per decision step:
``t`` (s), ``x``, ``y``, ``yaw``, ``speed`` (measured, m/s), ``progress`` (m), ``steer_cmd``
(rad), ``speed_cmd`` (m/s), and ``scan`` (the raw 1,080-beam LiDAR scan, float16, m).

Usage::

    uv run python scripts/record_laps.py main td3:1:YasMarina:0 follow_the_gap:-:YasMarina:0
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from f1tenth_rl.agents.policy import SB3Controller
from f1tenth_rl.baselines import load_tuned_params, make_baseline
from f1tenth_rl.controllers.base import Controller
from f1tenth_rl.env.config import EnvConfig
from f1tenth_rl.env.racing_env import RacingEnv
from f1tenth_rl.evaluation.runner import eval_env_config, start_poses
from f1tenth_rl.final_eval import FINAL_PROTOCOL

REPO = Path(__file__).resolve().parents[1]


def parse_episode(spec: str) -> tuple[str, int | None, str, int]:
    family, seed, track, index = spec.split(":")
    return family, None if seed == "-" else int(seed), track, int(index)


def logged_row(
    rows: list[dict[str, Any]], family: str, seed: int | None, track: str, index: int
) -> dict[str, Any]:
    matches = [
        r
        for r in rows
        if r["family"] == family
        and r["seed"] == seed
        and r["track"] == track
        and r["start_index"] == index
    ]
    if len(matches) != 1:
        raise SystemExit(
            f"Expected one logged episode for {family}:{seed}:{track}:{index}, found {len(matches)}"
        )
    return matches[0]


def make_controller(family: str, seed: int | None, experiment: Path, env: RacingEnv) -> Controller:
    if family in ("td3", "sac"):
        from stable_baselines3 import SAC, TD3

        algo = TD3 if family == "td3" else SAC
        model = algo.load(str(experiment / f"{family}_seed{seed}" / "best_model.zip"), device="cpu")  # pyright: ignore[reportUnknownMemberType]
        return SB3Controller(model, family)
    return make_baseline(family, load_tuned_params(family), env)  # type: ignore[arg-type]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("experiment", help="experiment name, e.g. main")
    parser.add_argument(
        "episodes", nargs="+", help="family:seed:track:start_index (seed '-' for baselines)"
    )
    args = parser.parse_args()

    experiment = REPO / "runs" / args.experiment
    final_dir = REPO / "results" / "final" / args.experiment
    rows = [json.loads(line) for line in (final_dir / "episodes.jsonl").read_text().splitlines()]
    meta: Any = yaml.safe_load((final_dir / "meta.yaml").read_text())
    env_config = EnvConfig.model_validate(meta["env"])  # the exact config the final evaluation used
    assert env_config == eval_env_config(env_config, env_config.tracks, FINAL_PROTOCOL)
    env = RacingEnv(env_config)
    poses = {(p.track, p.index): p for p in start_poses(env, env_config.tracks, FINAL_PROTOCOL)}

    out_dir = REPO / "results" / "replays" / args.experiment
    out_dir.mkdir(parents=True, exist_ok=True)
    for spec in args.episodes:
        family, seed, track, index = parse_episode(spec)
        logged = logged_row(rows, family, seed, track, index)
        start = poses[(track, index)]
        controller = make_controller(family, seed, experiment, env)

        obs, info = env.reset(
            seed=start.env_seed,
            options={
                "track": track,
                "s": start.s,
                "lateral_offset": start.lateral_offset,
                "yaw_offset": start.yaw_offset,
            },
        )
        controller.reset(track)
        # The env passes only the min-pooled scan to the agent. To also keep the raw scan for the
        # figures, wrap the simulator's step for this script only (the env itself is unchanged).
        sim = env._sim  # pyright: ignore[reportPrivateUsage]
        latest: dict[str, np.ndarray] = {}
        sim_step = sim.step

        def recording_step(
            steer: float, speed: float, _step: Any = sim_step, _latest: Any = latest
        ) -> Any:
            state = _step(steer, speed)
            _latest["scan"] = state.scan
            return state

        sim.step = recording_step  # type: ignore[method-assign]
        rec: dict[str, list[float] | list[np.ndarray]] = {
            k: []
            for k in ("t", "x", "y", "yaw", "speed", "progress", "steer_cmd", "speed_cmd", "scan")
        }
        last: dict[str, Any] = dict(info)
        terminated = truncated = False
        while not (terminated or truncated):
            action = controller.act(obs, last)
            obs, _, terminated, truncated, last = env.step(action)
            for k in ("x", "y", "yaw", "speed", "progress", "steer_cmd", "speed_cmd"):
                rec[k].append(float(last["progress_m" if k == "progress" else k]))  # type: ignore[arg-type]
            rec["t"].append(float(last["elapsed_s"]))  # type: ignore[arg-type]
            rec["scan"].append(np.asarray(latest["scan"], dtype=np.float16))  # type: ignore[arg-type]

        outcome = "crashed" if terminated else ("completed" if last["laps"] >= 1 else "timeout")
        lap = last["lap_time_s"] if outcome == "completed" else None
        same = (
            outcome == logged["outcome"]
            and math.isclose(float(last["progress_m"]), logged["progress_m"], abs_tol=1e-6)
            and (lap is None) == (logged["lap_time_s"] is None)
            and (lap is None or math.isclose(lap, logged["lap_time_s"], abs_tol=1e-6))
        )
        if not same:
            raise SystemExit(
                f"{spec}: replay gave {outcome}, progress {last['progress_m']:.3f}, lap {lap}; "
                f"logged {logged['outcome']}, progress {logged['progress_m']:.3f}, "
                f"lap {logged['lap_time_s']}. Not saved."
            )
        sim.step = sim_step  # type: ignore[method-assign]
        path = out_dir / f"{spec.replace(':', '_')}.npz"
        arrays = {k: np.asarray(v) for k, v in rec.items()}
        arrays["outcome"] = np.asarray(outcome)
        arrays["lap_time_s"] = np.asarray(lap if lap is not None else np.nan)
        # numpy's stub types **kwds as if they could bind `allow_pickle`; they are all arrays.
        np.savez_compressed(path, **arrays)  # pyright: ignore[reportArgumentType]
        print(
            f"{spec}: {outcome}, {len(rec['t'])} steps, reproduces the logged episode "
            f"-> {path.relative_to(REPO)}"
        )


if __name__ == "__main__":
    main()
