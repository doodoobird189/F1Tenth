"""Command-line entry point: ``f1tenth-rl <command> ...``.

Commands:
    tune <baseline>   Random-search a baseline on the validation tracks and save the winner.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from f1tenth_rl.baselines import BASELINE_NAMES, TUNED_DIR, BaselineName
from f1tenth_rl.evaluation.runner import EvalProtocol
from f1tenth_rl.splits import TRACK_SPLIT
from f1tenth_rl.tuning import SEARCH_SPACES, Trial, TuningConfig, tune

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


def _git_revision() -> str:
    """Current commit, suffixed with ``-dirty`` if there are uncommitted changes."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


def _summary(trial: Trial) -> dict[str, Any]:
    return {
        "completion_rate": round(trial.completion_rate, 4),
        "mean_lap_time_s": None
        if trial.mean_lap_time_s == float("inf")
        else round(trial.mean_lap_time_s, 3),
        "episodes": len(trial.results),
    }


def cmd_tune(args: argparse.Namespace) -> None:
    name: BaselineName = args.baseline
    tracks = TRACK_SPLIT.tracks("validation")
    config = TuningConfig(
        budget=args.budget,
        seed=args.seed,
        protocol=EvalProtocol(starts_per_track=args.starts, seed=args.seed),
    )
    print(f"Tuning {name}: {config.budget} configs x {len(tracks) * args.starts} laps on {tracks}")
    trials = tune(name, tracks, config, workers=args.workers)
    best = trials[0]

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    log_dir = RESULTS_DIR / "tuning"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{name}_{stamp}.jsonl"
    with log_path.open("w") as f:
        for t in trials:
            row = {"index": t.index, "params": t.params, **_summary(t)}
            row["episodes_detail"] = [asdict(r) for r in t.results]
            f.write(json.dumps(row) + "\n")

    record = {
        "controller": name,
        "params": best.params,
        "validation": {
            "tracks": list(tracks),
            "protocol": config.protocol.model_dump(),
            **_summary(best),
            "default_params_rank": 1 + [t.index for t in trials].index(0),
        },
        "search": {
            "method": "random search, defaults as candidate 0",
            "budget": config.budget,
            "seed": config.seed,
            "space": {k: r.model_dump() for k, r in SEARCH_SPACES[name].items()},
        },
        "git_revision": _git_revision(),
        "created_utc": stamp,
    }
    TUNED_DIR.mkdir(parents=True, exist_ok=True)
    out = TUNED_DIR / f"{name}.yaml"
    # The types-pyyaml stub leaves one parameter (`width`) partially Unknown; the call is fine.
    out.write_text(yaml.safe_dump(record, sort_keys=False))  # pyright: ignore[reportUnknownMemberType]

    print(f"\nTop 5 of {len(trials)} (completion rate, mean lap time):")
    for t in trials[:5]:
        tag = " (defaults)" if t.index == 0 else ""
        print(f"  #{t.index:<3d} {t.completion_rate:5.0%}  {t.mean_lap_time_s:7.2f} s{tag}")
    print(f"\nSaved tuned params to {out}\nTrial log: {log_path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="f1tenth-rl", description="F1TENTH RL experiments")
    sub = parser.add_subparsers(dest="command", required=True)

    p_tune = sub.add_parser("tune", help="tune a classical baseline on the validation tracks")
    p_tune.add_argument("baseline", choices=BASELINE_NAMES)
    p_tune.add_argument("--budget", type=int, default=64, help="configurations, incl. defaults")
    p_tune.add_argument("--starts", type=int, default=3, help="start poses per validation track")
    p_tune.add_argument("--seed", type=int, default=0)
    p_tune.add_argument("--workers", type=int, default=1, help="parallel processes")
    p_tune.set_defaults(func=cmd_tune)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
