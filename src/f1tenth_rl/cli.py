"""Command-line entry point: ``f1tenth-rl <command> ...``.

Commands:
    tune <baseline>   Random-search a baseline on the validation tracks and save the winner.
    train <algo>      Train TD3 or SAC on the training tracks (checkpoints chosen on validation).
    evaluate <exp>    Final evaluation of all controllers on the held-out test tracks (once).
    report <exp>      Rebuild the final report from saved episodes (no simulation).
    publish <exp>     Copy the final report into docs/results/ and update the README.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from f1tenth_rl.baselines import BASELINE_NAMES, TUNED_DIR, BaselineName
from f1tenth_rl.evaluation.runner import EvalProtocol
from f1tenth_rl.provenance import git_revision, library_versions
from f1tenth_rl.splits import TRACK_SPLIT
from f1tenth_rl.tuning import SEARCH_SPACES, Trial, TuningConfig, tune

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
RUNS_DIR = Path(__file__).resolve().parents[2] / "runs"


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
    revision = git_revision()  # at the start: the run's own outputs make the tree dirty later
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
        "git_revision": revision,
        "versions": library_versions(),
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


def cmd_train(args: argparse.Namespace) -> None:
    """Train, resume, or skip ``<runs-dir>/<algo>_seed<seed>``; safe to re-run after a crash."""
    # Imported here so `tune` does not pay for loading torch and SB3.
    from f1tenth_rl.agents.config import AgentConfig
    from f1tenth_rl.agents.train import run_or_resume

    cfg = AgentConfig(
        algo=args.algo,
        seed=args.seed,
        total_steps=args.steps,
        eval_every_steps=args.eval_every,
        checkpoint_every_steps=args.checkpoint_every,
        device=args.device,
    )
    train_tracks = TRACK_SPLIT.tracks("train")
    val_tracks = TRACK_SPLIT.tracks("validation")
    run_dir = Path(args.runs_dir) / f"{cfg.algo}_seed{cfg.seed}"
    print(f"{cfg.algo} seed {cfg.seed}: {cfg.total_steps} decisions -> {run_dir}")
    print(f"  train: {len(train_tracks)} tracks; validation: {val_tracks}", flush=True)
    outcome = run_or_resume(cfg, train_tracks, val_tracks, run_dir)
    print(f"  {outcome.status}: {outcome.run_dir}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    from f1tenth_rl.final_eval import run_final_evaluation

    experiment_dir = RUNS_DIR / args.experiment
    out_dir = RESULTS_DIR / "final" / args.experiment
    tracks = TRACK_SPLIT.tracks("test", allow_test=True)  # the one place test tracks are used
    print(f"Final evaluation of {experiment_dir} on {tracks} -> {out_dir}", flush=True)
    run_final_evaluation(experiment_dir, out_dir, tracks, workers=args.workers)
    print((out_dir / "report.md").read_text())


def cmd_report(args: argparse.Namespace) -> None:
    from f1tenth_rl.final_eval import regenerate_report

    path = regenerate_report(RESULTS_DIR / "final" / args.experiment)
    print(path.read_text())


def cmd_publish(args: argparse.Namespace) -> None:
    from f1tenth_rl.publish import publish

    dest = publish(args.experiment, RESULTS_DIR.parent)
    print(f"Published {args.experiment}: {dest} and README.md updated")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="f1tenth-rl", description="F1TENTH RL experiments")
    sub = parser.add_subparsers(dest="command", required=True)

    p_tune = sub.add_parser("tune", help="tune a classical baseline on the validation tracks")
    p_tune.add_argument("baseline", choices=BASELINE_NAMES)
    p_tune.add_argument("--budget", type=int, default=128, help="configurations, incl. defaults")
    p_tune.add_argument("--starts", type=int, default=3, help="start poses per validation track")
    p_tune.add_argument("--seed", type=int, default=0)
    p_tune.add_argument("--workers", type=int, default=1, help="parallel processes")
    p_tune.set_defaults(func=cmd_tune)

    p_train = sub.add_parser("train", help="train TD3 or SAC on the training tracks")
    p_train.add_argument("algo", choices=["td3", "sac"])
    p_train.add_argument("--seed", type=int, default=0)
    p_train.add_argument("--steps", type=int, default=500_000, help="decisions (20 Hz)")
    p_train.add_argument("--eval-every", type=int, default=25_000, help="steps between validations")
    p_train.add_argument(
        "--checkpoint-every", type=int, default=25_000, help="steps between resumable checkpoints"
    )
    p_train.add_argument("--device", default="auto", help="'auto', 'cuda' or 'cpu'")
    p_train.add_argument("--runs-dir", default=str(RUNS_DIR))
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("evaluate", help="final evaluation on the held-out test tracks")
    p_eval.add_argument("experiment", help="experiment name under runs/")
    p_eval.add_argument("--workers", type=int, default=1, help="parallel processes")
    p_eval.set_defaults(func=cmd_evaluate)

    p_rep = sub.add_parser("report", help="rebuild the final report from saved episodes")
    p_rep.add_argument("experiment")
    p_rep.set_defaults(func=cmd_report)

    p_pub = sub.add_parser("publish", help="publish final results into docs/ and the README")
    p_pub.add_argument("experiment")
    p_pub.set_defaults(func=cmd_publish)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
