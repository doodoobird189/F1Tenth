#!/usr/bin/env bash
# Launch (or resume) a set of training runs, detached from the terminal.
#
#   scripts/run_experiment.sh <name> <steps> <parallel> <algo:seed> [<algo:seed> ...]
#   scripts/run_experiment.sh pilot 300000 2 td3:0 sac:0
#
# - A new experiment is pinned to the current commit (refused if tracked files are modified);
#   it runs from a git worktree of that commit, so editing the main checkout cannot affect it.
#   Resuming always uses the experiment's recorded commit, whatever HEAD is now.
# - Detaches with setsid + nohup: the jobs survive the terminal or agent session ending.
# - Idempotent: re-running the same command after a crash or reboot resumes unfinished runs from
#   their checkpoints and skips finished ones. All runs of one experiment share one commit.
# - Output: runs/<name>/<algo>_seed<seed>/ plus logs in runs/<name>/logs/.
set -euo pipefail

if [ $# -lt 4 ]; then
    sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi

NAME=$1 STEPS=$2 PARALLEL=$3
shift 3
JOBS=("$@")
REPO=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
OUT=$REPO/runs/$NAME
LOGS=$OUT/logs

if [ "${F1TENTH_DETACHED:-0}" != 1 ]; then
    if [ ! -f "$OUT/commit" ] && [ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]; then
        echo "Refusing to start a new experiment: tracked files have uncommitted changes" >&2
        exit 1
    fi
    mkdir -p "$LOGS"
    F1TENTH_DETACHED=1 setsid nohup "$0" "$NAME" "$STEPS" "$PARALLEL" "${JOBS[@]}" \
        >> "$LOGS/scheduler.log" 2>&1 < /dev/null &
    echo "Started detached scheduler (pid $!). Log: $LOGS/scheduler.log"
    exit 0
fi

if [ -f "$OUT/commit" ]; then
    SHA=$(cat "$OUT/commit")  # resuming: the experiment's own commit, not HEAD
else
    SHA=$(git -C "$REPO" rev-parse --short HEAD)
    echo "$SHA" > "$OUT/commit"
fi

WT=$(dirname "$REPO")/F1Tenth-worktrees/$SHA
[ -d "$WT" ] || git -C "$REPO" worktree add --detach "$WT" "$SHA"
cd "$WT"
uv sync --frozen -q
export F1TENTH_TRACKS_DIR=$REPO/data/tracks

echo "$(date -Is) experiment $NAME at $SHA: ${#JOBS[@]} jobs, $STEPS steps, $PARALLEL parallel"
failed=0
for job in "${JOBS[@]}"; do
    algo=${job%%:*} seed=${job##*:}
    while [ "$(jobs -rp | wc -l)" -ge "$PARALLEL" ]; do
        wait -n || failed=$((failed + 1))
    done
    echo "$(date -Is) start $algo seed $seed"
    uv run --frozen f1tenth-rl train "$algo" --seed "$seed" --steps "$STEPS" --runs-dir "$OUT" \
        >> "$LOGS/${algo}_seed${seed}.log" 2>&1 &
done
while [ "$(jobs -rp | wc -l)" -gt 0 ]; do
    wait -n || failed=$((failed + 1))
done
echo "$(date -Is) finished: $failed job(s) failed"
[ "$failed" -eq 0 ]
