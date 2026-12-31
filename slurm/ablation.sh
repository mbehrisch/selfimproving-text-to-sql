#!/bin/bash
# Run all combinations of agent, learning mode and schema selection. See docs/experiments.md.
#
# usage: bash slurm/ablation.sh [--submit | --score] [--extra] [--prefix NAME] [-- OPTIONS]
#   (no action)    list the jobs and their maximum cost
#   --submit       submit new and unfinished runs
#   --score        compare the results
#   --extra        add runs with global memory and without evidence
#   --prefix NAME  name of the experiment, default abl
#   -- OPTIONS     options for every run, e.g. -- --limit 100
# Environment: SEEDS (default "1"), HOURS per job (12)
set -eo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
action=plan extra="" prefix=abl
while [ $# -gt 0 ]; do
    case "$1" in
        --submit) action=submit ;;
        --score) action=score ;;
        --extra) extra=1 ;;
        --prefix) prefix="${2:?--prefix needs a name}"; shift ;;
        --) shift; break ;;
        *) sed -n '2,11s/^# \{0,1\}//p' "$0"; exit 2 ;;
    esac
    shift
done
SEEDS="${SEEDS:-1}" HOURS="${HOURS:-12}"
. "$REPO/slurm/env.sh"
. "$REPO/slurm/submit.sh"

if [ "$action" = score ]; then exec "$BIRD" ablation "runs/$prefix"-*; fi

plan=()
for seed in $SEEDS; do
    for agent in builtin hermes; do
        for learn in off execution gold; do
            for schema in full select; do
                plan+=("$prefix-$agent-$learn-$schema-s$seed --agent $agent --learn $learn --schema $schema --seed $seed")
            done
        done
        if [ -n "$extra" ]; then
            base="--agent $agent --learn execution --schema full --seed $seed"
            plan+=("$prefix-$agent-execution-full-global-s$seed $base --memory-scope global")
            plan+=("$prefix-$agent-execution-full-noevidence-s$seed $base --no-evidence")
        fi
    done
done

for line in "${plan[@]}"; do
    name="${line%% *}"
    read -ra options <<<"${line#* }"
    launch "$name" "$HOURS" "" "${options[@]}" "$@"
done
echo
summary
