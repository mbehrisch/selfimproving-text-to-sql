#!/bin/bash
# Run every combination of the options, then score them against each other.
#
#   bash slurm/ablation.sh                      show the plan and the maximum cost
#   bash slurm/ablation.sh --submit             submit it; repeat to resume unfinished runs
#   bash slurm/ablation.sh --score              ranking and effect of each option
#
# Grid: agent (builtin, hermes) x learn (off, execution, gold) x schema (full, select) x seeds.
#   --extra        also try global memory and no evidence, for both agents with learn=execution
#   --prefix NAME  name of the experiment (default: abl); use a new one after changing options
#   -- OPTIONS     passed to every run, e.g. -- --limit 100
# Environment: SEEDS="1 2 3", HOURS=12 per job.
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
        *) sed -n '2,13s/^# \{0,1\}//p' "$0"; exit 2 ;;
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
