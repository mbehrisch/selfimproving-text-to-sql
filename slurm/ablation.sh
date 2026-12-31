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
BIRD="$VENVS/agent/bin/bird"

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

todo=0
for line in "${plan[@]}"; do
    name="${line%% *}"
    read -ra options <<<"${line#* }"
    if [ -e "runs/$name/config.json" ]; then
        case "$("$BIRD" report "runs/$name")" in
            *INCOMPLETE*|"no finished"*) ;;
            *) echo "done      $name"; continue ;;
        esac
    fi
    # Two jobs writing to one run would corrupt it.
    if command -v squeue >/dev/null && [ -n "$(squeue -h -u "$USER" -n "$name")" ]; then
        echo "in queue  $name"; continue
    fi
    todo=$((todo + 1))
    if [ "$action" = submit ]; then
        id="$(sbatch --parsable --job-name="$name" --time="$HOURS:00:00" slurm/run.sbatch --name "$name" "${options[@]}" "$@")"
        echo "submitted $name (job $id)"
    else
        echo "to run    $name  ${options[*]} $*"
    fi
done
echo
echo "$todo jobs of at most $HOURS hours: up to $((todo * HOURS * 192)) SBU at 192 per H100 hour"
if [ "$action" = plan ]; then echo "Nothing was submitted. Add --submit to start."; fi
