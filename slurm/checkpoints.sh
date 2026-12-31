#!/bin/bash
# Does experience carry over to databases the agent has never seen?
# Learn on BIRD's training questions, keep the memory after N of them, and test each frozen memory
# on the same Mini-Dev questions. Needs: bash slurm/download_data.sh train
#
#   bash slurm/checkpoints.sh             show the plan and the maximum cost
#   bash slurm/checkpoints.sh --submit    submit it; repeat to resume unfinished runs
#   bash slurm/checkpoints.sh --score     learning curve and failure modes, one page per agent
#
#   --prefix NAME  name of the experiment (default: ckpt); use a new one after changing options
#   -- OPTIONS     passed to every run, e.g. -- --schema select
# Environment: SEEDS="1 2 3", AGENTS="hermes", STEPS="0 100 250 500", LEARN=gold,
#   HOURS_LEARN=24, HOURS_TEST=6, TEST_LIMIT= (all questions)
set -eo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
action=plan prefix=ckpt
while [ $# -gt 0 ]; do
    case "$1" in
        --submit) action=submit ;;
        --score) action=score ;;
        --prefix) prefix="${2:?--prefix needs a name}"; shift ;;
        --) shift; break ;;
        *) sed -n '2,15s/^# \{0,1\}//p' "$0"; exit 2 ;;
    esac
    shift
done
SEEDS="${SEEDS:-1}" AGENTS="${AGENTS:-hermes}" LEARN="${LEARN:-gold}"
HOURS_LEARN="${HOURS_LEARN:-24}" HOURS_TEST="${HOURS_TEST:-6}"
read -ra steps <<<"${STEPS:-0 100 250 500}"
last="${steps[${#steps[@]}-1]}"
. "$REPO/slurm/env.sh"
. "$REPO/slurm/submit.sh"

for agent in $AGENTS; do
    if [ "$action" = score ]; then
        "$BIRD" growth --out "runs/$prefix-$agent.html" "runs/$prefix-$agent"-test*-s*
        continue
    fi
    for seed in $SEEDS; do
        learn="$prefix-$agent-learn-s$seed"
        launch "$learn" "$HOURS_LEARN" "" --agent "$agent" --learn "$LEARN" --memory-scope global \
            --split train-filtered --limit "$last" --seed "$seed" --save-at "${steps[@]}" "$@"
        learning="$job"
        for step in "${steps[@]}"; do
            # shellcheck disable=SC2086  # TEST_LIMIT is empty or one number
            launch "$prefix-$agent-test$step-s$seed" "$HOURS_TEST" "$learning" --agent "$agent" --learn off \
                --memory-from "runs/$learn" --checkpoint "$step" --split minidev --seed "$seed" \
                ${TEST_LIMIT:+--limit $TEST_LIMIT} "$@"
        done
    done
done
if [ "$action" != score ]; then summary; fi
