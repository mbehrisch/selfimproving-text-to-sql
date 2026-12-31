# Shared by ablation.sh and checkpoints.sh. Expects REPO, VENVS and action (plan or submit).
BIRD="$VENVS/agent/bin/bird"
todo=0 hours=0 job=""

# launch NAME HOURS WAIT_FOR_JOB OPTIONS...
# Submits a run unless it is finished or queued. Sets job to its id, or to "" when it is finished.
launch() {
    local name="$1" limit="$2" after="$3" depend=()
    shift 3
    job=""
    if [ -e "runs/$name/config.json" ]; then
        case "$("$BIRD" report "runs/$name")" in
            *INCOMPLETE*|"no finished"*) ;;
            *) echo "done      $name"; return ;;
        esac
    fi
    # Two jobs writing to one run would corrupt it.
    if command -v squeue >/dev/null; then
        job="$(squeue -h -u "$USER" -n "$name" -o %A | head -n 1)"
        if [ -n "$job" ]; then echo "in queue  $name (job $job)"; return; fi
    fi
    todo=$((todo + 1)) hours=$((hours + limit))
    if [ "$action" = submit ]; then
        if [ -n "$after" ]; then depend=(--dependency="afterok:$after" --kill-on-invalid-dep=yes); fi
        job="$(sbatch --parsable --job-name="$name" --time="$limit:00:00" "${depend[@]}" \
            slurm/run.sbatch --name "$name" "$@")"
        job="${job%%;*}"
        echo "submitted $name (job $job${after:+, after $after})"
    else
        echo "to run    $name  $*"
    fi
}

summary() {
    echo
    echo "$todo jobs, at most $hours hours: up to $((hours * 192)) SBU at 192 per H100 hour"
    if [ "$action" = plan ]; then echo "Nothing was submitted. Add --submit to start."; fi
}
