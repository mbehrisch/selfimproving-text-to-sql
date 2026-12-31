#!/bin/bash
#SBATCH --job-name=bird
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=bird-%j.out
#
# Serve the model with vLLM inside this job and run the agent against it.
# Submit from the repository; arguments go to `bird run`:
#   sbatch slurm/run.sbatch --name hermes-exec --agent hermes --learn execution
# Submit the same line again to resume a run that hit the time limit.
set -eo pipefail
REPO="${SLURM_SUBMIT_DIR:?submit with sbatch}"
[ -r "$REPO/slurm/env.sh" ] || { echo "submit from the repository root" >&2; exit 2; }
. "$REPO/slurm/env.sh"
cd "$REPO"
[ $# -gt 0 ] || { echo "usage: sbatch slurm/run.sbatch --name NAME [bird run options]" >&2; exit 2; }

export HF_HUB_OFFLINE=1   # everything was downloaded on the login node
PY="$VENVS/agent/bin/python"
PORT="$("$PY" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')"
# GPU nodes are shared with other users, who can also reach localhost.
VLLM_API_KEY="$("$PY" -c 'import secrets; print(secrets.token_hex(24))')"
export VLLM_API_KEY BIRD_API_KEY="$VLLM_API_KEY" BIRD_BASE_URL="http://127.0.0.1:$PORT/v1"

vllm_pid="" bird_pid="" fast=""
cleanup() {
    trap - EXIT TERM INT
    for pid in $bird_pid $vllm_pid; do kill "$pid" 2>/dev/null || true; done
    case "$fast" in /dev/shm/bird.*) rm -rf "${fast:?}" ;; esac
}
trap cleanup EXIT
trap 'echo "stopped; submit the same command to resume"; exit 143' TERM INT

echo "commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown), model $BIRD_MODEL, vllm $VLLM_VERSION"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

log="bird-$SLURM_JOB_ID.vllm.log"
# shellcheck disable=SC2086  # VLLM_ARGS holds several words
"$VENVS/vllm/bin/vllm" serve "$BIRD_MODEL" --host 127.0.0.1 --port "$PORT" \
    --max-model-len "$CONTEXT" --gpu-memory-utilization 0.90 \
    --tensor-parallel-size "${SLURM_GPUS_ON_NODE:-1}" \
    --enable-auto-tool-choice --tool-call-parser "$TOOL_PARSER" \
    ${REASONING_PARSER:+--reasoning-parser "$REASONING_PARSER"} $VLLM_ARGS >"$log" 2>&1 &
vllm_pid=$!

# Dev and Mini-Dev are served from memory: SQLite is slow on a parallel file system.
extra=()
databases="$(find "$BIRD_DATA/dev" -type d -name dev_databases -not -path '*__MACOSX*' | head -1)"
case " $* " in
    *" train "*|*"=train "*) ;;
    *) if [ -n "$databases" ]; then
           fast="$(mktemp -d /dev/shm/bird.XXXXXX)"
           cp -R "$databases/." "$fast/"
           extra=(--db-root "$fast")
       fi ;;
esac

echo "waiting for vLLM (log: $log)"
ready=""
for _ in $(seq 360); do
    if curl -sf --noproxy '*' "http://127.0.0.1:$PORT/health" >/dev/null; then ready=1; break; fi
    kill -0 "$vllm_pid" 2>/dev/null || break
    sleep 5
done
if [ -z "$ready" ]; then echo "vLLM did not start:" >&2; tail -40 "$log" >&2; exit 1; fi

"$PY" -m birdevolve.cli run --context-length "$CONTEXT" "${extra[@]}" "$@" &
bird_pid=$!
wait "$bird_pid"
