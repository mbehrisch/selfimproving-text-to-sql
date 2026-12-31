#!/bin/bash
# Compare this repository's assumptions with the machine. Read-only; run on a login node.
REPO="$(cd "$(dirname "$0")/.." && pwd)"
. "$REPO/slurm/env.sh"
bad=0
check() { if eval "$2" >/dev/null 2>&1; then echo "ok    $1"; else echo "FAIL  $1"; bad=1; fi; }
partition="$(sed -n 's/^#SBATCH --partition=//p' "$REPO/slurm/run.sbatch")"

check "python >= 3.11 from the module"     'python3 -c "import sys; assert sys.version_info >= (3,11)"'
check "partition $partition exists"        'sinfo -h -p "$partition" | grep -q .'
check "job script accepted by Slurm"       '(cd "$REPO" && sbatch --test-only slurm/run.sbatch --name doctor)'
check "agent environment"                  '"$VENVS/agent/bin/python" -c "import birdevolve, run_agent, mcp"'
check "vllm $VLLM_VERSION installed"       '"$VENVS/vllm/bin/python" -c "from importlib.metadata import version; assert version(\"vllm\") == \"$VLLM_VERSION\""'
check "BIRD data in $BIRD_DATA"            '[ -e "$BIRD_DATA/dev/.complete" ] && [ -s "$BIRD_DATA/minidev/mini_dev_sqlite.jsonl" ]'
check "model $BIRD_MODEL downloaded"       'HF_HUB_OFFLINE=1 "$VENVS/vllm/bin/hf" download "$BIRD_MODEL"'
echo
sinfo -o "%20P %12l %10c %10m %30G" 2>/dev/null | grep -E "PARTITION|gpu"
[ $bad = 0 ] && echo "All good. Smoke test: sbatch --time=01:00:00 slurm/run.sbatch --name smoke --limit 5"
exit $bad
