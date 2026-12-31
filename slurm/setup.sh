#!/bin/bash
# Build the two environments. Run once on a login node: bash slurm/setup.sh
set -eo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
. "$REPO/slurm/env.sh"

python3 -c 'import sys; assert sys.version_info >= (3, 11), "Python 3.11 or newer is needed"'
# Two environments, because Hermes and vLLM pin conflicting packages.
for name in agent vllm; do
    [ -x "$VENVS/$name/bin/python" ] || python3 -m venv "$VENVS/$name"
    "$VENVS/$name/bin/python" -m pip install -q --upgrade pip uv
done
"$VENVS/agent/bin/uv" pip install --python "$VENVS/agent/bin/python" -e "${REPO}[hermes,dev]"
"$VENVS/vllm/bin/uv" pip install --python "$VENVS/vllm/bin/python" "vllm==$VLLM_VERSION"

cd "$REPO" && "$VENVS/agent/bin/python" -m pytest -q
echo "Setup done. Next: bash slurm/download_data.sh"
