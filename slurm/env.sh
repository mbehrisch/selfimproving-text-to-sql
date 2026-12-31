# Shared settings, sourced by the other scripts. Put your own values in slurm/local.env.
# Partition, module and storage values: see "What was checked" in the README.
[ -r "$REPO/slurm/local.env" ] && . "$REPO/slurm/local.env"

# Data and models: large, and can be downloaded again. /scratch-shared deletes old files;
# point this at a project space to keep them.
export BIRD_ROOT="${BIRD_ROOT:-/scratch-shared/$USER/birdevolve}"
export BIRD_DATA="${BIRD_DATA:-$BIRD_ROOT/data}"
export HF_HOME="${HF_HOME:-$BIRD_ROOT/hf}"
VENVS="${VENVS:-$HOME/venvs/birdevolve}"

export BIRD_MODEL="${BIRD_MODEL:-Qwen/Qwen3.8-27B-FP8}"
# These parsers belong to the model family above; change them together with BIRD_MODEL.
TOOL_PARSER="${TOOL_PARSER:-qwen3_coder}"
REASONING_PARSER="${REASONING_PARSER-qwen3}"
VLLM_VERSION="${VLLM_VERSION:-0.36.0}"
VLLM_ARGS="${VLLM_ARGS---language-model-only}"
CONTEXT="${CONTEXT:-65536}"   # Hermes refuses models with less than 64000

if ! command -v module >/dev/null 2>&1 && [ -r /etc/profile.d/lmod.sh ]; then
    . /etc/profile.d/lmod.sh
fi
if command -v module >/dev/null 2>&1; then
    module purge
    module load "${MODULE_YEAR:-2024}" "${PYTHON_MODULE:-Python/3.12.3-GCCcore-13.3.0}"
fi
