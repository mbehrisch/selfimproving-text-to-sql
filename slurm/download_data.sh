#!/bin/bash
# Fetch BIRD and the model on a login node:  bash slurm/download_data.sh [train]
# "train" adds the 8.9 GB training archive, needed only for learning on the training split.
set -eo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
. "$REPO/slurm/env.sh"
PY="$VENVS/agent/bin/python"
mkdir -p "$BIRD_DATA/minidev"

unpack() {  # unpack <split>: download, unzip, and unzip the databases inside
    local split="${1:?}" dir archive inner
    dir="${BIRD_DATA:?}/$split"
    archive="${BIRD_DATA:?}/$split.zip"
    if [ -e "$dir/.complete" ]; then echo "$split: already there"; return; fi
    mkdir -p "$dir"
    curl -fL --retry 5 -C - -o "$archive" \
        "https://bird-bench.oss-cn-beijing.aliyuncs.com/$split.zip"
    "$PY" -m zipfile -e "$archive" "$dir"
    find "$dir" -name "${split}_databases.zip" -not -path '*__MACOSX*' | while read -r inner; do
        "$PY" -m zipfile -e "$inner" "$(dirname "$inner")"
    done
    touch "$dir/.complete"
    echo "$split: unpacked. $archive is no longer needed and can be deleted."
}

unpack dev
if [ "${1:-}" = train ]; then unpack train; fi

# Mini-Dev, October 2026 release, pinned so that scores stay comparable.
mini="$BIRD_DATA/minidev/mini_dev_sqlite.jsonl"
curl -fL --retry 5 -o "$mini.part" \
    "https://huggingface.co/datasets/birdsql/bird_mini_dev/resolve/5b256b5a9c17478f06ed6912612e9a14d17065c8/data/mini_dev_sqlite.jsonl"
echo "926af2a0d1b47e5d0d15a7aa8a34d4721007f4550a881555b6a89496b54a2606  $mini.part" | sha256sum -c -
mv "$mini.part" "$mini"

"$PY" -m birdevolve.cli check-data --split minidev --workers 4
if [ -x "$VENVS/vllm/bin/hf" ]; then "$VENVS/vllm/bin/hf" download "$BIRD_MODEL"; fi
echo "Data in $BIRD_DATA. Next: bash slurm/doctor.sh"
