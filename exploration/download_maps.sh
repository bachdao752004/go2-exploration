#!/usr/bin/env bash
# 2D exploration maps (CogniPlan release, not in git): 6000 training + 150 held-out PNGs, ~3 MB download.
#   exploration/download_maps.sh [dest]      # default: datasets/exploration_maps; existing folders are kept
# Needed by the 2D benchmark, the fine-tune, the navigator measurements and their tests; not by Gazebo.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${1:-$ROOT/datasets/exploration_maps}"
URL="https://github.com/marmotlab/CogniPlan/releases/download/paper_model_exploration"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
mkdir -p "$DEST"
while read -r name sha; do
    if [[ -d "$DEST/$name" ]]; then echo "[maps] $name: already there"; continue; fi
    curl -fsSL --retry 3 -o "$TMP/$name.tar.gz" "$URL/$name.tar.gz"
    echo "$sha  $TMP/$name.tar.gz" | sha256sum -c --quiet -
    mkdir "$TMP/$name"
    tar -xzf "$TMP/$name.tar.gz" -C "$TMP/$name" --strip-components=1
    mv "$TMP/$name" "$DEST/$name"
    echo "[maps] $name: $(find "$DEST/$name" -name '*.png' | wc -l) maps"
done <<'LIST'
maps_train 28b7227320cfd7794bfe29d9be75a022e39f33ba98283aaac2f877fc5c1b49c5
maps_eval b5f5bfb8fe6ec3aedd857b518c162eb63d4ecc12917af643cb95f3cde580f7e5
LIST
