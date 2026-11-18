#!/usr/bin/env bash
# Install the Go2 / REASAN additions into a vm_isaac checkout (vm_isaac itself is not in this repo).
#   deployment/vm_isaac_go2/install.sh <path/to/vm_isaac>
# Copies files/ (Go2 controller, config, ONNX models, sim_reasan profiles, tests) and applies
# vm_isaac.patch (registry entry + --robot g1|go2 in sim_reasan). Safe to run twice.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VM="${1:?usage: install.sh <path/to/vm_isaac>}"
[[ -f "$VM/main.py" && -d "$VM/policies" && -d "$VM/sim_reasan" ]] || { echo "not a vm_isaac checkout: $VM" >&2; exit 1; }

cp -r "$HERE/files/." "$VM/"
if patch -p1 -d "$VM" -R --dry-run -s -f < "$HERE/vm_isaac.patch" >/dev/null 2>&1; then
    echo "[vm_isaac_go2] patch already applied"
elif patch -p1 -d "$VM" --dry-run -s -f < "$HERE/vm_isaac.patch" >/dev/null 2>&1; then
    patch -p1 -d "$VM" -s -f < "$HERE/vm_isaac.patch"
    echo "[vm_isaac_go2] patch applied"
else
    echo "[vm_isaac_go2] vm_isaac.patch does not apply cleanly to $VM (different vm_isaac version?)." >&2
    echo "  Apply by hand: policies/__init__.py registry + sim_reasan --robot option (see the patch)." >&2
    exit 1
fi
echo "[vm_isaac_go2] installed into $VM"
