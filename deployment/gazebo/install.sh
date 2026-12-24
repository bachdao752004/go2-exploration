#!/usr/bin/env bash
# Apply the Go2 / REASAN overlay to an rl_sar checkout (https://github.com/fan-ziqi/rl_sar).
# Idempotent: patches that are already applied are skipped, existing files are not overwritten.
#
#   deployment/gazebo/install.sh /path/to/rl_sar [/path/to/autonomous_exploration_development_environment]
#
# rl_sar.patch            rl_sim: /cmd_vel deadman (5 s), deadband, status line; gazebo.launch.py:
#                         xacro without comments, joy_node, odom_tf_broadcaster (world -> base TF);
#                         HIMLoco commands_scale; CMake installs the two scripts below
# rl_sar_zoo.patch        go2_description: lidar_link + 16-beam ray sensor (/velodyne_points) with
#                         min range 0.3 m (the earlier 0.9 m hid close obstacles from REASAN's
#                         3 m rays; gazebo_bridge/cloud_relay removes body hits instead),
#                         p3d ground-truth odometry (/odom, frame world -> base)
# files/                 odom_tf_broadcaster.py, xacro_strip_xml_comments.py, extra worlds
# CMU worlds              campus/forest/garage/indoor/tunnel.world symlinked from the CMU
#                         environment (needs its install sourced so Gazebo finds model://indoor ...)
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RL_SAR="${1:?usage: install.sh /path/to/rl_sar [/path/to/cmu_env]}"
CMU="${2:-}"
[[ -d "$RL_SAR/src/rl_sar" && -d "$RL_SAR/src/rl_sar_zoo" ]] || { echo "not an rl_sar checkout: $RL_SAR" >&2; exit 1; }

rebuild=0
apply_patch() {   # apply_patch <repo> <patch> <name>
    local repo="$1" patch="$2" name="$3"
    if git -C "$repo" apply -R --check "$patch" 2>/dev/null; then
        echo "[gazebo] $name: already applied"
    elif git -C "$repo" apply --check "$patch" 2>/dev/null; then
        git -C "$repo" apply "$patch"
        echo "[gazebo] $name: applied"
        if [[ "$name" == rl_sar.patch ]]; then rebuild=1; fi
    else
        echo "[gazebo] ERROR: $name does not apply to $repo (different rl_sar version or local edits)" >&2
        exit 1
    fi
}
apply_patch "$RL_SAR" "$HERE/rl_sar/rl_sar.patch" rl_sar.patch
apply_patch "$RL_SAR/src/rl_sar_zoo" "$HERE/rl_sar/rl_sar_zoo.patch" rl_sar_zoo.patch

(cd "$HERE/rl_sar/files" && find . -type f) | while read -r f; do
    dst="$RL_SAR/${f#./}"
    if [[ ! -e "$dst" ]]; then
        mkdir -p "$(dirname "$dst")"; cp "$HERE/rl_sar/files/$f" "$dst"; echo "[gazebo] added ${f#./}"
    elif ! cmp -s "$HERE/rl_sar/files/$f" "$dst"; then
        echo "[gazebo] WARNING: ${f#./} differs from the overlay copy; left as is"
    fi
done

if [[ -n "$CMU" ]]; then
    wdir="$CMU/src/vehicle_simulator/world"
    [[ -d "$wdir" ]] || { echo "[gazebo] ERROR: no CMU worlds at $wdir" >&2; exit 1; }
    for w in campus forest garage indoor tunnel; do
        dst="$RL_SAR/src/rl_sar/worlds/$w.world"
        [[ -e "$dst" ]] || { ln -s "$wdir/$w.world" "$dst"; echo "[gazebo] linked worlds/$w.world"; }
    done
fi

# rl_sar is installed with --symlink-install too: gazebo.launch.py reads worlds from install/share, so a
# world the overlay (or the CMU link above) adds after the build needs its own link there
WSHARE="$RL_SAR/install/share/rl_sar/worlds"
if [[ -d "$WSHARE" ]]; then
    for w in "$RL_SAR"/src/rl_sar/worlds/*.world; do
        [[ -e "$WSHARE/$(basename "$w")" ]] || { ln -s "$w" "$WSHARE/$(basename "$w")"; echo "[gazebo] linked $(basename "$w") into install/share"; }
    done
fi

# go2_description is installed with --symlink-install (one link per file), so a file the overlay adds
# (chase_cam.xacro, included by robot.xacro when GO2_CHASE_CAM=true) needs its own link in install/share
CHASE_SRC="$RL_SAR/src/rl_sar_zoo/go2_description/xacro/chase_cam.xacro"
CHASE_DST="$RL_SAR/install/share/go2_description/xacro/chase_cam.xacro"
if [[ -f "$CHASE_SRC" && -d "$(dirname "$CHASE_DST")" && ! -e "$CHASE_DST" ]]; then
    ln -s "$CHASE_SRC" "$CHASE_DST"; echo "[gazebo] linked go2_description/xacro/chase_cam.xacro into install/share"
fi

# REASAN loco_1 as an rl_sar policy (RL_SAR_GO2_POLICY=reasan_loco1): the exported TorchScript keeps
# the LSTM state inside the module, so rl_sar can call it like any other policy.
PROJECT="$(cd "$HERE/../.." && pwd)"
LOCO1_SRC="$PROJECT/navigation/logs/rsl_rl/go2_lidar/loco_1/exported/policy.pt"
LOCO1_DST="$RL_SAR/policy/go2/reasan_loco1/policy.pt"
if [[ -f "$LOCO1_SRC" ]]; then
    if ! cmp -s "$LOCO1_SRC" "$LOCO1_DST"; then
        mkdir -p "$(dirname "$LOCO1_DST")"; cp "$LOCO1_SRC" "$LOCO1_DST"; echo "[gazebo] added policy/go2/reasan_loco1/policy.pt"
    fi
else
    echo "[gazebo] WARNING: $LOCO1_SRC missing: RL_SAR_GO2_POLICY=reasan_loco1 will not work"
fi

# The overlay changes rl_sim (C++): a binary older than the patched sources would silently run without
# them (no RL_SAR_GO2_POLICY, no action_smoothing, no RL_SAR_SIM_TIME_POLICY).
# rl_sar builds with --symlink-install: install/lib/rl_sar/rl_sim links to build/rl_sar/rl_sim
RL_SIM_BIN=$(readlink -f "$RL_SAR/install/lib/rl_sar/rl_sim" 2>/dev/null || true)
[[ -f "$RL_SIM_BIN" ]] || RL_SIM_BIN=$(find -L "$RL_SAR/install" -type f -name rl_sim 2>/dev/null | head -1)
for src in src/rl_sar/src/rl_sim.cpp src/rl_sar/include/rl_sim.hpp src/rl_sar/fsm_robot/fsm_go2.hpp; do
    if [[ -z "$RL_SIM_BIN" || "$RL_SAR/$src" -nt "$RL_SIM_BIN" ]]; then rebuild=1; fi
done
# ... and the joint controller plugin (RL_SAR_DC_MOTOR, the training actuator's torque-speed curve)
JC_LIB=$(readlink -f "$RL_SAR/install/lib/librobot_joint_controller.so" 2>/dev/null || true)
for src in src/robot_joint_controller/ros2/src/robot_joint_controller_group.cpp \
           src/robot_joint_controller/ros2/include/robot_joint_controller_group.hpp; do
    if [[ -z "$JC_LIB" || ! -f "$JC_LIB" || "$RL_SAR/$src" -nt "$JC_LIB" ]]; then rebuild=1; fi
done
if [[ $rebuild == 1 ]]; then
    echo "[gazebo] ERROR: rl_sim is older than the patched sources: rebuild rl_sar (cd $RL_SAR && ./build.sh)" >&2
    exit 2
fi
echo "[gazebo] overlay ok"
