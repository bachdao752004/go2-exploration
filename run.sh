#!/usr/bin/env bash
# Project 1 pipeline on the GPU machine (RTX 5090). One entry point:
#
#   ./run.sh            # everything, in order; finished stages are skipped (outputs exist)
#   ./run.sh <stage>    # one stage: setup | loco | nav | fit | finetune | eval2d | deploy | gazebo | status | test | pack
#   FORCE=1 ./run.sh <stage>   # re-run a stage even if its outputs exist
#
# Stages (docs/HUONG_DAN_TRIEN_KHAI.md):
#   setup     conda env + pip deps, ROS python deps, colcon build (interface, rl_planner), file checks
#   loco      step 2  Isaac Lab: loco_1 command tracking            -> results/loco_limits.yaml
#   nav       step 3b Isaac Lab: nav_1 on CogniPlan-wall crops        -> results/nav_runs.csv
#   fit       step 3c outcome model + reliable_range + gate           -> results/outcome_model.json
#   finetune  step 6  ARiADNE+ SAC fine-tune with the outcome model   -> model/finetune_navaware/
#   eval2d    step 6  2D eval, outcome model on: original vs fine-tuned vs frontier baselines
#   deploy    step 10/11 Isaac Sim closed loop (vm_isaac Go2 + REASAN + interface + ARiADNE),
#             original and fine-tuned checkpoints                     -> results/deploy/
#   gazebo    same closed loop in Gazebo, no GPU: rl_sar Go2 (HIMLoco) + REASAN nodes + interface
#             + ARiADNE+ (deployment/gazebo). GZ_GOAL="x y" = single REASAN goal test instead
#             of exploration. Not part of the default sequence.     -> results/gazebo/
#   status    what is done / missing
#   test      CPU unit tests (no Isaac)
#   pack      tar what git does not carry (checkpoints, vm_isaac incl. scenes) for scp — private, never push
#
# Everything machine-specific is an environment variable (defaults below); put overrides in
# ./run.env (sourced if present), e.g.  ISAACSIM_ENV=isaac_sim  DEPLOY_SCENE=...
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ORIG_PATH="$PATH"   # before any conda activation (ROS_CONDA_ENV): the sim_reasan nodes run outside that env
[[ -f "$ROOT/run.env" ]] && source "$ROOT/run.env"
[[ -n "${GO2_USD_PATH:-}" ]] && export GO2_USD_PATH   # read by the vm_isaac Go2 controller

# ----------------------------------------------------------------------------------- settings
ISAACLAB_ENV="${ISAACLAB_ENV:-env_p1}"                # Isaac Lab 2.3.2 env for training/eval (created by setup)
ISAACLAB_BASE_ENV="${ISAACLAB_BASE_ENV:-isaac_lab}"   # existing Isaac Lab env to clone from
ISAACSIM_ENV="${ISAACSIM_ENV:-env_reasan}"            # env that runs vm_isaac/main.py (Isaac Sim 5.1)
ISAACSIM_ROS_LIB="${ISAACSIM_ROS_LIB:-}"              # Isaac's ros2 bridge humble/lib (auto-detected if empty)
ROS_SETUP="${ROS_SETUP:-/opt/ros/humble/setup.bash}"
ROS_PY="${ROS_PY:-python3}"                           # system python 3.10 used by ROS nodes
ROS_CONDA_ENV="${ROS_CONDA_ENV:-}"                    # conda env (python 3.10 + torch, e.g. ros2-torch) to build and
                                                      # run the ROS 2 python nodes with; empty = system python
NUM_ENVS_LOCO="${NUM_ENVS_LOCO:-64}"
NUM_ENVS_NAV="${NUM_ENVS_NAV:-256}"
NAV_RUNS="${NAV_RUNS:-6000}"
FINETUNE_CONFIG="${FINETUNE_CONFIG:-configs/finetune_navaware.json}"
DEPLOY_SCENE="${DEPLOY_SCENE:-}"                      # scene USD for deploy, relative to vm_isaac; no default
DEPLOY_DURATION="${DEPLOY_DURATION:-900}"             # wall seconds per closed-loop run
DEPLOY_HEADLESS="${DEPLOY_HEADLESS:-true}"
DEPLOY_VARIANTS="${DEPLOY_VARIANTS:-original finetuned}"
DEPLOY_BAG="${DEPLOY_BAG:-0}"
ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"; export ROS_DOMAIN_ID
# Gazebo stage (deployment/gazebo/README.md)
RL_SAR_DIR="${RL_SAR_DIR:-}"                          # rl_sar checkout, built (install/setup.bash)
CMU_ENV_DIR="${CMU_ENV_DIR:-}"                        # CMU autonomous_exploration_development_environment, built;
                                                      # needed for the indoor/forest/... worlds (model://indoor)
GZ_WORLD="${GZ_WORLD:-earth.world}"                   # file in rl_sar/worlds, e.g. indoor_bounded.world
GZ_SPAWN="${GZ_SPAWN:-0 0 0.5}"                       # x y z in the world frame
GZ_GUI="${GZ_GUI:-false}"
GZ_VARIANT="${GZ_VARIANT:-original}"                  # explorer checkpoint: original | finetuned
GZ_RELIABLE_RANGE="${GZ_RELIABLE_RANGE:-4.0}"         # sub-goal length (m); not the 10 m of outcome_model.json
GZ_LOCO="${GZ_LOCO:-loco1}"                          # locomotion in rl_sim: loco1 (REASAN loco_1, what nav/filter were
                                                      # trained on) | himloco (rl_sar default)
GZ_COMMIT="${GZ_COMMIT:-1}"                          # explorer waypoint commitment (no turning back half way): 1 | 0
GZ_REACHABLE="${GZ_REACHABLE:-0}"                    # explorer counts only frontiers it can drive up to: 0 | 1
GZ_FALL_RECOVERY="${GZ_FALL_RECOVERY:-0}"            # falls set upright in place and the run goes on (max count): 0 = off
GZ_DIRECT_NAV="${GZ_DIRECT_NAV:-0}"                  # explorer waypoints go to REASAN nav as is, no A* sub-goals: 0 | 1
GZ_STALL_S="${GZ_STALL_S:-300}"                      # explorer: frontier fallback trips after this many sim s with < 1 % new map area, 0 = off
GZ_SUFFIX="${GZ_SUFFIX:-1}"                          # 0: no _reach/_rec/_direct in the run name (run_config.json records them)
GZ_NAME_TAG="${GZ_NAME_TAG:-}"                        # appended to the run name as _<tag> (e.g. spawn1)
GZ_OUT_DIR="${GZ_OUT_DIR:-}"                          # where the run's results go (empty: results/gazebo)
GZ_LOCALHOST="${GZ_LOCALHOST:-0}"                     # 1: ROS 2 / Gazebo transport on loopback only (one machine), so a
                                                      # Wi-Fi / IP change (laptop suspended and moved) cannot cut the nodes
                                                      # off from each other mid-run; 0: the user's network settings.
                                                      # Off by default: with Fast DDS, ROS_LOCALHOST_ONLY=1 also drops the
                                                      # shared-memory transport (point clouds, camera over UDP loopback) and
                                                      # the first run with it (forest_fullmap, 2026-12-21) filled the 15 GB
                                                      # RAM within 12 min (laptop froze, hard reset)
# cmd_gate limits between the REASAN filter and rl_sim; empty = per-locomotion default (gazebo stage)
GZ_VX_MAX="${GZ_VX_MAX:-}"                            # m/s
GZ_VY_MAX="${GZ_VY_MAX:-}"                            # m/s
GZ_WZ_MAX="${GZ_WZ_MAX:-}"                            # rad/s
GZ_ACCEL_LIN="${GZ_ACCEL_LIN:-}"                      # m/s^2 rate limit on vx, vy (1000 = off)
GZ_ACCEL_YAW="${GZ_ACCEL_YAW:-}"                      # rad/s^2 rate limit on wz (1000 = off)
# A run stops at whichever comes first: GZ_SIM_BUDGET of exploration (SIM seconds from the explorer's first
# waypoint: comparable across runs whatever Gazebo's real-time factor), GZ_ER_TARGET, the planner reporting
# completion, a fall, or the GZ_DURATION wall-clock safety cap.
GZ_SIM_BUDGET="${GZ_SIM_BUDGET:-600}"                 # sim seconds of exploration; 0 = no budget
GZ_ER_TARGET="${GZ_ER_TARGET:-0.90}"                  # explored rate (worlds with gt/gt_<world>.npz); 1 = never
GZ_DURATION="${GZ_DURATION:-7200}"                    # wall seconds, safety cap (Gazebo runs at 0.1-0.4x real time)
GZ_GOAL="${GZ_GOAL:-}"                                # "x y" (world frame): single-goal test, no explorer
GZ_LOCO_TEST="${GZ_LOCO_TEST:-}"                      # sim seconds: locomotion stress test instead (random commands
                                                      # from loco_1's training range, deployment/gazebo/loco_stress.py;
                                                      # no REASAN nodes, no explorer), e.g. on flat_eval.world
GZ_LOCO_SEED="${GZ_LOCO_SEED:-1}"                     # its command sequence
GZ_DC_MOTOR="${GZ_DC_MOTOR-auto}"                     # "saturation,velocity_limit[,effort]": the joint controller clips
                                                      # torque to the DC motor curve the policy was trained with; auto =
                                                      # loco1: Isaac Lab DCMotorCfg 23.5 Nm, 30 rad/s (go2_loco_env_cfg),
                                                      # else off; empty = off (URDF effort limits: calf 45 Nm, no curve)
GZ_BAG="${GZ_BAG:-0}"
GZ_VIDEO="${GZ_VIDEO:-1}"                            # chase-camera MP4 per run (gzserver renders it off-screen at
                                                      # 5 Hz sim, ~1 image per wall second here; needs DISPLAY)
GZ_NICE="${GZ_NICE:-10}"                             # nice level of the simulation processes (desktop stays usable)

EXPL="$ROOT/exploration"
LAB="$ROOT/navigation"
VM="${SIM_DIR:-$ROOT/deployment/sim/isaac_sim}"   # Isaac Sim framework vm_isaac: NOT in git (internal); see deployment/sim
WS="$ROOT/deployment/ros_ws"
PLANNER_SRC="$ROOT/deployment/exploration_planner/src/rl_planner"
BRIDGE_SRC="$ROOT/deployment/gazebo/gazebo_bridge"
# sitecustomize: single-thread, non-spinning ONNX Runtime for the sim_reasan nodes (ORT defaults
# burn ~3 cores per 50 Hz policy busy-waiting); see deployment/gazebo/pyhooks/sitecustomize.py
ORT_HOOK="export PYTHONPATH='$ROOT/deployment/gazebo/pyhooks':\$PYTHONPATH"
# sim_reasan's onnxruntime lives in the user site (~/.local) of the system python 3.10, which a
# ROS_CONDA_ENV shell hides (conda python first on PATH, PYTHONNOUSERSITE=1): give those nodes a clean env
SIM_REASAN_ENV="export PATH='$ORIG_PATH'; unset PYTHONNOUSERSITE PYTHONPATH CONDA_PREFIX CONDA_DEFAULT_ENV CONDA_SHLVL"
RES="$ROOT/results"
LOGDIR="$RES/logs"
mkdir -p "$RES" "$LOGDIR"

# ----------------------------------------------------------------------------------- helpers
# Every ros2 CLI call below uses --no-daemon: a ros2 daemon whose rclpy context was shut down keeps
# answering with "!rclpy.ok()", every daemon-backed call fails, and wait loops never see a result.
c_g=$'\e[32m'; c_y=$'\e[33m'; c_r=$'\e[31m'; c_0=$'\e[0m'
RUNLOG="$LOGDIR/run.log"   # every say/warn/die line with a time stamp, also when stdout is lost
_log() { echo "$(date '+%F %T') $*" >> "$RUNLOG" 2>/dev/null || true; }
say()  { echo "${c_g}[run]${c_0} $*"; _log "$*"; }
warn() { echo "${c_y}[run] WARNING:${c_0} $*"; _log "WARNING: $*"; }
die()  { echo "${c_r}[run] ERROR:${c_0} $*" >&2; _log "ERROR: $*"; exit 1; }
done_or_force() { [[ "${FORCE:-0}" != 1 ]] && for f in "$@"; do [[ -e "$f" ]] || return 1; done; }

conda_on() {
    command -v conda >/dev/null || die "conda not found"
    eval "$(conda shell.bash hook)"
    conda activate "$1" || die "conda env '$1' not found (set ${2:-the env variable} in run.env)"
}
conda_ros_prefix() {   # shell snippet activating ROS_CONDA_ENV the way the go2_path_viz runs did
    [[ -z "$ROS_CONDA_ENV" ]] && return 0
    local base
    base=$(conda info --base 2>/dev/null) || die "ROS_CONDA_ENV=$ROS_CONDA_ENV but conda is not on PATH"
    echo "source '$base/etc/profile.d/conda.sh'; conda activate '$ROS_CONDA_ENV'; unset PYTHONPATH; export PYTHONNOUSERSITE=1;"
}
ros_on() {
    [[ -f "$ROS_SETUP" ]] || die "ROS 2 Humble not found at $ROS_SETUP"
    set +u; eval "$(conda_ros_prefix)"
    source "$ROS_SETUP"; [[ -f "$WS/install/setup.bash" ]] && source "$WS/install/setup.bash"
}
ws_build() {   # colcon build the project's ROS 2 packages into $WS (call after ros_on)
    mkdir -p "$WS"
    # entry points get the building interpreter in their shebang: rebuild clean when it changes
    local py; py=$(command -v python3)
    if [[ -d "$WS/install" && "$(cat "$WS/.built_with" 2>/dev/null)" != "$py" ]]; then
        say "workspace was built with $(cat "$WS/.built_with" 2>/dev/null || echo 'an unknown python'), now $py: clean rebuild"
        rm -rf "$WS/build" "$WS/install" "$WS/log"
    fi
    echo "$py" > "$WS/.built_with"
    (cd "$WS" && colcon build --base-paths "$ROOT/deployment/interface" "$PLANNER_SRC" "$BRIDGE_SRC" \
        > "$LOGDIR/colcon.log" 2>&1) || die "colcon build failed, see $LOGDIR/colcon.log"
}
json_get() { python3 -c "import json,sys; d=json.load(open(sys.argv[1])); k=sys.argv[2].split('.'); [d:=d[x] for x in k]; print(d)" "$@"; }

PGIDS=()
REC_PG=""   # process group of the gazebo path recorder: stopped first and given time to write its figures
VID_PG=""   # same for the chase-camera video recorder (ffmpeg encode at the end)
spawn() {   # spawn <logfile> <cmd...>  -- own process group so cleanup kills the whole tree
    local log="$1"; shift
    setsid bash -c "$*" >"$log" 2>&1 &
    PGIDS+=($!)
}
cleanup() {
    local rpg t0=$SECONDS p
    # `script` (rl_sim's pseudo-terminal) runs its command in a new session, outside the spawned group: collect
    # the groups of our processes' children now, before the parents go and the children are reparented
    local groups=("${PGIDS[@]}")
    for pg in "${PGIDS[@]}"; do
        for p in $(pgrep -g "$pg" 2>/dev/null || true); do groups+=($(ps -o pgid= --ppid "$p" 2>/dev/null || true)); done
    done
    groups=($(printf '%s\n' "${groups[@]}" | sort -un))
    # recorder / video first get SIGINT (they write their figures on shutdown and need nothing else running);
    # everything else is stopped right away, so a caller that kills this script while the figures are being
    # written (campaign timeout -k) cannot leave gzserver or rl_sim behind
    for rpg in $REC_PG $VID_PG; do kill -INT -- "-$rpg" 2>/dev/null || true; done
    local others=() keep
    for pg in "${groups[@]}"; do
        keep=0; for rpg in $REC_PG $VID_PG; do if [[ "$pg" == "$rpg" ]]; then keep=1; fi; done
        (( keep )) || others+=("$pg")
    done
    for pg in "${others[@]}"; do kill -INT -- "-$pg" 2>/dev/null || true; done
    sleep 3
    for pg in "${others[@]}"; do kill -KILL -- "-$pg" 2>/dev/null || true; done
    for rpg in $REC_PG $VID_PG; do
        while kill -0 -- "-$rpg" 2>/dev/null && (( SECONDS - t0 < 240 )); do sleep 1; done
        kill -KILL -- "-$rpg" 2>/dev/null || true
    done
    REC_PG=""; VID_PG=""
    PGIDS=()
}
# INT/TERM must end the script: a trap that only cleans up lets bash resume the stage (e.g. keep
# polling a wait loop after `timeout` fired). exit runs the EXIT trap, which cleans up once.
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# ----------------------------------------------------------------------------------- stages
stage_setup() {
    "$EXPL/download_maps.sh"      # 2D maps (benchmark, fine-tune, nav measurements); skipped when present
    say "checking files that git does not carry"
    local missing=0
    for f in "$LAB"/logs/rsl_rl/go2_lidar/{loco_1/model_9998.pt,filter_1/model_19998.pt,nav_1/model_9999.pt} \
             "$LAB"/logs/rsl_rl/go2_lidar/{loco_1,filter_1,nav_1}/exported/policy.pt \
             "$PLANNER_SRC/rl_planner/model/checkpoint.pth"; do
        [[ -f "$f" ]] || { warn "missing $f"; missing=1; }
    done
    if [[ -d "$VM" ]]; then
        "$ROOT/deployment/sim/install.sh" "$VM"      # Go2 controller + sim_reasan go2 profile
        [[ -d "$VM/scenes_usd" ]] || warn "missing $VM/scenes_usd (needed only for deploy)"
    else
        warn "no vm_isaac at $VM (set SIM_DIR); needed only for deploy"
    fi
    [[ $missing == 0 ]] || die "copy the missing files (on the source machine: ./run.sh pack, then scp + untar)"
    mkdir -p "$EXPL/model/pretrained"
    [[ -f "$EXPL/model/pretrained/checkpoint.pth" ]] || cp "$PLANNER_SRC/rl_planner/model/checkpoint.pth" "$EXPL/model/pretrained/"

    say "conda env $ISAACLAB_ENV (Isaac Lab + explorer)"
    eval "$(conda shell.bash hook)"
    if ! conda env list | awk '{print $1}' | grep -qx "$ISAACLAB_ENV"; then
        say "creating $ISAACLAB_ENV as a clone of $ISAACLAB_BASE_ENV (separate from project 2's rsl_rl)"
        conda create -y -n "$ISAACLAB_ENV" --clone "$ISAACLAB_BASE_ENV"
    fi
    conda activate "$ISAACLAB_ENV"
    pip install -q -e "$LAB/rsl_rl" -e "$LAB/go2_lidar" -e "$LAB/ray_predictor"
    pip install -q tensorboard "ray[default]" scikit-image matplotlib imageio scipy onnx onnxruntime pillow
    python -c "import rsl_rl, go2_lidar, torch; print('rsl_rl from', rsl_rl.__file__); print('cuda', torch.cuda.is_available())"
    conda deactivate

    say "ROS 2 side (system $ROS_PY): numpy/scipy/onnxruntime/torch for planner + nodes"
    ros_on
    if ! $ROS_PY -c "import torch, scipy, onnxruntime" 2>/dev/null; then
        $ROS_PY -m pip install --user -q scipy onnxruntime
        $ROS_PY -m pip install --user -q torch --index-url https://download.pytorch.org/whl/cpu
    fi
    ros2 pkg prefix octomap_server >/dev/null 2>&1 || die "octomap_server missing: sudo apt install ros-humble-octomap-server"
    say "colcon build (interface, rl_planner, gazebo_bridge) -> $WS"
    ws_build
    say "setup done"
}

stage_loco() {
    done_or_force "$RES/loco_limits.yaml" && { say "loco: done ($RES/loco_limits.yaml)"; return; }
    conda_on "$ISAACLAB_ENV" ISAACLAB_ENV
    say "step 2: loco_1 tracking check (log $LOGDIR/loco_check.log)"
    (cd "$LAB" && python scripts/loco_check.py --load_run loco_1 --num_envs "$NUM_ENVS_LOCO" --headless \
        --out_dir "$RES") 2>&1 | tee "$LOGDIR/loco_check.log"
    cat "$RES/loco_limits.yaml"
}

stage_nav() {
    done_or_force "$RES/nav_runs.csv" && { say "nav: done ($RES/nav_runs.csv)"; return; }
    conda_on "$ISAACLAB_ENV" ISAACLAB_ENV
    say "step 3b: nav_1 evaluation, $NAV_RUNS runs (log $LOGDIR/nav_eval.log)"
    (cd "$LAB" && python scripts/nav_eval.py --load_run nav_1 --num_envs "$NUM_ENVS_NAV" --n_runs "$NAV_RUNS" \
        --headless --out_dir "$RES") 2>&1 | tee "$LOGDIR/nav_eval.log"
}

stage_fit() {
    [[ -f "$RES/nav_runs.csv" ]] || die "run './run.sh nav' first"
    conda_on "$ISAACLAB_ENV" ISAACLAB_ENV
    if ! done_or_force "$RES/outcome_model.json"; then
        say "step 3c: fit outcome model"
        python "$LAB/scripts/fit_outcome_model.py" "$RES/nav_runs.csv" --out-dir "$RES" | tee "$LOGDIR/fit.log"
    fi
    local gate rr
    gate=$(json_get "$RES/outcome_model.json" _meta.gate_3_5m_ok)
    rr=$(json_get "$RES/outcome_model.json" _meta.reliable_range_m)
    say "reliable_range = $rr m, gate (P(reached) >= 0.9 at 3-5 m) = $gate"
    if [[ "$gate" != "True" && "${IGNORE_NAV_GATE:-0}" != 1 ]]; then
        die "nav gate failed: nav_1 needs fine-tuning on indoor maps before the explorer (guide step 3 gate).
       Inspect $RES/outcome_fit.png. To continue anyway: IGNORE_NAV_GATE=1 ./run.sh"
    fi
}

stage_finetune() {
    [[ -f "$RES/outcome_model.json" ]] || die "run './run.sh fit' first (fine-tuning needs the measured outcome model)"
    local ck="$EXPL/model/finetune_navaware/checkpoint.pth"
    if [[ -f "$RES/.finetune_done" && "${FORCE:-0}" != 1 ]]; then say "finetune: done ($ck)"; return; fi
    conda_on "$ISAACLAB_ENV" ISAACLAB_ENV
    mkdir -p "$(dirname "$ck")"
    [[ -f "$ck" ]] || cp "$EXPL/model/pretrained/checkpoint.pth" "$ck"   # otherwise: resume
    say "step 6: SAC fine-tune ($FINETUNE_CONFIG; tensorboard --logdir $EXPL/train) log $LOGDIR/finetune.log"
    (cd "$EXPL" && EXPL_PARAMS="$FINETUNE_CONFIG" python driver.py) 2>&1 | tee "$LOGDIR/finetune.log"
    grep -q "MAX_TRAIN_EPISODES=.*reached" "$LOGDIR/finetune.log" && touch "$RES/.finetune_done"
}

stage_eval2d() {
    local ft="$EXPL/model/finetune_navaware/checkpoint.pth"
    [[ -f "$ft" && -f "$RES/outcome_model.json" ]] || die "run finetune first"
    done_or_force "$RES/navaware_original_summary.csv" "$RES/navaware_finetuned_summary.csv" \
        && { say "eval2d: done"; }
    if ! done_or_force "$RES/navaware_original_summary.csv" "$RES/navaware_finetuned_summary.csv"; then
        conda_on "$ISAACLAB_ENV" ISAACLAB_ENV
        say "step 6 eval: 150 eval maps, outcome model ON"
        (cd "$EXPL" && python eval_driver.py --ckpt model/pretrained/checkpoint.pth --methods drl_guard,nearest,utility \
            --nav-outcome "$RES/outcome_model.json" --out "$RES" --name navaware_original) | tee "$LOGDIR/eval2d_original.log"
        (cd "$EXPL" && python eval_driver.py --ckpt model/finetune_navaware/checkpoint.pth --methods drl_guard,drl \
            --nav-outcome "$RES/outcome_model.json" --out "$RES" --name navaware_finetuned) | tee "$LOGDIR/eval2d_finetuned.log"
    fi
    python3 - "$RES" <<'EOF'
import csv, sys
res = sys.argv[1]
rows = []
for name, tag in (("navaware_original", "original"), ("navaware_finetuned", "finetuned")):
    for r in csv.DictReader(open(f"{res}/{name}_summary.csv")):
        if r["map_type"] == "ALL":
            rows.append((f"{tag}:{r['method']}", r))
keys = ["done_rate", "travel_dist_mean", "dist_at_90_mean", "dist_at_99_mean", "failed_calls_mean", "travel_time_mean"]
print(f"{'method':28s}" + "".join(f"{k:>20s}" for k in keys))
for name, r in rows:
    print(f"{name:28s}" + "".join(f"{r.get(k, ''):>20s}" for k in keys))
EOF
}

detect_isaac_ros_lib() {
    [[ -n "$ISAACSIM_ROS_LIB" ]] && { echo "$ISAACSIM_ROS_LIB"; return; }
    local d
    d=$(python -c "import isaacsim, os; print(os.path.join(os.path.dirname(isaacsim.__file__), 'exts', 'isaacsim.ros2.bridge', 'humble', 'lib'))" 2>/dev/null || true)
    [[ -n "$d" && -d "$d" ]] && { echo "$d"; return; }
    for d in "$HOME/IsaacSim/exts/isaacsim.ros2.bridge/humble/lib" "$HOME"/isaacsim*/exts/isaacsim.ros2.bridge/humble/lib; do
        [[ -d "$d" ]] && { echo "$d"; return; }
    done
}

wait_topic() {   # wait_topic <topic> <timeout_s>
    local t0=$SECONDS
    until timeout -k 2 5 ros2 topic echo --no-daemon --once "$1" </dev/null >/dev/null 2>&1; do
        (( SECONDS - t0 > $2 )) && return 1
        sleep 2
    done
}

deploy_one() {   # deploy_one <variant> <checkpoint>
    local variant="$1" ckpt="$2" rr out="$RES/deploy"
    mkdir -p "$out"
    rr=$(json_get "$RES/outcome_model.json" _meta.reliable_range_m 2>/dev/null || echo 4.0)
    cp "$ckpt" "$PLANNER_SRC/rl_planner/model/${variant}.pth"
    ros_on
    ws_build
    ros_on

    say "[$variant] Isaac Sim (vm_isaac Go2, scene $DEPLOY_SCENE)"
    local isaac_lib
    isaac_lib=$( (conda_on "$ISAACSIM_ENV" ISAACSIM_ENV >/dev/null; detect_isaac_ros_lib) )
    [[ -n "$isaac_lib" ]] || warn "Isaac ros2 bridge lib not found; set ISAACSIM_ROS_LIB if DDS fails"
    spawn "$LOGDIR/deploy_${variant}_isaac.log" \
        "source '$ROS_SETUP'; export LD_LIBRARY_PATH='$isaac_lib':\$LD_LIBRARY_PATH; eval \"\$(conda shell.bash hook)\"; \
         conda activate '$ISAACSIM_ENV'; cd '$VM'; python main.py --set active.family=go2 --set active.version=navigation \
         --set scene.usd_path='$DEPLOY_SCENE' --set simulation.headless=$DEPLOY_HEADLESS"
    say "[$variant] waiting for /odom and /lidar/points from Isaac Sim (up to 10 min)"
    wait_topic /odom 600 || die "no /odom from Isaac Sim; see $LOGDIR/deploy_${variant}_isaac.log"
    wait_topic /lidar/points 120 || die "no /lidar/points; see $LOGDIR/deploy_${variant}_isaac.log"

    say "[$variant] REASAN nodes (rays, nav, filter)"
    spawn "$LOGDIR/deploy_${variant}_navnodes.log" "$SIM_REASAN_ENV; source '$ROS_SETUP'; $ORT_HOOK; '$VM/sim_reasan/run_nodes.sh' --robot=go2"
    sleep 5
    say "[$variant] octomap + ARiADNE planner + interface + logger (reliable_range $rr m)"
    spawn "$LOGDIR/deploy_${variant}_planner.log" \
        "source '$ROS_SETUP'; source '$WS/install/setup.bash'; ros2 launch rl_planner exploration.launch.py \
         model_file:=${variant}.pth reliable_range:=$rr cloud_topic:=/lidar/points odom_topic:=/odom \
         run_name:=$variant out_dir:='$out' rviz:=false"
    if [[ "$DEPLOY_BAG" == 1 ]]; then
        spawn "$LOGDIR/deploy_${variant}_bag.log" "source '$ROS_SETUP'; cd '$out'; ros2 bag record -o bag_${variant} \
            /way_point /navigation_goal /nav_outcome /waypoint_outcome /cmd_vel /odom /projected_map /runtime"
    fi

    say "[$variant] running for up to ${DEPLOY_DURATION}s (stops early when exploration completes)"
    local t0=$SECONDS summary="$out/${variant}_summary.json"
    while (( SECONDS - t0 < DEPLOY_DURATION )); do
        sleep 10
        if [[ -f "$summary" ]] && grep -q '"completed": true' "$summary"; then say "[$variant] exploration completed"; break; fi
        if [[ -f "$summary" ]] && grep -q '"fell": true' "$summary"; then warn "[$variant] robot fell"; break; fi
    done
    cleanup
    [[ -f "$summary" ]] && cat "$summary" || warn "no summary written; check $LOGDIR/deploy_${variant}_*.log"
    sleep 5
}

stage_deploy() {
    [[ -d "$VM/scenes_usd" ]] || die "missing $VM/scenes_usd"
    for v in $DEPLOY_VARIANTS; do
        local ck
        case "$v" in
            original)  ck="$EXPL/model/pretrained/checkpoint.pth" ;;
            finetuned) ck="$EXPL/model/finetune_navaware/checkpoint.pth" ;;
            *) die "unknown variant $v" ;;
        esac
        [[ -f "$ck" ]] || { warn "skip $v: $ck missing"; continue; }
        if done_or_force "$RES/deploy/${v}_summary.json"; then say "deploy $v: done"; continue; fi
        [[ -n "$DEPLOY_SCENE" ]] || die "set DEPLOY_SCENE in run.env (scene USD, relative to $VM)"
        deploy_one "$v" "$ck"
    done
}

gz_srcs() {   # shell snippet: [conda env], ROS, the CMU env (Gazebo model paths of its worlds), rl_sar, this workspace
    local s
    # Start from a clean ROS environment. Spawned shells inherit this script's AMENT_PREFIX_PATH,
    # which already lists our workspace; the CMU / rl_sar setups then put CogniPlan_humble's own
    # `rl_planner` in front, and re-sourcing ours does not move an entry that is already present.
    s="unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH PYTHONPATH LD_LIBRARY_PATH \
GAZEBO_MODEL_PATH GAZEBO_PLUGIN_PATH GAZEBO_RESOURCE_PATH; $(conda_ros_prefix) source '$ROS_SETUP';"
    [[ -n "$CMU_ENV_DIR" ]] && s+=" source '$CMU_ENV_DIR/install/setup.bash';"
    echo "$s source '$RL_SAR_DIR/install/setup.bash'; source '$WS/install/setup.bash'"
}

set_sim_time() {   # the sim_reasan nodes cannot take --ros-args; switch their clock once they are up
    local n t0
    for n in "$@"; do
        t0=$SECONDS
        until timeout -k 2 10 ros2 param set --no-daemon "/$n" use_sim_time true </dev/null 2>/dev/null | grep -q successful; do
            (( SECONDS - t0 > 90 )) && { warn "could not set use_sim_time on /$n (it keeps wall time)"; break; }
            sleep 3
        done
    done
}

gz_died() {   # gzserver crashed (Gazebo Classic occasionally segfaults while loading a world)
    [[ -n "${GZ_LOG:-}" ]] && grep -q "\[gzserver-[0-9]*\]: process has died" "$GZ_LOG" 2>/dev/null
}

wait_loco_ready() {   # wait_loco_ready <timeout_s> <log of go2_bringup> [process group of that launch]
    local t0=$SECONDS v
    while (( SECONDS - t0 < $1 )); do
        if [[ -n "${3:-}" ]] && ! kill -0 -- "-$3" 2>/dev/null; then return 1; fi   # launch exited
        gz_died && return 1
        grep -q "Caught exception in launch" "$2" 2>/dev/null && return 1
        v=$(timeout -k 2 8 ros2 topic echo --no-daemon --once --qos-durability transient_local --qos-reliability reliable /loco_ready --field data </dev/null 2>/dev/null | head -1)
        [[ "${v,,}" == true ]] && return 0
        grep -q "bring-up state" "$2" 2>/dev/null && return 1      # failed / fallen
        sleep 3
    done
    return 1
}

gz_explore_t() {   # gz_explore_t <recorder dir> <t_sim at planner start>: sim seconds of exploration so far
    local t=""
    # the recorder's clock: from the first explorer waypoint (needs a ground-truth grid, else no er_timeline)
    [[ -f "$1/er_timeline.csv" ]] && t=$(awk -F, 'NR > 1 && $2 != "" {t = $2} END {print t}' "$1/er_timeline.csv")
    if [[ -z "$t" && -n "$2" && -f "$1/trajectory.csv" ]]; then
        t=$(tail -1 "$1/trajectory.csv" | awk -F, -v t0="$2" '{printf "%.1f", $1 - t0}')
    fi
    echo "$t"
}

gz_goal_dist() {   # distance (m) from the robot (/odom) to GZ_GOAL; empty if no odometry
    timeout -k 2 8 ros2 topic echo --no-daemon --once /odom --field pose.pose.position </dev/null 2>/dev/null | python3 -c '
import math, sys
d = {}
for line in sys.stdin:
    if ":" in line:
        k, v = line.split(":", 1)
        d[k.strip()] = float(v)
if "x" in d and "y" in d:
    dx, dy = d["x"] - float(sys.argv[1]), d["y"] - float(sys.argv[2])
    print("%.2f" % math.hypot(dx, dy))
' $GZ_GOAL
}

rays_ready() {   # what sim_reasan's ray node needs to turn the LiDAR into rays: TF odom <- base + /lidar/points
    # (The rays cannot be checked by value: they are distance / 3 m, so an empty world and the
    # node's initial value both read all 1.0.)
    # tf2_echo block-buffers stdout into a pipe and never prints anything there before the timeout,
    # so let it run to the timeout (it flushes on exit) and read its output from a file.
    local f ok
    f=$(mktemp)
    timeout -k 2 5 ros2 run tf2_ros tf2_echo odom base </dev/null >"$f" 2>&1 || true
    grep -q Translation "$f" && ok=1 || ok=0
    rm -f "$f"
    [[ $ok == 1 ]] || return 1
    timeout -k 2 8 ros2 topic echo --no-daemon --once /lidar/points --field header.frame_id </dev/null >/dev/null 2>&1
}

stage_gazebo() {
    if [[ "$GZ_LOCALHOST" == 1 ]]; then
        # 2026-12-21: after a suspend + move to another Wi-Fi, DDS participants kept their old-IP locators, every
        # topic stopped (sim stuck, 'Network is unreachable' from Gazebo) and the forest_fullmap run was lost
        export ROS_LOCALHOST_ONLY=1 GAZEBO_IP=127.0.0.1 IGN_IP=127.0.0.1 GAZEBO_MASTER_URI=http://127.0.0.1:11345
    fi
    [[ -n "$RL_SAR_DIR" && -f "$RL_SAR_DIR/install/setup.bash" ]] \
        || die "set RL_SAR_DIR to a built rl_sar checkout (deployment/gazebo/README.md)"
    [[ -f "$VM/sim_reasan/run_nodes.sh" ]] \
        || die "the REASAN ROS nodes come with vm_isaac (sim_reasan); none at $VM (set SIM_DIR)"
    if [[ -n "$CMU_ENV_DIR" && ! -f "$CMU_ENV_DIR/install/setup.bash" ]]; then
        die "CMU_ENV_DIR=$CMU_ENV_DIR has no install/setup.bash"
    fi
    if [[ -z "$CMU_ENV_DIR" && "$GZ_WORLD" != earth.world ]]; then
        warn "CMU_ENV_DIR unset: Gazebo may not find the meshes of $GZ_WORLD"
    fi
    if [[ -n "$GZ_GOAL" ]]; then
        read -r -a _goal <<< "$GZ_GOAL"
        [[ ${#_goal[@]} == 2 ]] || die "GZ_GOAL must be 'x y', got '$GZ_GOAL'"
    fi
    # processes of an earlier run that was killed before its cleanup finished would control the robot a
    # second time or keep writing into another run's result directory (both seen once)
    local stale
    stale=$(ps -eo pid=,args= | grep -E "[g]zserver |[r]l_sar/rl_sim|[g]azebo_bridge/(path|video)_recorder" || true)
    [[ -z "$stale" ]] || die "an earlier Gazebo run is still running, stop it first:
$stale"
    "$ROOT/deployment/sim/install.sh" "$VM" >/dev/null           # sim_reasan --robot go2 profile + ONNX
    "$ROOT/deployment/gazebo/install.sh" "$RL_SAR_DIR" ${CMU_ENV_DIR:+"$CMU_ENV_DIR"}

    local ck
    case "$GZ_VARIANT" in
        original)  ck="$EXPL/model/pretrained/checkpoint.pth" ;;
        finetuned) ck="$EXPL/model/finetune_navaware/checkpoint.pth" ;;
        *) die "unknown GZ_VARIANT '$GZ_VARIANT' (original | finetuned)" ;;
    esac
    [[ -f "$ck" ]] || die "missing explorer checkpoint $ck"
    cp "$ck" "$PLANNER_SRC/rl_planner/model/${GZ_VARIANT}.pth"
    ros_on; ws_build; ros_on

    local srcs out="${GZ_OUT_DIR:-$RES/gazebo}" name x y z planner=true
    srcs=$(gz_srcs)
    mkdir -p "$out"
    read -r x y z <<< "$GZ_SPAWN"
    if [[ "$GZ_DC_MOTOR" == auto ]]; then
        if [[ "$GZ_LOCO" == loco1 ]]; then GZ_DC_MOTOR="23.5,30"; else GZ_DC_MOTOR=""; fi
    fi
    name="${GZ_WORLD%.world}_${GZ_VARIANT}_${GZ_LOCO}"
    [[ "$GZ_COMMIT" == 1 ]] || name+="_nocommit"
    if [[ "$GZ_SUFFIX" == 1 ]]; then
        if [[ "$GZ_REACHABLE" == 1 ]]; then name+="_reach"; fi
        if [[ "$GZ_FALL_RECOVERY" != 0 ]]; then name+="_rec"; fi
        if [[ "$GZ_DIRECT_NAV" == 1 ]]; then name+="_direct"; fi
    fi
    if [[ -n "$GZ_NAME_TAG" ]]; then name+="_$GZ_NAME_TAG"; fi
    if [[ -n "$GZ_GOAL" ]]; then name="${GZ_WORLD%.world}_goal_${GZ_LOCO}"; planner=false; fi
    if [[ -n "$GZ_LOCO_TEST" ]]; then
        name="${GZ_WORLD%.world}_locotest_${GZ_LOCO}_s${GZ_LOCO_SEED}${GZ_DC_MOTOR:+_dc}"; planner=false
    fi
    local log="$LOGDIR/gazebo_${name}"

    say "[gazebo] world $GZ_WORLD, Go2 at ($x, $y, $z), gui=$GZ_GUI (logs ${log}_*.log)"
    GZ_LOG="${log}_gz.log"
    # a previous attempt of this run crashed gzserver with the chase camera on: retry without it
    if [[ "$GZ_VIDEO" == 1 && -f "$out/$name/.no_video" ]]; then
        warn "[gazebo] gzserver crashed last time with the chase camera; this attempt runs without video"
        GZ_VIDEO=0
    fi
    if [[ "$GZ_VIDEO" == 1 && -z "${DISPLAY:-}" ]]; then
        warn "[gazebo] GZ_VIDEO=1 but no DISPLAY: gzserver cannot render the chase camera; no video"
        GZ_VIDEO=0
    fi
    local chase_cam=false; [[ "$GZ_VIDEO" == 1 ]] && chase_cam=true
    [[ -n "$GZ_DC_MOTOR" ]] && say "[gazebo] joint torque clipped to the DC motor curve ($GZ_DC_MOTOR: saturation, velocity limit)"
    spawn "${log}_gz.log" "$srcs; export GO2_CHASE_CAM=$chase_cam RL_SAR_DC_MOTOR='$GZ_DC_MOTOR'; exec nice -n $GZ_NICE ros2 launch rl_sar gazebo.launch.py rname:=go2 world:=$GZ_WORLD gui:=$GZ_GUI \
        spawn_x:=$x spawn_y:=$y spawn_z:=$z params_file:='$ROOT/deployment/gazebo/gazebo_params.yaml'"
    wait_topic /odom 300 || die "no /odom from Gazebo; see ${log}_gz.log"
    wait_topic /velodyne_points 120 || die "no /velodyne_points; see ${log}_gz.log"

    # cmd_gate limits per locomotion. loco1: the range nav/filter were trained with on top of loco_1
    # (go2_nav_env: filter output clamped to 2.5, 1.5, 3.0, no rate limit; loco_1 trained with vx >= 0).
    # HIMLoco's limits (0.8 m/s, 2 rad/s2 ramp) made the nav heading loop lag ~0.8 s behind its commands
    # and the Go2 weaved (heading off the segment by >15 deg 2/3 of the time on straight sub-goal legs).
    local rl_policy vx_min vx_max vy_max wz_max acc_lin acc_yaw
    case "$GZ_LOCO" in
        loco1)   rl_policy=reasan_loco1; vx_min=0.0; vx_max=2.5; vy_max=1.5; wz_max=3.0; acc_lin=1000; acc_yaw=1000 ;;
        himloco) rl_policy=himloco; vx_min=-0.4; vx_max=0.8; vy_max=0.4; wz_max=0.8; acc_lin=1.0; acc_yaw=2.0 ;;
        *) die "unknown GZ_LOCO '$GZ_LOCO' (loco1 | himloco)" ;;
    esac
    vx_max=${GZ_VX_MAX:-$vx_max}; vy_max=${GZ_VY_MAX:-$vy_max}; wz_max=${GZ_WZ_MAX:-$wz_max}
    acc_lin=${GZ_ACCEL_LIN:-$acc_lin}; acc_yaw=${GZ_ACCEL_YAW:-$acc_yaw}
    say "[gazebo] cmd_gate: vx [$vx_min, $vx_max], vy +-$vy_max, wz +-$wz_max, accel $acc_lin m/s2, $acc_yaw rad/s2"
    say "[gazebo] rl_sim ($rl_policy) listening on /cmd_vel_loco"
    # rl_sim also reads the keyboard, so it gets a pseudo-terminal. RL_SAR_SIM_TIME_POLICY=1 (rl_sar overlay): the
    # policy steps every 20 ms of sim time; Gazebo runs at 0.2-0.4x real time here, so the stock wall-clock
    # 50 Hz loop would run it at 125-250 Hz of sim time (the robot then walks ~2x faster than commanded).
    # its status line is rewritten every control step; keep ~1 per second (the log sits on NTFS here)
    spawn "${log}_rl_sim.log" "$srcs; export RL_SAR_GO2_POLICY=$rl_policy RL_SAR_SIM_TIME_POLICY=1; nice -n $GZ_NICE script -qfec 'ros2 run rl_sar rl_sim --ros-args -r /cmd_vel:=/cmd_vel_loco' /dev/null \
        | tr '\\r' '\\n' | awk '!/RL Controller/ || (++n % 50 == 1)' "
    if [[ -z "$GZ_LOCO_TEST" ]]; then
        say "[gazebo] REASAN nodes (rays, nav, filter), switched to sim time"
        spawn "${log}_navnodes.log" "$SIM_REASAN_ENV; source '$ROS_SETUP'; $ORT_HOOK; exec nice -n $GZ_NICE '$VM/sim_reasan/run_nodes.sh' --robot=go2"
        set_sim_time ray_estimation_node navigation_node filter_node
    fi

    say "[gazebo] bridge + bring-up (cloud_relay, cmd_gate, go2_bringup)"
    local stack_args="model_file:=${GZ_VARIANT}.pth reliable_range:=$GZ_RELIABLE_RANGE vx_max:=$vx_max vx_min:=$vx_min vy_max:=$vy_max wz_max:=$wz_max \
        accel_lin:=$acc_lin accel_yaw:=$acc_yaw \
        commit_waypoint:=$([[ $GZ_COMMIT == 1 ]] && echo true || echo false) \
        frontier_reachable:=$([[ $GZ_REACHABLE == 1 ]] && echo true || echo false) \
        max_recoveries:=$GZ_FALL_RECOVERY \
        direct_nav:=$([[ $GZ_DIRECT_NAV == 1 ]] && echo true || echo false) \
        stall_window_s:=$GZ_STALL_S \
        run_name:=$name out_dir:='$out' rviz:=$GZ_GUI"
    spawn "${log}_stack.log" "$srcs; exec nice -n $GZ_NICE ros2 launch gazebo_bridge gazebo_stack.launch.py part:=bridge \
        planner:=$planner $stack_args"
    local stack_pg=${PGIDS[-1]}
    local recdir="$out/$name" gt="$ROOT/deployment/gazebo/gt/gt_${GZ_WORLD%.world}.npz" gt_arg=""
    # rcl rejects an empty override (-p gt:=), so pass gt only when this world has a ground-truth grid
    if [[ -f "$gt" ]]; then gt_arg="-p gt:='$gt'"; else gt=""; fi
    rm -f "$recdir"/frame_*.png "$recdir"/frame_*.npz "$recdir"/state_*.npz "$recdir"/path_final.png "$recdir"/path_progress.gif
    mkdir -p "$recdir"
    # which stack options this run used (names may carry no suffix, GZ_SUFFIX=0)
    printf '{"world": "%s", "spawn": "%s", "loco": "%s", "variant": "%s", "sim_budget_s": %s, "er_target": %s, "commit_waypoint": %s, "frontier_reachable": %s, "fall_recovery_max": %s, "direct_nav": %s, "stall_window_s": %s, "dc_motor": "%s", "started": "%s"}\n' \
        "$GZ_WORLD" "$GZ_SPAWN" "$GZ_LOCO" "$GZ_VARIANT" "$GZ_SIM_BUDGET" "$GZ_ER_TARGET" \
        "$([[ $GZ_COMMIT == 1 ]] && echo true || echo false)" "$([[ $GZ_REACHABLE == 1 ]] && echo true || echo false)" \
        "$GZ_FALL_RECOVERY" "$([[ $GZ_DIRECT_NAV == 1 ]] && echo true || echo false)" "$GZ_STALL_S" "$GZ_DC_MOTOR" "$(date '+%F %T')" \
        > "$recdir/run_config.json"
    spawn "${log}_recorder.log" "$srcs; exec nice -n $GZ_NICE ros2 run gazebo_bridge path_recorder --ros-args \
        -p use_sim_time:=true -p outdir:='$recdir' $gt_arg -p label:='Go2 Gazebo $GZ_WORLD, $name'"
    REC_PG=${PGIDS[-1]}
    if [[ "$GZ_VIDEO" == 1 ]]; then
        rm -f "$recdir/chase.mp4"
        spawn "${log}_video.log" "$srcs; exec nice -n $GZ_NICE ros2 run gazebo_bridge video_recorder --ros-args \
            -p use_sim_time:=true -p outdir:='$recdir' -p label:='$name'"
        VID_PG=${PGIDS[-1]}
    fi
    if [[ "$GZ_BAG" == 1 ]]; then
        spawn "${log}_bag.log" "$srcs; cd '$out'; ros2 bag record -o bag_${name}_$(date +%H%M%S) /way_point \
            /navigation_goal /nav_outcome /waypoint_outcome /cmd_vel /cmd_vel_loco /odom /projected_map /runtime \
            /estimated_rays /loco_ready /tf /tf_static"
    fi
    say "[gazebo] waiting for the Go2 to stand up and switch to navigation mode"
    if ! wait_loco_ready 900 "${log}_stack.log" "$stack_pg"; then
        gz_died && [[ "$GZ_VIDEO" == 1 ]] && touch "$recdir/.no_video"
        gz_died && die "gzserver crashed (segfault while loading; it happens now and then with Gazebo Classic), just rerun; see ${log}_gz.log"
        die "bring-up failed or the stack launch exited; see ${log}_stack.log and ${log}_rl_sim.log"
    fi
    say "[gazebo] Go2 ready"
    local tr=$SECONDS
    until [[ -n "$GZ_LOCO_TEST" ]] || rays_ready; do
        (( SECONDS - tr > 60 )) && die "REASAN ray inputs missing after 60 s (TF odom <- base or /lidar/points); see ${log}_stack.log"
        sleep 3
    done

    local planner_pg=""
    if [[ $planner == true ]]; then
        # only now: the planner must initialise on what a standing robot sees (see gazebo_stack.launch.py)
        say "[gazebo] octomap + ARiADNE+ ($GZ_VARIANT, reliable_range $GZ_RELIABLE_RANGE m) + interface + run_logger"
        # RL_PLANNER_DONE_DUMP_DIR: the planner state at 'Exploration Completed' goes to the run dir (state_*.npz)
        spawn "${log}_planner.log" "$srcs; export RL_PLANNER_DONE_DUMP_DIR='$recdir'; exec nice -n $GZ_NICE ros2 launch gazebo_bridge gazebo_stack.launch.py \
            part:=planner $stack_args"
        planner_pg=${PGIDS[-1]}
    fi
    local t_sim0; t_sim0=$(tail -1 "$recdir/trajectory.csv" 2>/dev/null | cut -d, -f1)
    [[ "$t_sim0" =~ ^[0-9.]+$ ]] || t_sim0=""

    local t0=$SECONDS
    if [[ -n "$GZ_LOCO_TEST" ]]; then
        local res="$out/loco_ab/${name}.json"; mkdir -p "$out/loco_ab"; rm -f "$res"
        say "[gazebo] locomotion stress test: ${GZ_LOCO_TEST}s sim of random training-range commands, seed $GZ_LOCO_SEED"
        spawn "${log}_stress.log" "$srcs; exec $ROS_PY '$ROOT/deployment/gazebo/loco_stress.py' --duration $GZ_LOCO_TEST \
            --seed $GZ_LOCO_SEED --out '$res'"
        local stress_pg=${PGIDS[-1]}
        while (( SECONDS - t0 < GZ_DURATION )) && [[ ! -f "$res" ]]; do
            sleep 10
            gz_died && { warn "[gazebo] gzserver crashed; see ${log}_gz.log"; break; }
            kill -0 -- "-$stress_pg" 2>/dev/null || break
            say "[gazebo] stress test: wall $((SECONDS - t0))s  $(tail -1 "$recdir/trajectory.csv" 2>/dev/null | cut -d, -f1,5 | sed 's/,/ s sim, /') m"
        done
        [[ -f "$res" ]] && cat "$res" || warn "no stress-test result; see ${log}_stress.log"
    elif [[ -n "$GZ_GOAL" ]]; then
        say "[gazebo] single goal ($GZ_GOAL) for up to ${GZ_DURATION}s"
        spawn "${log}_goal.log" "source '$ROS_SETUP'; $ROS_PY '$VM/sim_reasan/nodes/goal_control.py' --hold $GZ_GOAL"
        local dist="" reached=false fell=false
        while (( SECONDS - t0 < GZ_DURATION )); do
            sleep 10
            gz_died && { [[ "$GZ_VIDEO" == 1 ]] && touch "$recdir/.no_video"; warn "[gazebo] gzserver crashed; see ${log}_gz.log"; break; }
            if grep -q "bring-up state fallen" "${log}_stack.log" 2>/dev/null; then
                fell=true; warn "[gazebo] robot fell"; break
            fi
            dist=$(gz_goal_dist || true)
            say "[gazebo] t=$((SECONDS - t0))s  distance to goal ${dist:-?} m"
            if [[ -n "$dist" ]] && python3 -c "import sys; sys.exit(float(sys.argv[1]) >= 0.5)" "$dist"; then
                reached=true; break
            fi
        done
        printf '{"world": "%s", "goal": "%s", "reached": %s, "fell": %s, "final_dist_m": %s, "wall_s": %d}\n' \
            "$GZ_WORLD" "$GZ_GOAL" "$reached" "$fell" "${dist:-null}" $((SECONDS - t0)) | tee "$out/${name}.json"
    else
        local summary="$out/${name}_summary.json"
        say "[gazebo] exploring: up to ${GZ_SIM_BUDGET}s sim (0 = no limit), ER target $GZ_ER_TARGET, wall cap ${GZ_DURATION}s"
        local planner_died=false
        while (( SECONDS - t0 < GZ_DURATION )); do
            sleep 10
            gz_died && { [[ "$GZ_VIDEO" == 1 ]] && touch "$recdir/.no_video"; warn "[gazebo] gzserver crashed; see ${log}_gz.log"; break; }
            if [[ -f "$summary" ]] && grep -q '"completed": true' "$summary"; then say "[gazebo] exploration completed"; break; fi
            local te; te=$(gz_explore_t "$recdir" "$t_sim0")
            if [[ -f "$recdir/er.txt" ]]; then
                local er; er=$(cat "$recdir/er.txt")
                say "[gazebo] wall $((SECONDS - t0))s  sim ${te:-?}s  explored rate $er"
                if python3 -c "import sys; sys.exit(float(sys.argv[1]) < float(sys.argv[2]))" "$er" "$GZ_ER_TARGET"; then
                    say "[gazebo] explored rate $er >= $GZ_ER_TARGET"; break
                fi
            else
                say "[gazebo] wall $((SECONDS - t0))s  sim ${te:-?}s"
            fi
            if [[ "$GZ_SIM_BUDGET" != 0 && -n "$te" ]] \
                && python3 -c "import sys; sys.exit(float(sys.argv[1]) < float(sys.argv[2]))" "$te" "$GZ_SIM_BUDGET"; then
                say "[gazebo] sim budget ${GZ_SIM_BUDGET}s reached"; break
            fi
            # with fall recovery a tip-over is set upright by go2_bringup; only its final FALLEN ends the run
            if [[ "$GZ_FALL_RECOVERY" == 0 && -f "$summary" ]] && grep -q '"fell": true' "$summary"; then
                warn "[gazebo] robot fell"; break
            fi
            grep -q "bring-up state fallen" "${log}_stack.log" 2>/dev/null && { warn "[gazebo] robot fell"; break; }
            # the launch ends when rl_planner exits (exploration.launch.py on_exit): a crash, not a result
            kill -0 -- "-$planner_pg" 2>/dev/null || { warn "[gazebo] planner launch exited; see ${log}_planner.log"; planner_died=true; break; }
        done
        [[ -f "$summary" ]] && cat "$summary" || warn "no summary written; check ${log}_*.log"
    fi
    cleanup
    say "[gazebo] figures: $recdir/{path_final.png,path_progress.gif,frame_*.png$([[ $GZ_VIDEO == 1 ]] && echo ",chase.mp4")}, trajectory.csv$([[ -n $gt ]] && echo ", er_timeline.csv, recorder_summary.json (time to ER 50/80/90 %, ER at 60/120/300/600 s)")"
    if [[ "${planner_died:-false}" == true ]]; then
        warn "[gazebo] the planner died during exploration: run failed (exit 3; campaign.sh retries it)"
        return 3
    fi
}

stage_status() {
    check() { [[ -e "$2" ]] && echo "  [x] $1" || echo "  [ ] $1   ($2)"; }
    echo "Project 1 status ($RES):"
    check "setup: colcon build"           "$WS/install/setup.bash"
    check "step 4: 2D baseline"           "$RES/explorer_baseline_summary.csv"
    check "step 2: loco limits"           "$RES/loco_limits.yaml"
    check "step 3b: nav runs"             "$RES/nav_runs.csv"
    check "step 3c: outcome model"        "$RES/outcome_model.json"
    check "step 6: fine-tune finished"    "$RES/.finetune_done"
    check "step 6: 2D eval (navaware)"    "$RES/navaware_finetuned_summary.csv"
    for v in $DEPLOY_VARIANTS; do check "step 10/11: deploy $v" "$RES/deploy/${v}_summary.json"; done
    local gz
    for gz in "$RES"/gazebo/*_summary.json "$RES"/gazebo/*_goal.json; do
        [[ -e "$gz" ]] && echo "  [x] gazebo: $(basename "$gz")"
    done
    return 0
}

stage_test() {
    "$EXPL/download_maps.sh"
    local py="${TEST_PY:-python}"
    say "unit tests (CPU)"
    (cd "$EXPL" && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $py -m pytest -q -p no:cacheprovider tests)
    (cd "$LAB" && PYTHONPATH=go2_lidar PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $py -m pytest -q -p no:cacheprovider tests)
    (cd "$ROOT/deployment/interface" && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $py -m pytest -q -p no:cacheprovider test/test_interface_core.py)
    (cd "$BRIDGE_SRC" && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $py -m pytest -q -p no:cacheprovider test)
    (cd "$PLANNER_SRC" && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $py -m pytest -q -p no:cacheprovider test/test_blocked_mask.py test/test_waypoint_commit.py)
    if [[ -d "$VM" ]]; then
        "$ROOT/deployment/sim/install.sh" "$VM" >/dev/null
        (cd "$VM" && NAVIGATION_DIR="$LAB" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $py -m pytest -q -p no:cacheprovider \
            tests/test_go2_loco.py tests/test_go2_navigation_rays.py)
    else
        warn "skip vm_isaac tests: no vm_isaac at $VM"
    fi
}

stage_pack() {
    local out="${1:-$ROOT/../go2_exploration_untracked.tar}"
    say "packing git-ignored files the GPU machine needs -> $out"
    (cd "$ROOT" && tar -cf "$out" --exclude='__pycache__' \
        navigation/logs/rsl_rl/go2_lidar/*/model_*.pt \
        navigation/logs/rsl_rl/go2_lidar/*/exported/policy.pt \
        deployment/exploration_planner/src/rl_planner/rl_planner/model/checkpoint.pth \
        exploration/model/pretrained/checkpoint.pth \
        "$(realpath --relative-to="$ROOT" "$VM")" \
        deployment/sim/vm_isaac.patch \
        results/explorer_baseline* )
    ls -lh "$out"
    echo "on the GPU machine:  git clone <this repo> go2_exploration && cd go2_exploration && tar -xf go2_exploration_untracked.tar && ./run.sh"
}

# ----------------------------------------------------------------------------------- main
ALL=(setup loco nav fit finetune eval2d deploy)
stage="${1:-all}"
case "$stage" in
    all) for s in "${ALL[@]}"; do "stage_$s"; done; stage_status ;;
    setup|loco|nav|fit|finetune|eval2d|deploy|gazebo|status|test) "stage_$stage" ;;
    pack) shift; stage_pack "$@" ;;
    -h|--help|help) sed -n '2,30p' "$0" ;;
    *) die "unknown stage '$stage' (./run.sh help)" ;;
esac
