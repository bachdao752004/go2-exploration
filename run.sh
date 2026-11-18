#!/usr/bin/env bash
# Project 1 pipeline on the GPU machine (RTX 5090). One entry point:
#
#   ./run.sh            # everything, in order; finished stages are skipped (outputs exist)
#   ./run.sh <stage>    # one stage: setup | loco | nav | fit | finetune | eval2d | deploy | status | test | pack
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
#   status    what is done / missing
#   test      CPU unit tests (no Isaac)
#   pack      tar what git does not carry (checkpoints, vm_isaac incl. scenes) for scp — private, never push
#
# Everything machine-specific is an environment variable (defaults below); put overrides in
# ./run.env (sourced if present), e.g.  ISAACSIM_ENV=isaac_sim  DEPLOY_SCENE=...
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[[ -f "$ROOT/run.env" ]] && source "$ROOT/run.env"
[[ -n "${GO2_USD_PATH:-}" ]] && export GO2_USD_PATH   # read by the vm_isaac Go2 controller

# ----------------------------------------------------------------------------------- settings
ISAACLAB_ENV="${ISAACLAB_ENV:-env_p1}"                # Isaac Lab 2.3.2 env for training/eval (created by setup)
ISAACLAB_BASE_ENV="${ISAACLAB_BASE_ENV:-isaac_lab}"   # existing Isaac Lab env to clone from
ISAACSIM_ENV="${ISAACSIM_ENV:-env_reasan}"            # env that runs vm_isaac/main.py (Isaac Sim 5.1)
ISAACSIM_ROS_LIB="${ISAACSIM_ROS_LIB:-}"              # Isaac's ros2 bridge humble/lib (auto-detected if empty)
ROS_SETUP="${ROS_SETUP:-/opt/ros/humble/setup.bash}"
ROS_PY="${ROS_PY:-python3}"                           # system python 3.10 used by ROS nodes
NUM_ENVS_LOCO="${NUM_ENVS_LOCO:-64}"
NUM_ENVS_NAV="${NUM_ENVS_NAV:-256}"
NAV_RUNS="${NAV_RUNS:-6000}"
FINETUNE_CONFIG="${FINETUNE_CONFIG:-configs/finetune_navaware.json}"
DEPLOY_SCENE="${DEPLOY_SCENE:-scenes_usd/vmo_6th_floor/vmo_6th_floor.usd}"   # relative to vm_isaac
DEPLOY_DURATION="${DEPLOY_DURATION:-900}"             # wall seconds per closed-loop run
DEPLOY_HEADLESS="${DEPLOY_HEADLESS:-true}"
DEPLOY_VARIANTS="${DEPLOY_VARIANTS:-original finetuned}"
DEPLOY_BAG="${DEPLOY_BAG:-0}"
ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"; export ROS_DOMAIN_ID

EXPL="$ROOT/exploration"
LAB="$ROOT/navigation"
VM="${VM_ISAAC_DIR:-$ROOT/deployment/isaacsim/vm_isaac}"   # vm_isaac is NOT in git (internal); see deployment/vm_isaac_go2
WS="$ROOT/deployment/ros_ws"
PLANNER_SRC="$ROOT/deployment/ros_planner/ARiADNE-ROS-Planner-humble/src/rl_planner"
RES="$ROOT/results"
LOGDIR="$RES/logs"
mkdir -p "$RES" "$LOGDIR"

# ----------------------------------------------------------------------------------- helpers
c_g=$'\e[32m'; c_y=$'\e[33m'; c_r=$'\e[31m'; c_0=$'\e[0m'
say()  { echo "${c_g}[run]${c_0} $*"; }
warn() { echo "${c_y}[run] WARNING:${c_0} $*"; }
die()  { echo "${c_r}[run] ERROR:${c_0} $*" >&2; exit 1; }
done_or_force() { [[ "${FORCE:-0}" != 1 ]] && for f in "$@"; do [[ -e "$f" ]] || return 1; done; }

conda_on() {
    command -v conda >/dev/null || die "conda not found"
    eval "$(conda shell.bash hook)"
    conda activate "$1" || die "conda env '$1' not found (set ${2:-the env variable} in run.env)"
}
ros_on() {
    [[ -f "$ROS_SETUP" ]] || die "ROS 2 Humble not found at $ROS_SETUP"
    set +u; source "$ROS_SETUP"; [[ -f "$WS/install/setup.bash" ]] && source "$WS/install/setup.bash"
}
json_get() { python3 -c "import json,sys; d=json.load(open(sys.argv[1])); k=sys.argv[2].split('.'); [d:=d[x] for x in k]; print(d)" "$@"; }

PGIDS=()
spawn() {   # spawn <logfile> <cmd...>  -- own process group so cleanup kills the whole tree
    local log="$1"; shift
    setsid bash -c "$*" >"$log" 2>&1 &
    PGIDS+=($!)
}
cleanup() {
    for pg in "${PGIDS[@]}"; do kill -INT -- "-$pg" 2>/dev/null || true; done
    sleep 3
    for pg in "${PGIDS[@]}"; do kill -KILL -- "-$pg" 2>/dev/null || true; done
    PGIDS=()
}
trap cleanup EXIT INT TERM

# ----------------------------------------------------------------------------------- stages
stage_setup() {
    say "checking files that git does not carry"
    local missing=0
    for f in "$LAB"/logs/rsl_rl/go2_lidar/{loco_1/model_9998.pt,filter_1/model_19998.pt,nav_1/model_9999.pt} \
             "$LAB"/logs/rsl_rl/go2_lidar/{loco_1,filter_1,nav_1}/exported/policy.pt \
             "$PLANNER_SRC/rl_planner/model/checkpoint.pth"; do
        [[ -f "$f" ]] || { warn "missing $f"; missing=1; }
    done
    if [[ -d "$VM" ]]; then
        "$ROOT/deployment/vm_isaac_go2/install.sh" "$VM"      # Go2 controller + sim_reasan go2 profile
        [[ -d "$VM/scenes_usd" ]] || warn "missing $VM/scenes_usd (needed only for deploy)"
    else
        warn "no vm_isaac at $VM (set VM_ISAAC_DIR); needed only for deploy"
    fi
    [[ $missing == 0 ]] || die "copy the missing files (on the source machine: ./run.sh pack, then scp + untar)"
    mkdir -p "$EXPL/model/ariadne_ros"
    [[ -f "$EXPL/model/ariadne_ros/checkpoint.pth" ]] || cp "$PLANNER_SRC/rl_planner/model/checkpoint.pth" "$EXPL/model/ariadne_ros/"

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
    say "colcon build (interface, rl_planner) -> $WS"
    mkdir -p "$WS"
    (cd "$WS" && colcon build --base-paths "$ROOT/deployment/interface" "$PLANNER_SRC" > "$LOGDIR/colcon.log" 2>&1) \
        || die "colcon build failed, see $LOGDIR/colcon.log"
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
    [[ -f "$ck" ]] || cp "$EXPL/model/ariadne_ros/checkpoint.pth" "$ck"   # otherwise: resume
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
        (cd "$EXPL" && python eval_driver.py --ckpt model/ariadne_ros/checkpoint.pth --methods drl_guard,nearest,utility \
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
    until timeout 5 ros2 topic echo --once "$1" >/dev/null 2>&1; do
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
    (cd "$WS" && colcon build --base-paths "$ROOT/deployment/interface" "$PLANNER_SRC" > "$LOGDIR/colcon.log" 2>&1) \
        || die "colcon build failed"
    ros_on

    say "[$variant] Isaac Sim (vm_isaac Go2, scene $DEPLOY_SCENE)"
    local isaac_lib
    isaac_lib=$( (conda_on "$ISAACSIM_ENV" ISAACSIM_ENV >/dev/null; detect_isaac_ros_lib) )
    [[ -n "$isaac_lib" ]] || warn "Isaac ros2 bridge lib not found; set ISAACSIM_ROS_LIB if DDS fails"
    spawn "$LOGDIR/deploy_${variant}_isaac.log" \
        "source '$ROS_SETUP'; export LD_LIBRARY_PATH='$isaac_lib':\$LD_LIBRARY_PATH; eval \"\$(conda shell.bash hook)\"; \
         conda activate '$ISAACSIM_ENV'; cd '$VM'; python main.py --set active.family=go2 --set active.version=reasan \
         --set scene.usd_path='$DEPLOY_SCENE' --set simulation.headless=$DEPLOY_HEADLESS"
    say "[$variant] waiting for /odom and /lidar/points from Isaac Sim (up to 10 min)"
    wait_topic /odom 600 || die "no /odom from Isaac Sim; see $LOGDIR/deploy_${variant}_isaac.log"
    wait_topic /lidar/points 120 || die "no /lidar/points; see $LOGDIR/deploy_${variant}_isaac.log"

    say "[$variant] REASAN nodes (rays, nav, filter)"
    spawn "$LOGDIR/deploy_${variant}_reasan.log" "source '$ROS_SETUP'; '$VM/sim_reasan/run_nodes.sh' --robot=go2"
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
            original)  ck="$EXPL/model/ariadne_ros/checkpoint.pth" ;;
            finetuned) ck="$EXPL/model/finetune_navaware/checkpoint.pth" ;;
            *) die "unknown variant $v" ;;
        esac
        [[ -f "$ck" ]] || { warn "skip $v: $ck missing"; continue; }
        if done_or_force "$RES/deploy/${v}_summary.json"; then say "deploy $v: done"; continue; fi
        deploy_one "$v" "$ck"
    done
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
}

stage_test() {
    local py="${TEST_PY:-python}"
    say "unit tests (CPU)"
    (cd "$EXPL" && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $py -m pytest -q -p no:cacheprovider tests)
    (cd "$LAB" && PYTHONPATH=go2_lidar PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $py -m pytest -q -p no:cacheprovider tests)
    (cd "$ROOT/deployment/interface" && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $py -m pytest -q -p no:cacheprovider test/test_interface_core.py)
    (cd "$PLANNER_SRC" && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $py -m pytest -q -p no:cacheprovider test/test_blocked_mask.py)
    if [[ -d "$VM" ]]; then
        "$ROOT/deployment/vm_isaac_go2/install.sh" "$VM" >/dev/null
        (cd "$VM" && NAVIGATION_DIR="$LAB" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 $py -m pytest -q -p no:cacheprovider \
            tests/test_go2_loco.py tests/test_sim_reasan_go2.py)
    else
        warn "skip vm_isaac tests: no vm_isaac at $VM"
    fi
}

stage_pack() {
    local out="${1:-$ROOT/../1_project_untracked.tar}"
    say "packing git-ignored files the GPU machine needs -> $out"
    (cd "$ROOT" && tar -cf "$out" --exclude='__pycache__' \
        navigation/logs/rsl_rl/go2_lidar/*/model_*.pt \
        navigation/logs/rsl_rl/go2_lidar/*/exported/policy.pt \
        deployment/ros_planner/ARiADNE-ROS-Planner-humble/src/rl_planner/rl_planner/model/checkpoint.pth \
        exploration/model/ariadne_ros/checkpoint.pth \
        "$(realpath --relative-to="$ROOT" "$VM")" \
        results/explorer_baseline* )
    ls -lh "$out"
    echo "on the GPU machine:  git clone <this repo> 1_project && cd 1_project && tar -xf 1_project_untracked.tar && ./run.sh"
}

# ----------------------------------------------------------------------------------- main
ALL=(setup loco nav fit finetune eval2d deploy)
stage="${1:-all}"
case "$stage" in
    all) for s in "${ALL[@]}"; do "stage_$s"; done; stage_status ;;
    setup|loco|nav|fit|finetune|eval2d|deploy|status|test) "stage_$stage" ;;
    pack) shift; stage_pack "$@" ;;
    -h|--help|help) sed -n '2,30p' "$0" ;;
    *) die "unknown stage '$stage' (./run.sh help)" ;;
esac
