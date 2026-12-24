#!/usr/bin/env bash
# Unattended Gazebo exploration campaign: `./run.sh gazebo` once per entry, one after the other.
#
#   deployment/gazebo/campaign.sh [entries.txt]
#
# Entry line: <world> <loco> <sim_budget_s> [spawn_x spawn_y spawn_z [tag [subdir]]]     (# comments allowed)
#   tag     appended to the run name as _<tag> (several spawns of one world in one campaign)
#   subdir  results go to results/gazebo/<subdir>/ instead of results/gazebo/
# Default entries: CAMPAIGN_ENTRIES below. Environment as for ./run.sh gazebo (ROS_CONDA_ENV, RL_SAR_DIR,
# CMU_ENV_DIR, ... from run.env), plus
#   CAMPAIGN_ER_TARGET   stop a run early at this explored rate (default 0.95)
#   CAMPAIGN_RETRIES     extra attempts when a run fails before/while exploring (bring-up, Gazebo crash) (2;
#                        loco_1 flips at RL entry in ~2/7 bring-ups)
#   CAMPAIGN_FORCE=1     redo entries already marked done
#
# Each finished run leaves results/gazebo/campaign/<name>.done; a re-start skips those (resume after a
# reboot). After every run results/gazebo/campaign/campaign.csv is rebuilt from the recorder / run_logger
# summaries. Log: results/logs/campaign.log (per-run detail stays in results/logs/run.log).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

CAMPAIGN_ENTRIES="
# spawn = the region's far end (gt/far_spawn.py), same rule for every region
# indoor_bounded: cut back to x <= 35 on 2026-12-20 (828 m2 GT; was 1278 m2 with the east part, spawn 73.93 -7.78).
# The cut region is a loop of two corridors, where 'farthest from the centre' falls mid-corridor (23.13 18.62);
# at the user's request its spawn is the walkable cell nearest the region's top-left corner instead
indoor_bounded.world loco1   3600    -0.07 45.82 0.51
# indoor_bounded.world himloco 600     # HIMLoco reference (dropped 2026-12-16; loco_1 is the stack)
tunnel_bounded.world loco1   3600    165.81 -232.82 0.50   # south strip of the tunnel map (campaign_regions.txt)
forest_bounded.world loco1   3600    -36.20 38.89 0.51
"
ER_TARGET="${CAMPAIGN_ER_TARGET:-0.95}"
RETRIES="${CAMPAIGN_RETRIES:-2}"
OUT="$ROOT/results/gazebo/campaign"
LOG="$ROOT/results/logs/campaign.log"
mkdir -p "$OUT" "$(dirname "$LOG")"

say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

entries() {
    if [[ -n "${1:-}" ]]; then cat "$1"; else echo "$CAMPAIGN_ENTRIES"; fi | sed 's/#.*//' | awk 'NF >= 3'
}

table() {   # campaign.csv from every <name>/recorder_summary.json (+ run_logger <name>_summary.json)
    python3 - "$ROOT/results/gazebo" "$OUT/campaign.csv" <<'EOF'
import csv, glob, json, os, sys
root, out = sys.argv[1], sys.argv[2]
rows = []
for done in sorted(glob.glob(os.path.join(root, "campaign", "*.done"))):
    name = os.path.basename(done)[:-5]
    rundir = open(done).read().strip() or os.path.join(root, name)   # .done holds the run dir (or is empty)
    rec = os.path.join(rundir, "recorder_summary.json")
    if not os.path.exists(rec):
        continue
    r = json.load(open(rec))
    s = {}
    logger = os.path.join(os.path.dirname(rundir), f"{name}_summary.json")
    if os.path.exists(logger):
        s = json.load(open(logger))
    row = {"run": name, "dir": os.path.relpath(rundir, root), "explore_s": r.get("explore_s"), "er_final": r.get("explored_rate"),
           "travel_m": r.get("travel_m"), "wall_s": r.get("wall_s")}
    for k, v in (r.get("t_to_er") or {}).items():
        row[f"t_to_er_{k}"] = v
    for k, v in (r.get("er_at_s") or {}).items():
        row[f"er_at_{k}s"] = v
    oc = s.get("subgoal_outcomes", {})
    row.update({"subgoals_reached": oc.get("reached"), "subgoals_blocked": oc.get("blocked"),
                "subgoals_timeout": oc.get("timeout"), "fell": s.get("fell"), "completed": s.get("completed")})
    rows.append(row)
if rows:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"{out}: {len(rows)} run(s)")
EOF
}

say "=== campaign start (ER target $ER_TARGET, retries $RETRIES) ==="
while read -r world loco budget sx sy sz tag subdir; do
    variant="${GZ_VARIANT:-original}"
    name="${world%.world}_${variant}_${loco}"
    [[ "${GZ_COMMIT:-1}" == 1 ]] || name+="_nocommit"
    if [[ "${GZ_SUFFIX:-1}" == 1 ]]; then
        if [[ "${GZ_REACHABLE:-0}" == 1 ]]; then name+="_reach"; fi
        if [[ "${GZ_FALL_RECOVERY:-0}" != 0 ]]; then name+="_rec"; fi
        if [[ "${GZ_DIRECT_NAV:-0}" == 1 ]]; then name+="_direct"; fi
    fi
    [[ -n "${tag:-}" ]] && name+="_$tag"
    outdir="$ROOT/results/gazebo${subdir:+/$subdir}"
    rundir="$outdir/$name"
    if [[ -f "$OUT/$name.done" && "${CAMPAIGN_FORCE:-0}" != 1 ]]; then
        say "skip $name (done)"
        continue
    fi
    spawn="${sx:-0} ${sy:-0} ${sz:-0.5}"
    wall_cap=$(( budget * 12 + 1200 ))    # Gazebo here runs at >= ~0.1x real time
    ok=false
    for attempt in $(seq 0 "$RETRIES"); do
        say "run $name: world $world, loco $loco, budget ${budget}s sim, spawn ($spawn), attempt $((attempt + 1))"
        rm -f "$rundir/recorder_summary.json"     # a stale one must not count as success
        GZ_WORLD="$world" GZ_LOCO="$loco" GZ_SIM_BUDGET="$budget" GZ_ER_TARGET="$ER_TARGET" GZ_DURATION="$wall_cap" \
            GZ_SPAWN="$spawn" GZ_GOAL="" GZ_NAME_TAG="${tag:-}" GZ_OUT_DIR="$outdir" timeout -k 60 $(( wall_cap + 1800 )) ./run.sh gazebo </dev/null >>"$LOG" 2>&1
        rc=$?
        summ="$rundir/recorder_summary.json"
        if [[ $rc == 0 && -f "$summ" ]]; then
            # a fall before the explorer's first waypoint is a bring-up failure, not an exploration result
            if python3 -c "import json,sys; sys.exit(not json.load(open(sys.argv[1])).get('explore_s'))" "$summ"; then
                ok=true; break
            fi
            say "run $name ended before exploration started (fall during bring-up): retry"
            rm -f "$summ"
            sleep 20; continue
        fi
        say "run $name failed (exit $rc)"
        sleep 20
    done
    if $ok; then
        echo "$rundir" > "$OUT/$name.done"
        say "done $name: $(tr -d '\n' < "$rundir/recorder_summary.json" | tr -s ' ')"
    else
        say "giving up on $name"
    fi
    table | tee -a "$LOG"
done < <(entries "${1:-}")
say "=== campaign end ==="
