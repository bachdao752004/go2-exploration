#!/usr/bin/env bash
# A/B locomotion stress test: the same random training-range command sequences (seeds) with and without the
# DC motor torque-speed curve in the Gazebo joint controller (GZ_DC_MOTOR), arms interleaved per seed.
#
#   deployment/gazebo/loco_ab.sh [n_seeds] [sim_s_per_session]     (environment as for ./run.sh gazebo)
#
# Per session: ./run.sh gazebo with GZ_LOCO_TEST on flat_eval.world (deployment/gazebo/loco_stress.py) until a
# fall or sim_s of walking. A failed bring-up (loco_1 flipping at RL entry) is logged and retried (up to 3
# attempts). Results: results/gazebo/loco_ab/*.json, bringup.csv, summary.txt; log results/logs/loco_ab.log.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
N="${1:-5}"
DUR="${2:-240}"
DC="${LOCO_AB_DC:-23.5,30}"
OUT="$ROOT/results/gazebo/loco_ab"
LOG="$ROOT/results/logs/loco_ab.log"
mkdir -p "$OUT" "$(dirname "$LOG")"
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
[[ -f "$OUT/bringup.csv" ]] || echo "arm,seed,attempt,bringup_ok" > "$OUT/bringup.csv"

say "=== loco A/B: $N seeds x ${DUR}s sim, A = URDF effort limits only, B = DC motor $DC ==="
for seed in $(seq 1 "$N"); do
    for arm in A B; do
        dc=""; [[ $arm == B ]] && dc="$DC"
        name="flat_eval_locotest_loco1_s${seed}${dc:+_dc}"
        if [[ -f "$OUT/$name.json" ]]; then say "skip $name (done)"; continue; fi
        for attempt in 1 2 3; do
            say "run arm $arm seed $seed attempt $attempt"
            GZ_WORLD=flat_eval.world GZ_LOCO_TEST="$DUR" GZ_LOCO_SEED="$seed" GZ_DC_MOTOR="$dc" GZ_VIDEO=0 GZ_GUI=false \
                GZ_DURATION=$((DUR * 8 + 600)) timeout -k 60 $((DUR * 8 + 1200)) ./run.sh gazebo >> "$LOG" 2>&1
            sleep 5
            if ps -eo comm | grep -qxE "gzserver|rl_sim"; then
                say "gzserver/rl_sim still running after $name: stopping (a second controller would mix the results)"
                exit 3
            fi
            if [[ -f "$OUT/$name.json" ]]; then
                echo "$arm,$seed,$attempt,1" >> "$OUT/bringup.csv"
                say "done $name: $(tr -d '\n ' < "$OUT/$name.json")"
                break
            fi
            if grep -q "bring-up failed" <(tail -40 "$LOG"); then
                echo "$arm,$seed,$attempt,0" >> "$OUT/bringup.csv"
                say "bring-up failed ($name attempt $attempt)"
            else
                say "run failed without a result ($name attempt $attempt)"
            fi
            sleep 20
        done
        sleep 20
    done
done

python3 - "$OUT" <<'EOF' | tee "$OUT/summary.txt" | tee -a "$LOG"
import csv, glob, json, os, sys
out = sys.argv[1]
for arm, dc in (("A (URDF effort limits)", False), ("B (DC motor curve)", True)):
    runs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(out, "*.json")))
            if p.endswith("_dc.json") == dc]
    walk = sum(r["walk_s"] for r in runs); dist = sum(r["dist_m"] for r in runs); falls = sum(r["fell"] for r in runs)
    bu = [r for r in csv.DictReader(open(os.path.join(out, "bringup.csv"))) if (r["arm"] == "B") == dc]
    bf = sum(r["bringup_ok"] == "0" for r in bu)
    print(f"{arm}: {len(runs)} sessions, {walk:.0f} s sim walking, {dist:.0f} m, falls {falls} "
          f"({falls / max(dist, 1) * 1000:.2f} per km), bring-up flips {bf}/{len(bu)}")
    for r in runs:
        print(f"    seed {r['seed']}: {'FELL' if r['fell'] else 'ok  '} after {r['walk_s']:6.1f} s, {r['dist_m']:6.1f} m")
EOF
say "=== loco A/B end ==="
