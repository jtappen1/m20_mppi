#!/usr/bin/env bash
# Scripted end-to-end run in the MuJoCo sim: start the sim headless, start rl_deploy,
# stand up (z), start RL control (c), optionally inject a fault, then lie down (x).
# Prints a summary: guard trips, clamps, state transitions, robot posture, sim health.
#
# Usage:  src/M20_sdk_deploy/scripts/sim_test.sh [fault] [rl_seconds]
#   fault       none (default) | policy_nan@3 | policy_inf@3 | policy_ramp@3 | tilt35@3 | tilt50@3
#               | noise1@3 (constant noise std) | noiseramp0.5@3 (std grows 0.5/s)
#               ("@3" = seconds after RL control starts; see include/utils/fault_injection.hpp)
#   rl_seconds  how long to stay in RL control before lying down (default 10)
#
# Uses its own ROS domain (77) and stream port (8091) so it doesn't disturb a sim you
# have running. Watch it live with: ssh -L 8091:localhost:8091 <host>, open localhost:8091.
# Needs a build with fault injection for faults (the default x86 build has it).
#
# Set SIM_TEST_VIDEO=/path/run.mp4 to record the run with an overlay (record_stream.py).
# Clip and stop limits come from the environment (SDK_ACTION_CLIP=1 ..., see
# include/utils/policy_monitor.hpp), so they can be changed per run without rebuilding.

set -u
FAULT="${1:-none}"
RL_SECONDS="${2:-10}"
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PORT="${SIM_TEST_PORT:-8091}"
OUT="$(mktemp -d /tmp/sim_test.XXXXXX)"

set +u  # ROS setup scripts read unset variables
source /opt/ros/humble/setup.bash
source "$WS/install/setup.bash"
set -u
export ROS_DOMAIN_ID="${SIM_TEST_DOMAIN:-77}"
export SDK_SIM_STREAM=1 SDK_SIM_STREAM_PORT="$PORT"
if [ "$FAULT" != "none" ]; then export SDK_FAULT_INJECT="$FAULT"; else unset SDK_FAULT_INJECT; fi

REC_PID=""
cleanup() { kill "$SIM_PID" "$SAMPLER_PID" $REC_PID 2>/dev/null; wait 2>/dev/null; }
trap cleanup EXIT

python3 "$WS/src/M20_sdk_deploy/interface/robot/simulation/mujoco_simulation_ros2.py" > "$OUT/sim.log" 2>&1 &
SIM_PID=$!
for _ in $(seq 50); do curl -sf "localhost:$PORT/status.json" >/dev/null && break; sleep 0.2; done

# Sample posture once a second.
( while true; do curl -sf "localhost:$PORT/status.json" && echo; sleep 1; done ) > "$OUT/status.jsonl" 2>/dev/null &
SAMPLER_PID=$!

if [ -n "${SIM_TEST_VIDEO:-}" ]; then
  python3 "$WS/src/M20_sdk_deploy/scripts/record_stream.py" --port "$PORT" --out "$SIM_TEST_VIDEO" \
    --label "${SIM_TEST_LABEL:-fault: $FAULT}" --log "$OUT/rl.log" > "$OUT/record.log" 2>&1 &
  REC_PID=$!
  sleep 1
fi

echo "fault: $FAULT   rl_seconds: $RL_SECONDS   logs: $OUT"
# Keys: z (stand) at 3 s, c (RL) at 9 s, x (lie down) after RL_SECONDS, then wait for lie-down.
( sleep 3; printf z; sleep 6; printf c; sleep "$RL_SECONDS"; printf x; sleep 6 ) \
  | timeout $((3 + 6 + RL_SECONDS + 8)) script -qfc "ros2 run m20_sdk_deploy rl_deploy" /dev/null \
  > "$OUT/rl.log" 2>&1
sleep 1
if [ -n "$REC_PID" ]; then
  kill -INT "$REC_PID" 2>/dev/null; wait "$REC_PID" 2>/dev/null; REC_PID=""
  echo "video: $SIM_TEST_VIDEO"; tail -1 "$OUT/record.log" | sed 's/^/  /'
fi

echo
echo "== state transitions"
grep -a -- "------------>" "$OUT/rl.log" | tr -d '\r' | sed 's/^/  /'
echo "== PolicyMonitor"
grep -a "PolicyMonitor\]\|action clip" "$OUT/rl.log" | tr -d '\r' | sed 's/^/  /'
grep -aq "PolicyMonitor\] .*STOP" "$OUT/rl.log" || echo "  no stop"
echo "== CommandGuard"
grep -a "TRIP:" "$OUT/rl.log" | tr -d '\r' | sed 's/^/  /' || true
grep -aq "TRIP:" "$OUT/rl.log" || echo "  no trip"
echo "  clamp reports: $(grep -ac 'CommandGuard\] clamped' "$OUT/rl.log")"
grep -a "CommandGuard\] clamped" "$OUT/rl.log" | tr -d '\r' | head -3 | sed 's/^/    /'
echo "== policy action stats"
grep -a -A16 "M20PolicyRunner\] .*policy steps" "$OUT/rl.log" | tr -d '\r' | sed 's/^/  /' | head -17
echo "== robot (sampled once a second)"
python3 - "$OUT/status.jsonl" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
if not rows:
    print("  no samples"); sys.exit()
tilt = max(max(abs(r["roll_deg"]), abs(r["pitch_deg"])) for r in rows)
torque = max(r["max_abs_torque"] for r in rows)
last = rows[-1]
print(f"  samples {len(rows)}, sim time {last['sim_time']:.1f} s, final base height {last['base_height']:.2f} m")
print(f"  max tilt {tilt:.1f} deg, max |torque| {torque:.1f} Nm, final real-time {100 * (last['real_time_factor'] or 0):.0f}%")
EOF
echo "== sim"
if grep -q "Traceback" "$OUT/sim.log" && ! grep -q "ExternalShutdownException" "$OUT/sim.log"; then
  echo "  SIM CRASHED:"; grep -A3 "Error" "$OUT/sim.log" | tail -4 | sed 's/^/    /'
else
  echo "  ok (ran to the end)"
fi
