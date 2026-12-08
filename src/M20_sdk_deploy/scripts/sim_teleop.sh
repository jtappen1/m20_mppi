#!/usr/bin/env bash
# Open the MuJoCo sim, rl_deploy and the Xbox teleop together in one tmux session.
#
#   +---------------------+---------------------+
#   | 0  MuJoCo sim       | 1  rl_deploy        |
#   +---------------------+---------------------+
#   | 2  xbox_teleop.py                         |
#   +-------------------------------------------+
#
# Usage:  src/M20_sdk_deploy/scripts/sim_teleop.sh [--flat] [--stream] [--stand-roll] [-- teleop args]
#   --flat      use mujoco_simulation_ros2_flat.py (flat ground)
#   --stand-roll enable the flat-sim standing wheel-speed topic (localhost domain 93)
#   --stream    serve the sim view in a browser (SDK_SIM_STREAM=1, port 8080) instead of a window
#   -- ...      anything after -- goes to xbox_teleop.py, e.g. -- --max-x 0.7 --max-yaw 0.7 (defaults are the training max: 2.0 / 1.0 / 2.0)
#   stop        stop everything: zero the teleop command, then close the session
#
# rl_deploy must be built with kGamepad (main.cpp) for the Xbox controller to work.
# Each pane keeps a shell after its program exits, so you can read errors or rerun with Up + Enter.
# Detach with Ctrl-b d, reattach with: tmux attach -t m20sim

set -euo pipefail
SESSION=m20sim
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SIM=mujoco_simulation_ros2.py
SIM_ENV=""
TELEOP_ARGS=""
DEPLOY_ARGS=""
ROS_ENV="ROS_DOMAIN_ID=1"

if [ "${1:-}" = stop ]; then
    if tmux has-session -t "$SESSION" 2>/dev/null; then
        tmux send-keys -t "$SESSION:0.2" C-c   # teleop sends zero velocity on Ctrl+C
        sleep 1
        tmux kill-session -t "$SESSION"
        echo "stopped $SESSION"
    else
        echo "no $SESSION session running"
    fi
    exit 0
fi

while [ $# -gt 0 ]; do
    case "$1" in
        --flat)   SIM=mujoco_simulation_ros2_flat.py ;;
        --stand-roll)
            SIM=mujoco_simulation_ros2_flat.py
            DEPLOY_ARGS="--ros-args -p sim_stand_roll:=true"
            ROS_ENV="ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=93"
            ;;
        --stream) SIM_ENV="SDK_SIM_STREAM=1 " ;;
        --)       shift; TELEOP_ARGS="$*"; break ;;
        -h|--help) sed -n '2,19p' "$0"; exit 0 ;;
        *) echo "unknown option: $1 (see --help)"; exit 1 ;;
    esac
    shift
done

if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "$SESSION is already running; attaching. Stop it first with: $0 stop"
    exec tmux attach -t "$SESSION"
fi

[ -f "$WS/install/setup.bash" ] || { echo "no build found; run colcon build in $WS first"; exit 1; }
ls /dev/input/js* >/dev/null 2>&1 || echo "warning: no joystick at /dev/input/js*; plug in the controller (teleop will wait for it)"

SETUP="deactivate 2>/dev/null; cd $WS && source /opt/ros/humble/setup.bash && source install/setup.bash && export $ROS_ENV"

tmux new-session -d -s "$SESSION" -x "$(tput cols)" -y "$(tput lines)"
tmux split-window -v -t "$SESSION:0.0" -l 30%
tmux split-window -h -t "$SESSION:0.0"
tmux set-option -t "$SESSION" pane-border-status top
tmux select-pane -t "$SESSION:0.0" -T "sim"
tmux select-pane -t "$SESSION:0.1" -T "rl_deploy"
tmux select-pane -t "$SESSION:0.2" -T "xbox teleop"

# Sim first; rl_deploy waits for it to come up, then teleop.
tmux send-keys -t "$SESSION:0.0" "$SETUP && ${SIM_ENV}python3 src/M20_sdk_deploy/interface/robot/simulation/$SIM" Enter
tmux send-keys -t "$SESSION:0.1" "$SETUP && sleep 4 && ros2 run m20_sdk_deploy rl_deploy $DEPLOY_ARGS" Enter
tmux send-keys -t "$SESSION:0.2" "$SETUP && sleep 6 && python3 src/M20_sdk_deploy/scripts/xbox_teleop.py $TELEOP_ARGS" Enter

tmux select-pane -t "$SESSION:0.2"
exec tmux attach -t "$SESSION"
