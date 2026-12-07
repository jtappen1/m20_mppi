# M20 flat-ground stand-up

[Watch the validated stand-up](validation/flat-standup.mp4) · [Measurements](validation/standup.json) · [SDK state transitions](validation/controller.log)

This workspace contains the M20 controller and its ROS 2 message package copied from the local `sdk_deploy` working tree. The standing baseline is the existing SDK `StandUpState`, which holds the final stance after the rise. In simulation, Xbox **LB** sends the SDK's **L1** stand command, and **RB** sends **R1** to lie down.

## Replay the validation

On this machine, build and run from a shell with system Python and ROS 2 Humble.

```bash
cd /home/john/m20_mppi
source /opt/ros/humble/setup.bash
colcon build --packages-up-to m20_sdk_deploy --cmake-args -DBUILD_PLATFORM=x86
source install/setup.bash
python3 tools/validate_stand.py
```

The validation uses the flat MuJoCo scene, localhost ROS domain 93, and the SDK gamepad port 30000. It sends gamepad packets through the copied Xbox teleop implementation. Starting from SDK idle, it stands the robot once, sends R1, and waits for the robot to settle in the SDK's lie-down state. The video starts there and captures L1, the rise, and the standing hold. Video frames are rendered from simulator poses sampled at 25 Hz. State labels come from the running controller. Rerunning the command replaces the files in `validation/`.

For a hands-on run with a connected Xbox controller, the copied launcher supports flat ground:

```bash
src/M20_sdk_deploy/scripts/sim_teleop.sh --flat
```

## Hold the standing legs and roll forward

Run the hands-free MuJoCo test from a shell with the workspace sourced:

```bash
cd /home/john/m20_mppi
source /opt/ros/humble/setup.bash
source install/setup.bash
python3 tools/validate_roll.py
```

[Watch the rolling test](validation/flat-roll.mp4) · [Measured body motion](validation/roll.json)

The test sends the LB/L1 stand command. After the rise settles, it requests a common wheel speed of 1.5 rad/s for three seconds, then stops sending requests. The x86 controller's optional `sim_stand_roll` parameter enables this input. In the standing state, it changes only the four wheel velocity targets. The speed ramps at 2 rad/s², and after 250 ms without a fresh request it ramps back to zero. Positive input means forward. The MJCF wheel joint axes point along body −Y, so the controller converts the input to negative joint velocity. The test checks the actual leg commands, base displacement, pitch, and stopping speed.

For a live test with an Xbox controller, start the simulation with
`src/M20_sdk_deploy/scripts/sim_teleop.sh --flat --stand-roll`.
Press **LB**, wait for the rise to finish, then run this in a second sourced terminal:

```bash
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=93
ros2 topic pub -r 20 /rl_deploy/stand_roll_speed std_msgs/msg/Float32 '{data: 1.5}'
```

Press **Ctrl+C** in the publisher terminal to ramp to a stop. The input range is 0 to 2 rad/s. Keep the controller in the standing state throughout this test.
# m20_mppi
