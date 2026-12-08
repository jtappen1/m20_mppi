# M20 rolling MPPI: what you will write

## Context

The goal is a whole-body MPPI controller for the Deep Robotics M20 Pro wheeled quadruped. This plan covers Phase 1, rolling: straight, speed changes, turns, then joystick control of forward speed and turn rate. It runs in sim first, then on the robot. Walking comes later. You write the code; this plan says what to write, in what order, and how to know each piece works. It mirrors the structure of the ESE 6150 Lab 8 MPPI node (`ese-6150-lab-8-...zip`, `mppi/scripts/mppi_node.py`).

**Fixed decisions**
- **Model:** MuJoCo, using **`M20_MPPI.xml`**, which sits next to `M20.xml` in `M20_description/m20_mjcf/mjcf/`. It's a copy of `M20.xml` with three changes, each marked `MPPI:` in the file:
  1. PD actuators instead of torque motors: legs `<position kp="200" kv="4">`, wheels `<velocity kv="1">`;
  2. `timestep="0.005"`;
  3. `integrator="implicitfast"`.

  This is needed because `mujoco.rollout` runs entirely in C, so the PD law has to run inside MuJoCo rather than in Python. Measured 2026-12-07: PD in Python like the sim took 293 ms per plan; PD inside MuJoCo with 16 rollout threads took 20.8 ms. The sim keeps using `M20.xml` unchanged.
- **Controls:** whole-body joint targets: leg position targets and wheel velocity targets, tracked by the existing PD law. Leg velocity targets stay 0. In Phase 1 the legs are held at the stand pose and only the wheels are sampled, as `[left, right]` speeds.
- **Compute:** MPPI runs on the desktop (24 cores, RTX 4070), wired to the robot by Ethernet. sdk_deploy on the robot keeps the 200 Hz loop and safety.

**Facts from the repo that the plan relies on**
- **Collision is already simple:** `M20.xml` uses boxes and cylinders; the wheels are 0.09 m radius cylinders, and the meshes are visual only. Its actuators are raw `<motor>`s. The floor plane is inside `M20.xml`.
- **The sim:** `interface/robot/simulation/mujoco_simulation_ros2_flat.py` steps at 1 ms and applies PD in Python (`_apply_joint_torque`). It publishes `/JOINTS_DATA` and `/IMU_DATA` at 200 Hz.
- **Joint coordinates:** sdk_deploy uses MJCF joint coordinates internally. `dds_interface.hpp:228` applies motor directions when sending, and the sim undoes them. **So MPPI works in MJCF coordinates.** Forward is negative wheel velocity, since all wheel axes point −Y.
- **Stand gains:** legs kp=200, kd=4 (`m20_control_parameters.cpp`); wheels kp=0, kd=1 (`standup_state.hpp`, `set_wheel_kd_`).
- **Existing wheel input:** `SimStandRoll` (`state_machine/quadruped_wheel/sim_stand_roll.hpp`) is the pattern for wheel input. It is hooked into `StandUpState::Run()` behind `#ifdef M20_SIM_STAND_ROLL`, which only the x86 build defines (`CMakeLists.txt:76-77`), and the `sim_stand_roll` parameter.
- **Batched rollouts:** your installed MuJoCo has `mujoco.rollout.rollout(model, [MjData]*nthread, initial_state, control)`, which runs threaded rollouts in C.

## New package layout (mirrors the lab)

```
src/m20_mppi/
  CMakeLists.txt, package.xml   ament_cmake + ament_cmake_python, like the lab's
  m20_mppi/
    config.py                   RollConfig                  (the lab's MPPIConfig)
    model.py                    M20Model                    (the lab's dynamics/step/simulate/rollout)
    reference.py                command -> reference path   (the lab's calc_ref_trajectory)
    cost.py                     cost()                      (the lab's cost)
    mppi.py                     sample, update, warm_start  (the lab's sample_controls/mppi_update/warm_start)
    estimator.py                hardware step only
  scripts/
    model_check.py              MPPI model vs 1 ms sim      (the lab's Euler-vs-RK4 bonus)
    bench_rollout.py            timing
    offline_harness.py          MPPI drives a plain MuJoCo loop, no ROS
    mppi_node.py                ROS node                    (the lab's MPPI(Node))
  launch/mppi_sim_launch.py
```

**Messages, all standard so they work on both Humble and Foxy**
- **State in sim:** `std_msgs/Float64MultiArray` on `/sim/ground_truth`, laid out as `[time, qpos(23), qvel(22)]`.
- **Command:** `geometry_msgs/Twist` on `/m20_mppi/cmd_vel`.
- **Plan to robot:** `trajectory_msgs/JointTrajectory` on `/m20_mppi/wheel_plan`. It names the 4 wheel joints and carries the next 3–5 control steps as points with `velocities` and `time_from_start = k·DT`.

## Steps, in order

Each step ends with a **Done when** check. Steps 0–5 need no ROS and no sdk_deploy changes, so you can learn MPPI in a plain Python loop first.

### Step 0: Package skeleton and config ✅ done 2026-12-07
`src/m20_mppi/` builds, and `RollConfig` imports from the installed package. Besides the settings below, it has the PD gains (`KP_LEG`, `KD_LEG`, `KD_WHEEL`) and `NTHREAD`, plus two helpers: `cfg.SUB` (physics steps per control step) and `cfg.HORIZON` (seconds). It also rejects a `DT` that isn't a whole multiple of `SIM_DT`, a `U_STD` whose length isn't `NU`, and `U_MIN ≥ U_MAX`.
- Create the package, copying the lab's CMakeLists pattern.
- `config.py`: a frozen dataclass `RollConfig`:
  - Sizes: `NU=2`, `K=128` samples, `H=12`, `DT=0.05` s per control step, `SIM_DT=0.005`.
  - Sampling: `LAMBDA=0.05`, `U_STD=(1.5,1.5)` rad/s, `U_MIN/U_MAX=±8` rad/s (about ±0.72 m/s).
  - Cost weights: `W_V, W_HEADING, W_LAT, W_Z, W_TILT, R, Rd, Qf`.
- **Done when:** `colcon build --packages-select m20_mppi` succeeds and the config imports.

### Step 1: Load `M20_MPPI.xml`, plus the stand constants ✅ done 2026-12-07
`M20_MPPI.xml` was created 2026-12-07 and checked:
- It loads with `nu = 16`, `timestep = 0.005` and `implicitfast`.
- Its actuator names and order match `M20.xml`.
- Masses, geometry, friction and joint limits are identical to `M20.xml`.
- `actuator_force` equals the PD law exactly.
- The torque limits still cap at 76.4 Nm (legs) and 21.6 Nm (wheels).

What you write:
- **In `model.py`, `load_mppi_model(xml_path, cfg)`:**
  - Load `M20_MPPI.xml`. Find it relative to the package or pass its path; it's in `src/M20_sdk_deploy/M20_description/m20_mjcf/mjcf/`.
  - Set `model.opt.timestep = cfg.SIM_DT`. The XML's 0.005 is only the default, so the benchmark and the Step 3 check can try other step sizes.
  - Check that the gains match `KP_LEG`, `KD_LEG` and `KD_WHEEL`. For a position actuator, `actuator_gainprm[i,0]` is kp and `actuator_biasprm[i,2]` is −kv. For a velocity actuator, `actuator_gainprm[i,0]` is kv.
  - Raise an error on a mismatch, so the model, the config and sdk_deploy can't silently drift apart.
- **Record two constants from the flat sim after the stand settles** with `scripts/record_stand.py`, and add them to `RollConfig`:
  - `STAND_Q`: the 12 leg targets. Read `sim.pos_cmd` at the leg indices, the way `tools/validate_roll.py` already does. These are in MJCF coordinates.
  - `Z_STAND`: the base height, `data.qpos[2]`.
  - Measured 2026-12-07: `STAND_Q` = (0, −0.2838, 0.5676) for each front leg and (0, 0.2838, −0.5676) for each hind leg; `Z_STAND` = 0.5632 m.
- **Check with `scripts/check_model.py`.**
- **Done when:**
  - `load_mppi_model(XML, RollConfig())` loads.
  - `load_mppi_model(XML, replace(cfg, KP_LEG=150))` raises.
  - Holding `STAND_Q` with wheels at 0 keeps it standing still for 5 s.

### Step 2: `model.py` and `bench_rollout.py`
`M20Model`:
- **`__init__(xml_path, cfg)`:** the stand pose and thread count come from `cfg.STAND_Q` and `cfg.NTHREAD`.
  - Load the model with `load_mppi_model`. `cfg.SUB` gives the number of physics steps per control step (`DT / SIM_DT`).
  - Make `cfg.NTHREAD` `MjData`s plus one scratch `MjData`.
  - Use state spec `mjSTATE_FULLPHYSICS`, laid out as `[time, qpos, qvel, …]`.
- **`state(qpos, qvel) -> x0`:** write into the scratch data, then `mj_getState`.
- **`to_ctrl(V)`:** turn `(K,H,2)` into `(K,H·sub,16)`:
  - Legs get `STAND_Q`.
  - Wheels `[3,7,11,15]` get `-V[..., [0,1,0,1]]`, i.e. left, right, left, right, negated because forward is negative.
  - Repeat each control step `sub` times (hold it, as the lab did).
- **`rollout(x0, V)`:** call `mujoco.rollout.rollout`, then keep every `sub`-th state, giving `(K,H,nstate)`.
- **Helpers:** slice qpos and qvel out of a state array (`NQ=23`, `NV=22`), and get yaw from the quaternion.

`bench_rollout.py`: time `rollout` for K ∈ {64,128,256}, `SIM_DT` ∈ {0.005,0.01}, nthread ∈ {8,16,24}.
- **Done when:** you have a timing table. The target is **≤15 ms per plan** at your chosen setting, which leaves room for 50 Hz. If it's slower, use `SIM_DT=0.01` or `K=64`.

### Step 3: `model_check.py` (your lab's Euler-vs-RK4 bonus, for this model)
- Script a wheel command: 0 → 3 rad/s forward for 2 s, then left = 2, right = 4 for 2 s.
- Run it three ways:
  - (a) `M20.xml` exactly as the sim runs it: 1 ms step, PD computed in Python each step as in `_apply_joint_torque`;
  - (b) `M20_MPPI.xml` at 5 ms;
  - (c) `M20_MPPI.xml` with `model.opt.timestep = 0.01`.
- The masses, geometry and contacts are identical in all three. Only where the PD runs, the step size and the integrator differ, so this measures exactly what the MPPI model costs in accuracy.
- Plot the base x–y path, yaw, forward speed and pitch to a PNG.
- **Done when:** you pick `SIM_DT` and write down the errors. As a rough bar, the path error after 4 s should be under 5 cm and the yaw error under 3°. The turn segment also shows how MuJoCo models skid-steer scrubbing.

### Step 4: `reference.py` and `cost.py`
**`reference.py`:** build a reference path from the command (v, ω).
- **Anchor it.** Keep an anchor pose (x, y, yaw), and move it forward by the command every tick. Return `(H,3)` reference points along the arc from the anchor.
- **Re-anchor to the current pose** when the command changes sign or stops, or when the tracking error is over about 0.3 m.
- **Why anchor:** a reference rebuilt from the current pose every tick can't correct heading drift. An anchored one makes "straight" actually straight.

**`cost.py`:** `cost(X, V, ref, cmd, cfg) -> (K,H)`. Terms per control step:
- Forward speed error, `(v_fwd − cmd.v)²`. The free-joint qvel is in the world frame, so project it onto the heading.
- Wrapped heading error, as in the lab.
- Sideways error from the path. The lab's `e_lat` formula carries over unchanged.
- `(z − Z_STAND)²`.
- Tilt: `qx² + qy²` from the base quaternion.
- `R·V²` and `Rd·ΔV²`, the smoothness term that protects the gearboxes.
- `Qf` on the last step.

- **Done when:** unit checks pass:
  - A rollout that tracks the reference perfectly costs less than one that's offset or tilted.
  - The angle wrap is correct at ±π.

### Step 5: `mppi.py` and `offline_harness.py` (the main learning milestone)
**`mppi.py`** is a NumPy port of your lab's functions:
- **`sample(rng, U, cfg)`:** Gaussian noise, clipped to the limits. Set `V[0] = U` so the current plan is always one candidate.
- **`update(rng, U, x0, ref, cmd, cfg, model) -> (U_new, X, w)`:**
  - Roll out the samples and compute the per-step cost.
  - Cost-to-go: reverse cumulative sum.
  - Normalise each step to [0, 1], softmax over samples, then take the weighted average per step.
- **`warm_start(U, n)`:** shift by n control steps and repeat the last step.
- **Bookkeeping:** use a `shift_clock` accumulator, and reset with 5 iterations on the first call, as in the lab.

**`offline_harness.py`:** a plain Python loop with no ROS.
- The "real robot" is `M20.xml` at 1 ms with the Python PD, started from the stand pose.
- Every 20 ms: read qpos and qvel → `x0` → `update` → apply `U[0]` as wheel targets for the next 20 ms.
- Scripted commands:
  1. 0.3 m/s straight for 4 s;
  2. stop;
  3. turn in place at 0.5 rad/s for 3 s;
  4. arc at 0.3 m/s and 0.3 rad/s.
- Save plots of speed, yaw rate, heading, pitch and plan time.
- **Done when**, as starting targets:
  - Speed error under 0.05 m/s RMS after the first second.
  - Heading drift under 3° on the straight.
  - Stops to under 0.02 m/s within 1 s.
  - Yaw-rate error under 0.1 rad/s RMS in the turn.
  - Pitch under 3°.
  - Plan time p95 under 15 ms.
- **Tune here, not in ROS:** λ, `U_STD`, the cost weights, and the horizon.

### Step 6: Ground truth from the sim
In `interface/robot/simulation/mujoco_simulation_ros2_flat.py`, add a `/sim/ground_truth` publisher at 200 Hz to `_publish_robot_state`, laid out as `[timestamp, qpos, qvel]`.
- **Done when:** `ros2 topic hz /sim/ground_truth` shows about 200 Hz while the sim runs.

### Step 7: Wheel input in sdk_deploy (C++)
- **New `state_machine/quadruped_wheel/mppi_wheel_input.hpp`,** modelled on `sim_stand_roll.hpp`:
  - It subscribes to `/m20_mppi/wheel_plan` (JointTrajectory).
  - It stores the points along with the **arrival time on the robot's own steady clock**. Don't use header stamps across machines; the robot's clock resets at boot.
  - Each 200 Hz tick, it returns the 4 wheel targets for the point matching the time since arrival, holding the last point.
  - **Safety:**
    - If nothing has arrived for 250 ms, ramp to 0, as `SimStandRoll` does.
    - Clamp to ±8 rad/s.
    - Limit how fast the target can change, e.g. 10 rad/s².
- **In `standup_state.hpp`:** construct it behind a runtime parameter `mppi_wheels` (default false). In `Run()`, use the same gate as `SimStandRoll`: the rise must be finished, `target_mode` must be StandingUp, and `safe_control_mode` must be 0. When active, write the 4 wheel velocity targets per wheel; leg targets and gains stay unchanged.
- **Build:** not tied to the x86-only `M20_SIM_STAND_ROLL` define, so it also builds for the robot (ARM). Add `trajectory_msgs` to `CMakeLists.txt` and `package.xml`.
- **Done when:**
  - Publishing a hand-written JointTrajectory makes the sim robot roll.
  - Stopping the publisher ramps it to 0.
  - The existing tests in `test/` still pass.

### Step 8: `mppi_node.py` and the launch file
- **Parameters:** config overrides and `state_source` (`ground_truth` now, `estimator` later).
- **Subscriptions:** `/sim/ground_truth` and `/m20_mppi/cmd_vel`.
- **A 50 Hz timer:** take the latest state, warm-start, update, publish the next 3–5 steps as a JointTrajectory.
- **Markers:** the rollout base paths coloured by weight, the reference and the plan, as in the lab's `publish_markers`. View them in Foxglove or RViz.
- **Logging:** plan time.
- **Launch file:** the flat sim, sdk_deploy with `mppi_wheels:=true`, and the MPPI node.
- **Done when:** a hand-published Twist drives the sim robot straight and through turns.

### Step 9: `tools/validate_mppi_roll.py`
Model it on `tools/validate_roll.py`:
- Stand with L1, then run the Step 5 command script through `/m20_mppi/cmd_vel`.
- Check the Step 5 targets and the SDK state sequence `idle → stand`.
- Write `validation/mppi_roll.json` and the video.
- **Done when:** it passes repeatably (3 runs in a row).

### Step 10: Joystick
- Add a `--twist` mode to `src/M20_sdk_deploy/scripts/xbox_teleop.py` that publishes `/m20_mppi/cmd_vel`: left stick for forward speed, right stick for turn rate. Keep the L1/R1/RT buttons on the existing UDP link.
- **Done when:** you can drive the sim with the Xbox controller, and releasing the sticks stops the robot.

### Step 11: Hardware
1. **`estimator.py`** builds `x0` from `/JOINTS_DATA` and `/IMU_DATA`:
   - **Joints:** convert motor coordinates to MJCF coordinates with `JOINT_DIR` and `POS_OFFSET`. Check the known 360° offset difference between sim and hardware on joints 1, 6, 9 and 14 (`m20_interface.hpp:53`).
   - **Orientation:** a quaternion from the IMU's roll, pitch and yaw.
   - **Angular velocity:** the gyro.
   - **Forward speed:** mean wheel speed × 0.09 m. Sideways and vertical speed ≈ 0.
   - **Base height:** from leg forward kinematics, the lowest wheel centre plus the 0.09 m radius.
   - **x, y:** integrated.
   - **Validate in sim first:** run the node with `state_source=estimator` and compare against `/sim/ground_truth`.
2. **Network:** PC (Humble) to robot (Foxy) over Ethernet. Early on, check that `/JOINTS_DATA`, `/IMU_DATA` and a test JointTrajectory cross both ways. The earlier recording notes found topics visible only from a root shell with a specific Fast DDS profile. Fallback: a small UDP relay.
3. **Build:** sdk_deploy for ARM with the wheel input, deployed on the robot.
4. **Test ladder:**
   1. Robot on a stand, wheels off the ground. Check that commands are smooth and within limits, and that unplugging the Ethernet ramps the wheels to 0.
   2. On the ground at ≤0.2 m/s, straight.
   3. Turns.
   4. Joystick.

   RT (damping) is the emergency stop throughout.

## Later phases (roadmap only)

- **2. Legs free:** sample 16 targets as spline knots. Each sample gets one weight from its total cost instead of per-step weights. Same model, node and bridge.
- **3. Walking:** a gait-timing cost, and the wheels held in stance. Read the reference-free sampling MPC paper (arXiv 2511.19204) first.
- **4. Terrain:** fit a tilted ground plane from the wheel contacts, then put a height field from `~/M20_dev/heightmap` into the model, then add a steppability cost.
- **5. Gaps:** a foothold layer plus roll-then-step. Jumping is a sim-only stretch goal.

## Verification, end to end

1. **Offline:** `offline_harness.py` meets the Step 5 targets.
2. **Sim with ROS:** `python3 tools/validate_mppi_roll.py` passes 3 times in a row, with `validation/mppi_roll.json` and the video written.
3. **Joystick drive in sim** with the Xbox controller.
4. **Hardware:** each rung of the Step 11 test ladder, with plan-time and tracking logs recorded per run.
