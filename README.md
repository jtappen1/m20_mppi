# m20_mppi

MPPI whole-body control for the M20 wheel-legged robot. The main controller, **roll-step**, rolls straight and steps on turns. Planning runs on the GPU with MuJoCo MJX: 2048 samples over a 0.4 s horizon in about 15 ms.

## Layout

| Path | What it holds |
| --- | --- |
| `src/m20_mppi/m20_mppi/` | Configs (`config.py`), the CPU rolling controller, and the reference path |
| `src/m20_mppi/m20_mppi_jax/` | GPU controllers: rollouts, costs, gait clock, spline knots, and the crouched pose |
| `src/m20_mppi/scripts/` | The offline harness and the check scripts |
| `src/M20_sdk_deploy/` | The robot SDK controller, the MuJoCo sims, and the MJCF models |
| `src/drdds/` | The SDK's ROS 2 messages |
| `docs/` | Design notes |

## Controllers

Choose one with `--controller`. Each has its own config class in `config.py`.

| Controller | Config | What it does |
| --- | --- | --- |
| `roll` | `RollConfig` | Wheels only (2 controls). Runs on the CPU or the GPU. |
| `walk` | `WalkConfig` | All 16 joints, planned as spline knots |
| `gait` | `GaitConfig` | `walk` with a trot clock |
| `hybrid` | `HybridConfig` | Rolls, and steps when stepping pays off |
| `roll_step` | `RollStepConfig` | Rolls straight and steps on turns, in a 0.08 m crouch |

## Setup

The GPU controllers need the Python 3.11 venv at `.venv`, with JAX (CUDA 12), `mujoco`, `mujoco-mjx`, `warp-lang`, NumPy and Matplotlib.

To build the SDK, use system Python and ROS 2 Humble:

```bash
source /opt/ros/humble/setup.bash
colcon build --packages-up-to m20_sdk_deploy --cmake-args -DBUILD_PLATFORM=x86
source install/setup.bash
```

## Offline harness

The harness runs MPPI against a plain MuJoCo plant, with no ROS involved. The plant steps at 1 ms and adds the wheel inertia and a 10 ms command delay.

```bash
export PYTHONPATH=src/m20_mppi
PY=".venv/bin/python src/m20_mppi/scripts/offline_harness.py --backend jax"
$PY --controller roll_step --script walk        # walk, stop, turn, arc, backward, sidestep
$PY --controller roll_step --video              # also render an MP4
$PY --controller roll_step --set W_TILT=40      # override a config field
```

`--script` takes `drive`, `inplace` or `walk`. Plots, a summary and the optional video go to `log/offline_harness/<date>/<controller>_<script>/`.

## Checks

With `PYTHONPATH` set as above:

```bash
.venv/bin/python src/m20_mppi/scripts/check_jax.py    # GPU controller matches the CPU one
.venv/bin/python src/m20_mppi/scripts/check_walk.py   # spline knots and the walking rollouts
.venv/bin/python src/m20_mppi/scripts/check_gait.py   # gait clock and the stepping cost
```

## SDK baseline

These tests run the SDK controller without MPPI, using system Python with the workspace sourced:

```bash
python3 tools/validate_stand.py   # stand up (LB/L1), lie down (RB/R1)
python3 tools/validate_roll.py    # stand, then roll at 1.5 rad/s
```

The results go to `validation/` ([stand-up video](validation/flat-standup.mp4), [roll video](validation/flat-roll.mp4)). To drive the sim with an Xbox controller, run `src/M20_sdk_deploy/scripts/sim_teleop.sh --flat`.
