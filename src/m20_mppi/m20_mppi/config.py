"""Settings for the M20 rolling MPPI.

Phase 1 holds the legs at the stand pose and samples only the wheels. This
mirrors MPPIConfig in the ESE 6150 Lab 8 node. The class is frozen, so make a
variant with dataclasses.replace(RollConfig(), K=64) rather than editing a field.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class RollConfig:
    # Sizes
    NU: int = 2                # controls: [left, right] forward wheel speed in rad/s; front and rear on a side share it
    K: int = 512               # sampled control sequences (the lab's T); 512 fits the GPU's 15 ms budget, use ~64-128 on the CPU
    H: int = 20                # control steps in the horizon
    DT: float = 0.02           # control step [s]; the horizon is H * DT = 0.4 s
    SIM_DT: float = 0.02       # MuJoCo physics step inside the rollouts [s]; must equal the timestep in M20_MPPI.xml
    NTHREAD: int = 16          # threads for mujoco.rollout

    # Sampling
    LAMBDA: float = 0.05       # temperature, applied to costs-to-go normalised to [0, 1] as in the lab
    U_STD: tuple = (1.5, 1.5)  # noise standard deviation per control [rad/s]
    W_TAU: float = 0.0         # wheel torque, KD_WHEEL * (target - actual wheel speed) [(Nm)^2]
    U_MIN: float = -8.0        # wheel speed limits [rad/s]; 8 rad/s x 0.09 m wheel radius = 0.72 m/s
    U_MAX: float = 8.0

    # Cost weights, per control step. The costs-to-go are normalised before
    # weighting, so only the ratios between weights matter. These are starting
    # values to tune in Step 5.
    W_V: float = 10.0          # forward speed error [(m/s)^2]
    W_HEADING: float = 20.0    # heading error [rad^2]
    W_LAT: float = 50.0        # sideways distance from the reference path [m^2]
    W_Z: float = 50.0          # base height error from Z_STAND [m^2]
    W_TILT: float = 20.0       # qx^2 + qy^2 of the base quaternion, about (tilt / 2)^2
    R: float = 1e-3            # wheel speed effort [(rad/s)^2]
    Rd: float = 5e-2           # change in wheel speed between control steps [(rad/s)^2]
    Qf: float = 5.0            # multiplier on the state terms of the last step

    # PD gains. These must match what sdk_deploy sends in the stand state and
    # the kp / kv values on the actuators in M20_MPPI.xml.
    KP_LEG: float = 200.0      # m20_control_parameters.cpp, swing_leg_kp_
    KD_LEG: float = 4.0        # m20_control_parameters.cpp, swing_leg_kd_
    KD_WHEEL: float = 1.0      # standup_state.hpp, set_wheel_kd_

    # Stand pose, recorded in the flat sim with scripts/record_stand.py.
    # Leg targets in MJCF joint coordinates: (hipx, hipy, knee) for fl, fr, hl, hr.
    STAND_Q: tuple = (0.0000, -0.2838, 0.5676, 0.0000, -0.2838, 0.5676,
                      0.0000, 0.2838, -0.5676, 0.0000, 0.2838, -0.5676)
    Z_STAND: float = 0.5632    # base height once standing [m]

    NOISE_ALPHA: float = 0.9   # correlation of the noise between neighbouring steps (0 = white noise)

    SOLVER_ITERS: int = 100       # max solver iterations per physics steps
    SOLVER_LS_ITERS: int = 50     # max line-search steps per iteration

    # MuJoCo Warp buffers, sized once at startup
    NCON_PER_SAMPLE: int = 32     # contact slots per sample; the buffer is shared, NCON_PER_SAMPLE * K in total
    NJMAX: int = 320              # constraint rows per sample (4 per contact + 1 per joint at its limit)



    def __post_init__(self):
        sub = self.DT / self.SIM_DT
        if round(sub) < 1 or abs(sub - round(sub)) > 1e-9:
            raise ValueError(f"DT ({self.DT}) must be a whole multiple of SIM_DT ({self.SIM_DT})")
        if len(self.U_STD) != self.NU:
            raise ValueError(f"U_STD has {len(self.U_STD)} entries but NU is {self.NU}")
        if not self.U_MIN < self.U_MAX:
            raise ValueError(f"U_MIN ({self.U_MIN}) must be below U_MAX ({self.U_MAX})")
        if len(self.STAND_Q) != 12:
            raise ValueError(f"STAND_Q needs 12 leg targets, has {len(self.STAND_Q)}")

    @property
    def SUB(self) -> int:
        """Physics steps per control step."""
        return round(self.DT / self.SIM_DT)

    @property
    def HORIZON(self) -> float:
        """Horizon length [s]."""
        return self.H * self.DT
