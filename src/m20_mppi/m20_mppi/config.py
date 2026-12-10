"""Settings for the M20 MPPI controllers.

MPPIConfig holds what every task shares: sizes, the model (gains, nominal pose,
solver, Warp buffers) and the tracking costs. Each task subclasses it:
  RollConfig  Phase 1: legs held at the nominal pose, wheels sampled as [left, right].
  WalkConfig  16 controls in the RL policy's action units, sampled as spline knots.
  GaitConfig  WalkConfig plus a gait clock and the stepping costs.
This mirrors MPPIConfig in the ESE 6150 Lab 8 node. The classes are frozen, so make a
variant with dataclasses.replace(RollConfig(), K=64) rather than editing a field.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class MPPIConfig:
    """Settings shared by every M20 MPPI task. Use RollConfig or WalkConfig, not this directly."""
    # Sizes
    NU: int = 0                # controls per step; each task sets it
    K: int = 512               # sampled control sequences (the lab's T); 512 fits the GPU's 15 ms budget, use ~64-128 on the CPU
    H: int = 20                # control steps in the horizon
    DT: float = 0.02           # control step [s]; the horizon is H * DT = 0.4 s
    SIM_DT: float = 0.02       # MuJoCo physics step inside the rollouts [s]; must equal the timestep in M20_MPPI.xml
    NTHREAD: int = 16          # threads for mujoco.rollout

    # Sampling
    LAMBDA: float = 0.05       # temperature, applied to costs normalised to [0, 1] as in the lab
    U_STD: tuple = ()          # noise standard deviation per control; each task sets it
    U_MIN: float = -8.0        # wheel speed limits [rad/s]; 8 rad/s x 0.09 m wheel radius = 0.72 m/s
    U_MAX: float = 8.0

    # Cost weights, per control step. The costs are normalised before
    # weighting, so only the ratios between weights matter. These are starting
    # values to tune.
    W_V: float = 10.0          # forward speed error [(m/s)^2]
    W_HEADING: float = 20.0    # heading error [rad^2]
    W_LAT: float = 50.0        # sideways distance from the reference path [m^2]
    W_Z: float = 50.0          # base height error from Z_STAND [m^2]
    W_TILT: float = 20.0       # qx^2 + qy^2 of the base quaternion, about (tilt / 2)^2
    W_TAU: float = 0.0         # wheel torque, KD_WHEEL * (target - actual wheel speed) [(Nm)^2]
    R: float = 1e-3            # wheel speed effort [(rad/s)^2]
    Rd: float = 5e-2           # change in wheel speed between control steps [(rad/s)^2]
    Qf: float = 5.0            # multiplier on the state terms of the last step

    # Actuators: the RL policy's, exactly as it was trained (the actuator config in
    # rl_training's deeprobotics_m20_turn0 env.yaml; m20_policy_runner.hpp:124-125).
    # sdk_deploy's MPPI mode must send the same gains, and M20_MPPI.xml must match.
    KP_LEG: float = 80.0       # leg stiffness [Nm/rad]
    KD_LEG: float = 2.0        # leg damping [Nm s/rad]
    KD_WHEEL: float = 0.6      # wheel damping [Nm s/rad]; wheel kp is 0
    WHEEL_ARMATURE: float = 0.00243216   # wheel rotor inertia [kg m^2]

    # Nominal leg pose: the RL policy's default joint positions (training init_state,
    # m20_policy_runner.hpp dof_default), i.e. its targets at zero action.
    # MJCF joint coordinates: (hipx, hipy, knee) for fl, fr, hl, hr.
    STAND_Q: tuple = (0.0, -0.3, 0.6, 0.0, -0.3, 0.6,
                      0.0, 0.3, -0.6, 0.0, 0.3, -0.6)
    # Base height holding STAND_Q at the gains above, once the legs have sagged (~2 s,
    # 1 ms plant). Left alone, the legs then splay slowly as the wheels creep sideways.
    Z_STAND: float = 0.555     # [m]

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


@dataclass(frozen=True)
class RollConfig(MPPIConfig):
    """Phase 1: legs held at STAND_Q, only the wheels are sampled."""
    NU: int = 2                # controls: [left, right] forward wheel speed in rad/s; front and rear on a side share it
    U_STD: tuple = (1.5, 1.5)  # noise standard deviation per control [rad/s]
    NOISE_ALPHA: float = 0.9   # correlation of the noise between neighbouring steps (0 = white noise)


@dataclass(frozen=True)
class WalkConfig(MPPIConfig):
    """16 controls in the RL policy's action units, sampled as spline knots.

    Controls a are in actuator order: (hipx, hipy, knee, wheel) for fl, fr, hl, hr.
    They become targets exactly as m20_policy_runner.hpp converts the policy's actions:
        leg target   = STAND_Q + ACTION_SCALE * a   [rad]
        wheel target = ACTION_SCALE * a             [rad/s], MJCF signs (forward is negative)
    """
    NU: int = 16
    ACTION_SCALE: tuple = (0.125, 0.25, 0.25, 5.0) * 4   # hipx, hipy, knee [rad], wheel [rad/s] per unit action
    U_STD: tuple = (0.4, 0.4, 0.4, 0.3) * 4              # noise std [action]: 0.05 / 0.1 / 0.1 rad, 1.5 rad/s

    # Knots
    N_KNOT: int = 5            # knots at 0, DT_KNOT, ... (N_KNOT - 1) * DT_KNOT
    DT_KNOT: float = 0.1       # [s]

    # Weighting and annealing
    WEIGHTING: str = "sample"  # "sample": one weight per sample; "knot": per knot, from the cost-to-go at its time
    N_ANNEAL: int = 1          # MPPI passes per tick (each pass is a full rollout, ~13 ms at K=512)
    N_ANNEAL_FIRST: int = 1    # passes on the first tick
    ANNEAL_DECAY: float = 0.5  # noise scale x this per pass

    TIE_WHEELS: bool = False   # hl copies fl and hr copies fr (the rolling regression)
    LEG_MARGIN: float = 0.1    # leg targets stay this far inside the joint ranges [rad]
    LEG_DELTA_MAX: tuple = (0.15, 0.5, 0.5)   # leg targets stay within this of STAND_Q [rad]: hipx, hipy, knee (safety;
                                              # hipy / knee wide enough to lift a wheel, hipx tight so a leg can't tuck under)

    # Costs for the legs, added to the shared tracking and wheel terms.
    # R / Rd / W_TAU apply to wheel speed in rad/s (ACTION_SCALE * a), as in rolling.
    W_POSTURE: float = 10.0    # sum over legs of relu(|q - STAND_Q| - POSTURE_DEADBAND)^2, actual joint angles [rad^2]
    POSTURE_DEADBAND: float = 0.15   # [rad]: sag and normal leg use cost nothing; only extreme poses do
    W_ANGRATE: float = 2.0     # base roll and pitch rate, wx^2 + wy^2 (not yaw: that's the turn) [(rad/s)^2]
    W_LIMIT: float = 100.0     # hinge^2 within LEG_MARGIN of a joint limit [rad^2]
    W_CLEAR: float = 1000.0    # hinge^2 on wheel-centre distance below CLEAR_MIN [m^2]
    CLEAR_MIN: float = 0.25    # [m]; at stand, front-hind is ~0.7 m and left-right ~0.47 m
    R_LEG: float = 6e-4        # leg action effort [action^2]
    RD_LEG: float = 0.06       # change in leg action between control steps [action^2]

    def __post_init__(self):
        super().__post_init__()
        if len(self.ACTION_SCALE) != self.NU:
            raise ValueError(f"ACTION_SCALE has {len(self.ACTION_SCALE)} entries but NU is {self.NU}")
        if (self.N_KNOT - 1) * self.DT_KNOT < (self.H - 1) * self.DT - 1e-9:
            raise ValueError(f"{self.N_KNOT} knots {self.DT_KNOT} s apart don't cover the {self.HORIZON} s horizon")
        if self.WEIGHTING not in ("sample", "knot"):
            raise ValueError(f"WEIGHTING must be 'sample' or 'knot', not {self.WEIGHTING!r}")


@dataclass(frozen=True)
class GaitConfig(WalkConfig):
    """Stepping from a gait clock (docs/gait_plan.md): a trot, wheels held or rolling in stance.

    Wheel kd stays at the RL's 0.6, so a wheel target of 0 is only a weak damper
    (0.6 Nm per rad/s). The wheels are sampled in both modes: MPPI holds a stance
    wheel by commanding a counter-speed, torque = KD_WHEEL * (target - speed).
    To pin the wheel targets at 0 instead, set the wheel entries of U_STD to 0.
    """
    # Wheels
    WHEEL_MODE: str = "braked"   # "braked": stance slip costs in every direction; "rolling": sideways only

    # Search: the swing is learned from the costs (no template), which takes more of it than walking.
    # Plan time is ~37 ms at these settings, over the 15 ms budget: performance first, cost later.
    K: int = 2048
    N_ANNEAL: int = 2            # passes per tick, the second at ANNEAL_DECAY x the noise
    U_STD: tuple = (0.4, 1.2, 1.2, 0.3) * 4   # [action]: hipy / knee 0.3 rad, enough to find a lift

    # Knots: a swing is ~0.2 s, so knots are closer than in walking; still a 0.4 s horizon
    N_KNOT: int = 9
    DT_KNOT: float = 0.05

    # Leg targets may reach the swing apex: about hipy 0.39 and knee 0.78 rad from STAND_Q
    LEG_DELTA_MAX: tuple = (0.15, 0.6, 1.0)   # hipx, hipy, knee [rad]

    # Gait clock: each leg's phase is (t * GAIT_FREQ + offset) mod 1, stance while phase < DUTY
    GAIT_FREQ: float = 2.0       # [Hz]; the 0.4 s horizon covers 0.8 of a cycle
    DUTY: float = 0.5            # 0.25 s swings; 0.6 (0.2 s) bounced the body ~40% more
    GAIT_OFFSET: tuple = (0.0, 0.5, 0.5, 0.0)   # fl, fr, hl, hr: trot
    SWING_APEX: float = 0.08     # peak wheel lift above stance height [m]
    SWING_PROFILE: str = "sine"  # lift shape across the swing: "sine" sin(pi s) (DIAL / MJPC; full speed at
                                 # lift-off and touchdown) or "cosine" (1 - cos(2 pi s)) / 2 (zero speed at both ends)
    SWING_TEMPLATE: float = 0.0  # swing legs get a fixed hipy / knee bump (gait.swing_template) times this,
                                 # and MPPI samples corrections to it; 0 = off (the swing comes from the costs).
                                 # Posture is measured from it.
    SWING_POSTURE: float = 0.0   # posture weight on swing legs' hipy / knee, x W_POSTURE (0: free, so the foot
                                 # cost shapes the swing; a full lift is ~0.78 rad of knee). hipx always counts.

    # Costs, added to WalkConfig's
    W_FOOT: float = 2000.0       # wheel-centre height error from the gait reference [m^2]
    W_SLIP: float = 2.0          # stance wheel-centre speed [(m/s)^2]: sideways only when rolling
    W_VY: float = 10.0           # sideways speed error [(m/s)^2]
    W_LON: float = 50.0          # along-track distance from the reference [m^2] (state_cost has only speed)
    W_WZ: float = 2.0            # yaw-rate error from the command [(rad/s)^2]: the wobble; it blocked lifting
                                 # only while W_FOOT was 200
    W_VZ: float = 0.0            # base vertical speed [(m/s)^2]: body bounce; 5 trims it ~10%, 30 costs lift
    W_TAU_LEG: float = 0.0       # leg PD torque [(Nm)^2], optional

    def __post_init__(self):
        super().__post_init__()
        if self.WHEEL_MODE not in ("braked", "rolling"):
            raise ValueError(f"WHEEL_MODE must be 'braked' or 'rolling', not {self.WHEEL_MODE!r}")
        if self.SWING_PROFILE not in ("sine", "cosine"):
            raise ValueError(f"SWING_PROFILE must be 'sine' or 'cosine', not {self.SWING_PROFILE!r}")
        if not 0.0 < self.DUTY < 1.0:
            raise ValueError(f"DUTY ({self.DUTY}) must be between 0 and 1")
        if len(self.GAIT_OFFSET) != 4:
            raise ValueError(f"GAIT_OFFSET needs 4 phases (fl, fr, hl, hr), has {len(self.GAIT_OFFSET)}")
