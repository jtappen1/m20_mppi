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

    SOLVER_ITERS: int = 4         # max solver iterations per physics step; converges in ~8, 4 saves ~3 ms at K=2048
                                  # (wheel height ~37 mm p95 off a converged rollout; DIAL-MPC uses 2)
    SOLVER_LS_ITERS: int = 4      # max line-search steps per iteration

    # MuJoCo Warp buffers, sized once at startup. Only the wheels and the floor collide in the rollouts
    # (model_mjx.M20Model), so 4 wheel contacts at most; with every geom colliding it needs 32 / 320.
    NCON_PER_SAMPLE: int = 16     # contact slots per sample; the buffer is shared, NCON_PER_SAMPLE * K in total
    NJMAX: int = 96               # constraint rows per sample (4 per contact + 1 per joint at its limit)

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
    COST_SCALE: str = "range"  # costs are shifted to min 0 and divided by their "range" (max - min) or "std" across
                               # the samples before LAMBDA; "std" makes LAMBDA mean the same every tick (DIAL-MPC style)
    N_ANNEAL: int = 1          # MPPI passes per tick: keep 1, each pass is a full rollout (~16 ms at K=2048)
                               # and the plan must fit in ~15 ms
    N_ANNEAL_FIRST: int = 1    # passes on the first tick
    ANNEAL_DECAY: float = 0.5  # noise scale x this per pass
    STD_KNOT0: float = 1.0     # noise on knot 0 (the action sent next) as a fraction of U_STD, ramping linearly to 1 at
                               # knot 2: < 1 cuts the tick-to-tick jitter of what is sent and keeps exploring later knots
    LIFT_NOISE: float = 0.0    # adds -0.5 x this x the knee noise to the hipy noise: 1 moves the wheel straight up / down, 0 = separate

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
        if self.COST_SCALE not in ("range", "std"):
            raise ValueError(f"COST_SCALE must be 'range' or 'std', not {self.COST_SCALE!r}")
        if not 0.0 < self.STD_KNOT0 <= 1.0:
            raise ValueError(f"STD_KNOT0 ({self.STD_KNOT0}) must be in (0, 1]")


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
    # Plan time ~17 ms median / 18 ms p95 at these settings (RTX 4080 SUPER, 4 solver iterations, wheel-floor
    # contacts only), over the 15 ms budget. Two passes were ~34 ms.
    K: int = 2048
    N_ANNEAL: int = 1            # passes per tick (DIAL-MPC uses 1 on the robot)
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


@dataclass(frozen=True)
class HybridConfig(WalkConfig):
    """Walks on a trot clock (GAIT_W_FULL 0, wheels held at 0 speed by U_STD 0 on the wheels); later rolls straight and
    steps on turns (GAIT_W_FULL > 0, wheel noise). WalkConfig's 16 controls and four costs (cost_jax.cost_hybrid), each
    a weighted sum:
        track   base velocity (forward and sideways), yaw rate, distance and heading from the reference,
                height, tilt. Dominant.
        stance  wheel x-y from its nominal footprint (base heading frame), wheel height from the gait clock
                (blended in by the yaw rate), leg joint speed. Wheels stay under the hips.
        energy  PD torque, legs far above wheels.
        smooth  action change between steps.
    The nominal pose is CROUCH (0 = the stand, STAND_Q): it is the action bias, and the height and footprint
    references are where the rollout model settles holding it (pose.settled, sag included).
    WalkConfig's other leg costs (W_POSTURE, W_LIMIT, W_CLEAR, R_LEG) and R, W_LAT are unused here.
    """
    # Search
    K: int = 2048
    # 95% of the original walking noise. With 45% stance and a 7 cm lift, straight runs have lower
    # yaw-rate RMS and vertical jerk at both 0.3 and 0.6 m/s (log/offline_harness/body_smoothness).
    U_STD: tuple = (0.475, 0.7125, 1.9, 0.0) * 4   # hipx, hipy, knee, wheel [action]
    N_KNOT: int = 9
    DT_KNOT: float = 0.05
    LEG_DELTA_MAX: tuple = (0.15, 0.8, 1.4)   # hipx, hipy, knee [rad] from STAND_Q (not from the CROUCH pose)
    COST_SCALE: str = "std"
    STD_KNOT0: float = 0.3       # vs 1, crouch: straight roll / pitch rate -45%, angular accel -55%, leg target jitter -60%,
                                 # turn roll / pitch rate -20%, tracking the same (standing: straight alike, turns neutral).
                                 # Cubic splines, UPDATE_RATE 0.5 and smooth weights x3 lost tracking.
                                 # log/offline_harness/2026-12-11/smooth_screen
    CROUCH: float = 0.08         # [m] nominal pose: the base this far below the stand with each wheel under its hip
                                 # (pose.leg_offsets, IK); 0 = the stand. Crouch vs stand: turn and arc roll / pitch rate
                                 # -25-30%, bounce -25%, same tracking (crouch_vs_stand)
    HIP_TUCK: float = 0.0        # [rad] hipx targets this far inward in the nominal pose, against the outward sag under load
    LAMBDA: float = 0.3          # on costs / their std across the samples. Walking sweep (walk_temperature): 0.1 ESS 30,
                                 # shakes (roll / pitch rate 0.56-0.72, tilt 16 deg); 0.2 about as 0.3, rougher in the arc;
                                 # 0.3 ESS 550, 0.25 m/s, turn 122 deg, tilt 5-7 deg; 0.5 ESS 1000, smoother turns but
                                 # 0.23 m/s and splay 20 cm; 1.0 falls in the arc.

    # Gait clock (as DIAL-MPC's gait reward): a wheel-height reference per leg, on the ground in stance and a
    # SWING_APEX arc in swing (gait.foot_ref), weighted by W_FOOT_Z x the blend: min(1, |w| / GAIT_W_FULL) of the
    # commanded yaw rate, so 0 rolling straight and 1 turning at GAIT_W_FULL or faster; GAIT_W_FULL 0: always 1.
    GAIT_W_FULL: float = 0.0     # [rad/s]; 0 = walking, the clock always on (0.5 rolled straight and stepped on turns)
    GAIT_FREQ: float = 2.0       # [Hz]
    DUTY: float = 0.45            # stance fraction of the cycle
    GAIT_OFFSET: tuple = (0.0, 0.5, 0.5, 0.0)   # fl, fr, hl, hr: trot (diagonal pairs)
    SWING_APEX: float = 0.07     # [m] wheel lift at mid-swing
    SWING_PROFILE: str = "sine"  # sin(pi s) across the swing, as DIAL-MPC
    SWING_TEMPLATE: float = 1.5  # swing legs' bias gets the hipy / knee bump to SWING_APEX (from the crouch, IK) x this
                                 # x the blend; MPPI samples corrections to it. 0 = off (the swing comes from the noise).
                                 # Walking: the plan twisted the body (yaw rate 1.5 rad/s RMS walking straight, predicted by
                                 # the plan itself) because noise that lifts a leg also twists it; with the template a
                                 # stronger W_WZ stops the twist without stalling. walk_twist

    # Weights: priority / sigma, sigma = the component's std across the K samples per second of horizon
    # (scripts/cost_scale.py, geometric mean over stand, straight, turn, sideways), so each is O(1) per second.
    # Walking: DIAL-MPC's six (velocity, yaw rate, heading, height, upright, gait clock), priority 1 each; the rest 0
    # until a test shows they're needed. Sigmas measured with the six at priority 1 (3 passes; the last moved < 15%).
    # log/offline_harness/2026-12-11/cost_scale. Walk suite (walk_suite): all at 1 stands still and splays 50 cm;
    # foot_xy back (priority 3), then foot_z 30 to step and velocity 10 to stride: 0.25 of 0.3 m/s, turn 124 of 115 deg.
    # foot_xy 1 or foot_z 100 fall in the arc; velocity 30 is faster (0.27) but rougher.
    # track (Qf from MPPIConfig)
    W_V: float = 3.2             # velocity error, forward and sideways [(m/s)^2]          sigma 3.2, priority 10
    W_WZ: float = 0.47           # yaw-rate error [(rad/s)^2]                              sigma 21, priority 10
                                 # (with SWING_TEMPLATE 1.5: straight yaw-rate error 1.52 -> 0.54; 30 adds roll / pitch)
    W_POS: float = 0.0           # base x-y distance from the reference point [m^2]
    W_HEADING: float = 1.0       # heading error [rad^2]                                   sigma 0.97
    W_Z: float = 14.0            # height error from the settled pose [m^2]                sigma 0.073
    W_TILT: float = 3.2          # qx^2 + qy^2 of the base quaternion                      sigma 0.31
    W_ANGRATE: float = 0.0       # base roll and pitch rate, wx^2 + wy^2 [(rad/s)^2]
    # stance
    W_FOOT_Z: float = 195.0      # wheel-centre height from the gait reference, summed [m^2], x the blend  sigma 0.15, priority 30
    W_FOOT_XY: float = 2.6       # wheel-centre x-y from its nominal footprint, summed [m^2] sigma 1.1, priority 3
    W_QD_LEG: float = 0.0        # leg joint speed, summed over the 12 joints [(rad/s)^2]
    # energy
    W_TAU_LEG: float = 0.0       # leg PD torque, summed over the 12 joints [(Nm)^2]
    W_TAU: float = 0.0           # wheel torque, summed over the 4 wheels [(Nm)^2]
    # smooth
    Rd: float = 0.0              # wheel speed change between steps [(rad/s)^2]
    RD_LEG: float = 0.0          # leg action change between steps [action^2]


@dataclass(frozen=True)
class RollStepConfig(HybridConfig):
    """Rolls straight and steps on turns. The wheels start from the commanded forward speed / wheel radius and MPPI
    corrects them; the steps come from the costs alone (no swing template)."""
    # Noise: hipy and knee together (LIFT_NOISE) and 60% of the hybrid's hipx and knee. The wheels reach 3 cm past the hips in
    # turns instead of 11, and the steps still lift with this little noise; without LIFT_NOISE they stop.
    LIFT_NOISE: float = 1.0
    U_STD: tuple = (0.285, 0.22, 1.14, 0.0) * 4
    LAMBDA: float = 0.5          # single-seed idle/roll/pivot check: lower body and target jitter
    STEP_LAMBDA: float = 0.5     # temperature at full stepping, blended from LAMBDA
    GAIT_W_FULL: float = 0.2     # fully stepping at this absolute yaw command [rad/s]; without the template a partial blend
                                 # doesn't lift the wheels, so the robot doesn't turn
    SWING_TEMPLATE: float = 0.0  # off: the swing comes from the noise and the costs
    GAIT_FREQ: float = 2.0       # [Hz]; 2.3 bounces less but turns too slowly in some fast arcs, 2.6 hardly lifts
    SWING_APEX: float = 0.06     # [m] asked for; the wheels lift about 3.7 cm
    W_FOOT_Z: float = 300.0      # makes up for the lower SWING_APEX
    W_FOOT_XY: float = 12.0      # vs 2.6: less fore-aft foot swing, half the tilt strafing; 20 and up strafes slower
    W_WZ: float = 0.25           # some yaw twist allowed, for less rocking; 0.8 stops the stepping
    STD_KNOT0: float = 0.15      # vs 0.3: leg targets change less from tick to tick, rolling and stepping
    W_TILT: float = 30.0         # vs 15: less tilt in turns and strafing
    W_ANGRATE: float = 0.05      # stepping: rocking -20%; 0.1 turns too slowly at 0.6 m/s, 0.2 stops stepping

    HIP_TUCK: float = 0.08      # rolling track 45-47 cm vs 49-52 without (45 with the hips straight); 0.11 starts too narrow
                                # (42 cm). The robot's handover allows 0.1 (sdk_deploy mppi_safety.hpp arm_tolerance)
    ROLL_POSTURE: float = 5.0   # crouch attraction while rolling, at every speed; fades to zero at full stepping
    ROLL_NOISE: float = 0.5     # leg exploration fraction while rolling; rises to 1 (U_STD) at full stepping
    ROLL_LEG_FADE: float = 0.5  # [s] time constant fading the leg corrections to the pose while rolling or idle
    IDLE_POSTURE: float = 5.0   # predicted joint-angle error outside a 0.05 rad tolerance
    IDLE_NOISE: float = 0.25    # leg exploration fraction at rest
    WHEEL_STD: float = 0.2     # moving wheel correction noise [action], 1 rad/s at wheel scale 5
    IDLE_WHEEL_STD: float = 0.1 # wheel action exploration at rest

    def __post_init__(self):
        super().__post_init__()
        if not 0 <= self.IDLE_POSTURE < float("inf") or not 0 < self.IDLE_NOISE <= 1 or not 0 <= self.IDLE_WHEEL_STD < float("inf"):
            raise ValueError("Invalid idle posture or sampling settings")
        if not 0 < self.GAIT_W_FULL < float("inf"):
            raise ValueError("GAIT_W_FULL must be finite and positive for roll-step")
        if not 0 < self.STEP_LAMBDA < float("inf"):
            raise ValueError("STEP_LAMBDA must be finite and positive")
        if not 0 <= self.ROLL_POSTURE < float("inf"):
            raise ValueError("ROLL_POSTURE must be finite and nonnegative")
        if not 0 < self.ROLL_NOISE <= 1:
            raise ValueError("ROLL_NOISE must be in (0, 1]")
        if not 0 <= self.WHEEL_STD < float("inf"):
            raise ValueError("WHEEL_STD must be finite and nonnegative")
        if any(self.U_STD[3::4]):
            raise ValueError("Use WHEEL_STD and IDLE_WHEEL_STD for roll-step wheel exploration")
