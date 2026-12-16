import jax
import jax.numpy as jnp
import numpy as np

from m20_mppi.config import GaitConfig, HybridConfig, RollStepConfig, WalkConfig
from m20_mppi.model import LEG, WHEEL
from m20_mppi.model import yaw_of as yaw_of_np
from m20_mppi.reference import Command, Reference
from m20_mppi_jax.cost_jax import qpos_of
from m20_mppi_jax.cost_jax import cost_hybrid, cost_gait, cost_walk
from m20_mppi_jax.gait import gait_phase, stance_height, swing_template, template_actions
from m20_mppi_jax.knots import interp_matrix, knot_sample_matrix, shift_knots
from m20_mppi_jax.pose import leg_offsets, pose_actions, settled

def action_limits(cfg: WalkConfig, leg_range):
    """Lower and upper limits on each of the 16 actions [action units], as (16,) arrays.

    Legs: the joint range shrunk by LEG_MARGIN, and at most LEG_DELTA_MAX from STAND_Q,
    as an offset from STAND_Q, divided by the scale.
    Wheels: U_MIN / U_MAX [rad/s] divided by the wheel scale (5), so +-1.6.
    """
    scale = np.asarray(cfg.ACTION_SCALE)
    stand = np.asarray(cfg.STAND_Q)
    lo, hi = np.empty(16), np.empty(16)
    delta = np.tile(cfg.LEG_DELTA_MAX, 4)                       # (12,) largest offset from stand [rad]
    lo_q = np.maximum(leg_range[:, 0] + cfg.LEG_MARGIN, stand - delta)   # tighter of joint range and LEG_DELTA_MAX
    hi_q = np.minimum(leg_range[:, 1] - cfg.LEG_MARGIN, stand + delta)
    lo[LEG] = (lo_q - stand) / scale[LEG]
    hi[LEG] = (hi_q - stand) / scale[LEG]
    lo[WHEEL] = cfg.U_MIN / scale[WHEEL]
    hi[WHEEL] = cfg.U_MAX / scale[WHEEL]
    return lo, hi

def sample_knots(key, U, scale, lo, hi, cfg: WalkConfig, noise_std=None):
    """Sample corrections around U, reserving sample 0 for the nominal plan.

    Each row holds 16 action corrections.

    The knots are corrections to the bias, so lo and hi are the knots' limits: (N_KNOT, 16) from
    knot_limits, or (16,) when the bias is zero."""
    eps = jax.random.normal(key, (cfg.K, cfg.N_KNOT, cfg.NU))
    ramp = cfg.STD_KNOT0 + (1 - cfg.STD_KNOT0) * np.minimum(np.arange(cfg.N_KNOT), 2) / 2   # knot 0 STD_KNOT0, 1 from knot 2
    base_std = jnp.asarray(cfg.U_STD, jnp.float32) if noise_std is None else noise_std
    std = jnp.asarray(ramp[:, None], jnp.float32) * base_std * scale
    noise = eps * std
    if cfg.LIFT_NOISE:                                   # hipy follows the knee's noise, so a wheel moves up / down under the hip
        hipy, knee = LEG[1::3], LEG[2::3]
        noise = noise.at[..., hipy].add(-0.5 * cfg.LIFT_NOISE * noise[..., knee])
    knots = U + noise
    if cfg.TIE_WHEELS:                                   # hl copies fl, hr copies fr (rolling's left / right)
        knots = knots.at[..., 11].set(knots[..., 3]).at[..., 15].set(knots[..., 7])
    knots = jnp.clip(knots, lo, hi)
    return knots.at[0].set(U)


def weights(C, cfg: WalkConfig, lam=None):
    """MPPI weights from step costs C (K, H), at temperature lam (None: cfg.LAMBDA).
    Returns w: (K,) for "sample", (K, N_KNOT) for "knot"."""
    lam = cfg.LAMBDA if lam is None else lam
    if cfg.WEIGHTING == "sample":
        S = C.sum(axis=1)                                            # total cost of each sample (K,)
    else:
        S_togo = jnp.cumsum(C[:, ::-1], axis=1)[:, ::-1]             # cost-to-go from each step (K, H)
        steps = [min(round(n * cfg.DT_KNOT / cfg.DT), cfg.H - 1) for n in range(cfg.N_KNOT)]
        S = S_togo[:, jnp.array(steps)]                              # cost-to-go from each knot's step (K, N_KNOT)
    lo = S.min(axis=0)
    spread = S.std(axis=0) if cfg.COST_SCALE == "std" else S.max(axis=0) - lo
    S_norm = (S - lo) / (spread + 1e-9)                              # best sample 0; "range": worst 1
    return jax.nn.softmax(-S_norm / lam, axis=0)                     # sums to 1 over the K samples


def knot_limits(bias, lo, hi, cfg: WalkConfig):
    """Limits (N_KNOT, 16) on the knots: the action limits lo, hi (16,) minus the bias (H, 16) at each
    knot's time, so knot + bias stays within [lo, hi]."""
    bias_k = jnp.asarray(knot_sample_matrix(cfg), jnp.float32) @ bias
    return lo - bias_k, hi - bias_k


def update(key, U, scale, x0, ref, cmd, u_prev, bias, extra, cfg: WalkConfig, model, B, lo, hi, cost_fn):
    """One MPPI pass. Returns (U_new (same shape as U), X (K, H, 46), P (K, H, 4, 3), w, breakdown).

    scale multiplies the noise (annealing); it's a jnp scalar, so changing it doesn't recompile.
    bias (H, 16) is added to every sample's actions (the gait's swing template, the hybrid's CROUCH pose; zeros for walking
    and the hybrid), so U holds corrections to it, and the knots are clipped to the limits minus it. cost_fn(X, P, V, ref, cmd, u_prev, extra) -> (K, H) is the task's
    cost; extra carries its per-tick inputs (arrays, or None), e.g. the gait phases. cost_fn may
    instead return its terms by name, {name: (K, H)}; breakdown is then each term summed over the
    horizon and averaged over the samples with the MPPI weights (what the new plan pays for it).
    """
    noise_std = lam = None
    if isinstance(cfg, RollStepConfig):
        idle = extra[2]
        lam = cfg.LAMBDA + (cfg.STEP_LAMBDA - cfg.LAMBDA) * extra[1]   # LAMBDA rolling, STEP_LAMBDA at full stepping
        moving = extra[1] + (1 - extra[1]) * cfg.ROLL_NOISE          # leg noise: ROLL_NOISE rolling, 1 at full stepping
        noise_std = jnp.asarray(cfg.U_STD) * ((1 - idle) * moving + idle * cfg.IDLE_NOISE)
        wheel_std = (1 - idle) * cfg.WHEEL_STD + idle * cfg.IDLE_WHEEL_STD
        noise_std = noise_std.at[WHEEL].set(wheel_std * (1 - extra[3]))
        if cfg.WHEEL_STD == 0:
            U = U.at[:, WHEEL].multiply(idle)
        U = U.at[:, WHEEL].multiply(1 - extra[3])
    knots = sample_knots(key, U, scale, *knot_limits(bias, lo, hi, cfg), cfg, noise_std)
    V = jnp.einsum("hn,knu->khu", B, knots)                          # (K, H, 16) one action per step
    V = jnp.clip(V + bias, lo, hi)
    X, P = model.rollout_ctrl(x0, model.to_ctrl(V))
    C = cost_fn(X, P, V, ref, cmd, u_prev, extra)                    # (K, H), or {name: (K, H)}
    terms = C if isinstance(C, dict) else {"total": C}
    C = sum(terms.values())
    w = weights(C, cfg, lam)
    w_s = w if cfg.WEIGHTING == "sample" else w.mean(axis=1)         # one weight per sample (K,)
    breakdown = {k: jnp.sum(w_s * t.sum(axis=1)) for k, t in terms.items()}
    if cfg.WEIGHTING == "sample":
        U_new = jnp.einsum("k,knu->nu", w, knots)                    # one weight per sample: the gait stays whole
    else:
        U_new = jnp.einsum("kn,knu->nu", w, knots)                   # each knot weighted by its own cost-to-go
    return U_new, X, P, w, breakdown


class WalkController:
    """Whole-body MPPI controller on the GPU. Same shape as mppi_jax.Controller.

    step() returns ctrl16: the 16 targets in MJCF terms (leg angles [rad], wheel speeds [rad/s]),
    exactly what the plant (and later sdk_deploy) applies for the next control step.
    """

    def __init__(self, model, cfg: WalkConfig, seed: int = 0):
        self.model = model
        self.cfg = cfg
        self.key = jax.random.PRNGKey(seed)
        self.reference = Reference(cfg)
        self.U = np.zeros((cfg.N_KNOT, cfg.NU))   # current plan: knots in action units; 0 = stand, wheels still
        self.u_prev = np.zeros(cfg.NU)            # action sent last tick
        self.t_last = None
        self.X = self.P = self.w = self.ref = None   # kept from the last step() for plots
        self.bias = np.zeros((cfg.H, cfg.NU))       # offset added to the actions this tick (_bias)
        self.breakdown = {}                         # cost of the new plan by term, from the last pass

        # Built once: interpolation matrix and action limits
        self.B = interp_matrix(cfg)
        self.lo, self.hi = action_limits(cfg, model.leg_range)
        self.scale_np = np.asarray(cfg.ACTION_SCALE)
        self.stand_np = np.asarray(cfg.STAND_Q)

        B, lo, hi = (jnp.asarray(a, jnp.float32) for a in (self.B, self.lo, self.hi))
        cost_fn = self._cost_fn()
        # cfg, model, B, lo, hi, cost_fn are fixed for the controller's life: closed over, so baked into the compiled code
        self._update = jax.jit(lambda key, U, scale, x0, ref, cmd, u_prev, bias, extra:
                               update(key, U, scale, x0, ref, cmd, u_prev, bias, extra, cfg, model, B, lo, hi,
                                      cost_fn))
        self._plan = jax.jit(lambda x0, U, bias: model.rollout_ctrl(
            x0, model.to_ctrl(jnp.broadcast_to(jnp.clip(B @ U + bias, lo, hi), (cfg.K, cfg.H, cfg.NU))))[0][0])
        self._compile()

    def _cost_fn(self):
        """The task's cost, cost_fn(X, P, V, ref, cmd, u_prev, extra) -> (K, H). Subclasses replace it."""
        cfg, leg_range = self.cfg, self.model.leg_range
        return lambda X, P, V, ref, cmd, u_prev, extra: cost_walk(X, P, V, ref, cmd, u_prev, cfg, leg_range)

    def _extra(self):
        """Per-tick inputs to cost_fn, as GPU arrays (None: walking has none). Subclasses replace it."""
        return None

    def _bias(self) -> np.ndarray:
        """Per-tick offset (H, 16) added to every sample's actions [action units]. Zeros for walking."""
        return np.zeros((self.cfg.H, self.cfg.NU))

    def _compile(self):
        """Run update once on the stand state so jit compiles now, not on the first tick."""
        cfg = self.cfg
        qpos = np.zeros(23)
        qpos[2], qpos[3] = cfg.Z_STAND, 1.0
        qpos[7 + LEG] = cfg.STAND_Q
        x0 = self.model.state(qpos, np.zeros(22))
        z = lambda *s: jnp.zeros(s, jnp.float32)
        out = self._update(jax.random.PRNGKey(0), z(cfg.N_KNOT, cfg.NU), jnp.float32(1.0), x0,
                           z(cfg.H, 3), z(3), z(cfg.NU), jnp.asarray(self._bias(), jnp.float32), self._extra())
        jax.block_until_ready(out)

    def step(self, t: float, qpos, qvel, cmd: Command) -> np.ndarray:
        """Plan from the state at time t and return ctrl16 (16,) for the next control step."""
        cfg = self.cfg
        first = self.t_last is None
        dt = 0.0 if first else t - self.t_last
        self.t_last = t

        # Warm start: slide the plan forward by the time since the last tick
        self.U = shift_knots(self.U, dt, cfg)

        yaw = yaw_of_np(np.concatenate([[0.0], qpos]))
        self.ref = self.reference.update((qpos[0], qpos[1], yaw), cmd, dt)

        # Inputs to the GPU as arrays, so new values don't recompile
        x0 = self.model.state(qpos, qvel)
        ref = jnp.asarray(self.ref, jnp.float32)
        cmd_a = jnp.array([cmd.v, cmd.w, cmd.vy], jnp.float32)
        u_prev = jnp.asarray(self.u_prev, jnp.float32)
        U = jnp.asarray(self.U, jnp.float32)
        self.bias = self._bias()
        bias = jnp.asarray(self.bias, jnp.float32)
        extra = self._extra()
        n_pass = cfg.N_ANNEAL_FIRST if first else cfg.N_ANNEAL
        for i in range(n_pass):                  # pass i uses noise x ANNEAL_DECAY**i
            self.key, sub = jax.random.split(self.key)
            U, self.X, self.P, self.w, bd = self._update(sub, U, jnp.float32(cfg.ANNEAL_DECAY ** i),
                                                         x0, ref, cmd_a, u_prev, bias, extra)

        self.U = np.asarray(jax.device_get(U), dtype=float)   # waits for the GPU
        self.breakdown = {k: float(v) for k, v in jax.device_get(bd).items()}
        a0 = np.clip(self.U[0] + self.bias[0], self.lo, self.hi)   # action at step 0 (row 0 of B is knot 0)
        self.u_prev = a0.copy()
        ctrl16 = self.scale_np * a0              # action units -> rad / rad/s
        ctrl16[LEG] += self.stand_np
        return ctrl16

    def plan_path(self, qpos, qvel) -> np.ndarray:
        """States (H, 46) from rolling out the current plan U from (qpos, qvel). For plots and video."""
        x0 = self.model.state(qpos, qvel)
        return np.asarray(self._plan(x0, jnp.asarray(self.U, jnp.float32), jnp.asarray(self.bias, jnp.float32)))


class GaitController(WalkController):
    """Stepping on a gait clock (docs/gait_plan.md). Same shape as WalkController.

    The clock t_gait starts at 0 on the first tick and advances with the plant time, so the
    rollouts see the phases each leg will really be in. Each tick the phases at the H rollout
    steps go to the GPU as an (H, 4) array, so a new clock time never recompiles.
    """

    def __init__(self, model, cfg: GaitConfig, seed: int = 0):
        self.t_gait = 0.0
        self.phase = gait_phase(0.0, cfg)          # (H, 4) phases of the last tick, kept for logs
        self.z_stance = stance_height(model.model, model.wheel_body)
        self.swing_offsets = swing_template(model.model, model.wheel_body, cfg)   # (4, 2) [rad] at apex
        super().__init__(model, cfg, seed)

    def _cost_fn(self):
        cfg, leg_range, z_stance = self.cfg, self.model.leg_range, self.z_stance
        return lambda X, P, V, ref, cmd, u_prev, extra: cost_gait(X, P, V, ref, cmd, u_prev, extra,
                                                                  z_stance, cfg, leg_range)

    def _bias(self) -> np.ndarray:
        return template_actions(self.phase, self.swing_offsets, self.cfg)

    def _extra(self):
        return jnp.asarray(self.phase, jnp.float32), jnp.asarray(self.bias, jnp.float32)   # step() sets self.bias

    def step(self, t: float, qpos, qvel, cmd: Command) -> np.ndarray:
        """Advance the clock to t, then plan as WalkController does."""
        self.t_gait += 0.0 if self.t_last is None else t - self.t_last
        self.phase = gait_phase(self.t_gait, self.cfg)
        return super().step(t, qpos, qvel, cmd)


class HybridController(WalkController):
    """Walks, or rolls straight and steps on turns (HybridConfig): the four-term cost_hybrid, with a trot clock's wheel-height
    reference blended in by the commanded yaw rate (0 straight, 1 at GAIT_W_FULL or faster; always 1 if GAIT_W_FULL is 0).

    Actions are corrections to the CROUCH pose (the bias; 0 = STAND_Q); the height and footprint references are
    where that pose settles.
    The clock starts at 0 on the first tick and runs with the plant time, whatever the blend.
    """

    def __init__(self, model, cfg: HybridConfig, seed: int = 0):
        self.t_gait = 0.0
        self.phase = gait_phase(0.0, cfg)                                     # (H, 4) this tick's clock
        self.blend = 0.0                                                      # gait weight from the command
        self.z_stance = stance_height(model.model, model.wheel_body)          # wheel-centre height on the ground [m]
        crouch = leg_offsets(model.model, model.wheel_body, cfg, cfg.CROUCH)                       # (4, 2) [rad]
        self.pose = pose_actions(crouch, cfg, cfg.HIP_TUCK)                                       # (16,) [action]
        # Swing apex from the crouch (4, 2) [rad]: the wheel SWING_APEX higher, same x under the hip
        self.swing_offsets = leg_offsets(model.model, model.wheel_body, cfg, cfg.CROUCH + cfg.SWING_APEX) - crouch
        # Footprint (4, 2) [m] and base height [m] the pose settles to under load, in the rollout model
        self.foot_nom, self.z_nom = settled(model.model, model.wheel_body, cfg, self.pose)
        super().__init__(model, cfg, seed)

    def _bias(self) -> np.ndarray:
        """The pose, plus the swing template (gait.template_actions, x SWING_TEMPLATE x the blend) on swing legs."""
        swing = template_actions(self.phase, self.swing_offsets, self.cfg) * self.blend
        return np.tile(self.pose, (self.cfg.H, 1)) + swing

    def _cost_fn(self):
        cfg, foot, z, zs = self.cfg, jnp.asarray(self.foot_nom, jnp.float32), self.z_nom, self.z_stance
        return lambda X, P, V, ref, cmd, u_prev, extra: cost_hybrid(X, P, V, ref, cmd, u_prev, cfg, foot, z, zs, *extra)

    def _extra(self):
        return jnp.asarray(self.phase, jnp.float32), jnp.float32(self.blend)

    def _gait_blend(self, cmd):
        return 1.0 if self.cfg.GAIT_W_FULL == 0 else min(1.0, abs(cmd.w) / self.cfg.GAIT_W_FULL)

    def step(self, t: float, qpos, qvel, cmd: Command) -> np.ndarray:
        """Advance the clock to t and set the blend from cmd, then plan as WalkController does."""
        self.t_gait += 0.0 if self.t_last is None else t - self.t_last
        self.phase = gait_phase(self.t_gait, self.cfg)
        self.blend = self._gait_blend(cmd)
        return super().step(t, qpos, qvel, cmd)


class RollStepController(HybridController):
    """Optimize leg and wheel corrections around the crouch and the commanded rolling speed (0 with freeze_wheels)."""

    def __init__(self, model, cfg: RollStepConfig, seed: int = 0):
        self.previous_command = None
        self.idle = 0.0
        self.freeze_wheels = False  # operator override: step even for straight commands
        self.wheel_actions = np.zeros(4)
        super().__init__(model, cfg, seed)

    def _gait_blend(self, cmd):
        if max(abs(cmd.v), abs(cmd.w), abs(cmd.vy)) < 1e-6:
            return 0.0
        if self.freeze_wheels or cmd.vy != 0:
            return 1.0
        return super()._gait_blend(cmd)

    def _bias(self):
        bias = super()._bias()
        bias[:, WHEEL] = self.wheel_actions
        return bias

    def _extra(self):
        return (*super()._extra(), jnp.float32(self.idle), jnp.float32(self.freeze_wheels))

    def _cost_fn(self):
        original = super()._cost_fn()
        pose = jnp.asarray(self.pose).at[jnp.arange(0, 16, 4)].set(0.0)    # hipx 0: the tuck is there to sag back to it
        target = jnp.asarray(self.cfg.STAND_Q) + jnp.asarray(self.cfg.ACTION_SCALE)[LEG] * pose[LEG]
        def cost(X, P, V, ref, cmd, u_prev, extra):
            terms = original(X, P, V, ref, cmd, u_prev, extra[:2])
            error = jnp.maximum(jnp.abs(qpos_of(X)[..., 7 + LEG] - target) - 0.05, 0)
            weight = extra[2] * self.cfg.IDLE_POSTURE + (1 - extra[2]) * (1 - extra[1]) * self.cfg.ROLL_POSTURE
            terms["posture"] = weight * jnp.sum(error ** 2, axis=-1)
            return terms
        return cost

    def step(self, t, qpos, qvel, cmd):
        if cmd != self.previous_command:
            self.U[:, WHEEL] = 0.0
            self.previous_command = cmd
        dt = self.cfg.DT if self.t_last is None else max(0., t - self.t_last)
        # Fade the leg corrections unless stepping: those left over from the steps would hold the legs splayed
        self.U[:, LEG] *= np.exp(-(1 - self._gait_blend(cmd)) * dt / self.cfg.ROLL_LEG_FADE)
        desired_idle = float(max(abs(cmd.v), abs(cmd.w), abs(cmd.vy)) < 1e-6)
        self.idle = min(1., self.idle + dt / 0.5) if desired_idle else 0.
        speed = 0.0 if self.freeze_wheels else -cmd.v / self.z_stance      # every wheel [rad/s], forward is negative
        self.wheel_actions = np.clip(speed, self.cfg.U_MIN, self.cfg.U_MAX) / self.scale_np[WHEEL]
        return super().step(t, qpos, qvel, cmd)
