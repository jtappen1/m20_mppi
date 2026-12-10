import jax
import jax.numpy as jnp
import numpy as np

from m20_mppi.config import WalkConfig
from m20_mppi.model import LEG, WHEEL
from m20_mppi.model import yaw_of as yaw_of_np
from m20_mppi.reference import Command, Reference
from m20_mppi_jax.cost_jax import cost_walk
from m20_mppi_jax.knots import interp_matrix, shift_knots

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

def sample_knots(key, U, scale, lo, hi, cfg: WalkConfig):
    """K noisy copies of the knots U (N_KNOT, 16), clipped to [lo, hi]. Sample 0 is U itself."""
    eps = jax.random.normal(key, (cfg.K, cfg.N_KNOT, cfg.NU))
    knots = U + eps * jnp.asarray(cfg.U_STD) * scale
    if cfg.TIE_WHEELS:                                   # hl copies fl, hr copies fr (rolling's left / right)
        knots = knots.at[..., 11].set(knots[..., 3]).at[..., 15].set(knots[..., 7])
    knots = jnp.clip(knots, lo, hi)
    return knots.at[0].set(U)



def weights(C, cfg: WalkConfig):
    """MPPI weights from step costs C (K, H). Returns w: (K,) for "sample", (K, N_KNOT) for "knot"."""
    if cfg.WEIGHTING == "sample":
        S = C.sum(axis=1)                                            # total cost of each sample (K,)
    else:
        S_togo = jnp.cumsum(C[:, ::-1], axis=1)[:, ::-1]             # cost-to-go from each step (K, H)
        steps = [min(round(n * cfg.DT_KNOT / cfg.DT), cfg.H - 1) for n in range(cfg.N_KNOT)]
        S = S_togo[:, jnp.array(steps)]                              # cost-to-go from each knot's step (K, N_KNOT)
    S_norm = (S - S.min(axis=0)) / (S.max(axis=0) - S.min(axis=0) + 1e-9)   # -> [0, 1] over the K samples
    return jax.nn.softmax(-S_norm / cfg.LAMBDA, axis=0)              # sums to 1 over the K samples


def update(key, U, scale, x0, ref, cmd, u_prev, cfg: WalkConfig, model, B, lo, hi):
    """One MPPI pass. Returns (U_new (N_KNOT, 16), X (K, H, 46), P (K, H, 4, 3), w).

    scale multiplies the noise (annealing); it's a jnp scalar, so changing it doesn't recompile.
    """
    knots = sample_knots(key, U, scale, lo, hi, cfg)                 # (K, N_KNOT, 16)
    V = jnp.einsum("hn,knu->khu", B, knots)                          # (K, H, 16) one action per step
    X, P = model.rollout_ctrl(x0, model.to_ctrl(V))
    C = cost_walk(X, P, V, ref, cmd, u_prev, cfg, model.leg_range)   # (K, H)
    w = weights(C, cfg)
    if cfg.WEIGHTING == "sample":
        U_new = jnp.einsum("k,knu->nu", w, knots)                    # one weight per sample: the gait stays whole
    else:
        U_new = jnp.einsum("kn,knu->nu", w, knots)                   # each knot weighted by its own cost-to-go
    return U_new, X, P, w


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

        # Built once: interpolation matrix and action limits
        self.B = interp_matrix(cfg)
        self.lo, self.hi = action_limits(cfg, model.leg_range)
        self.scale_np = np.asarray(cfg.ACTION_SCALE)
        self.stand_np = np.asarray(cfg.STAND_Q)

        B, lo, hi = (jnp.asarray(a, jnp.float32) for a in (self.B, self.lo, self.hi))
        # cfg, model, B, lo, hi are fixed for the controller's life: closed over, so baked into the compiled code
        self._update = jax.jit(lambda key, U, scale, x0, ref, cmd, u_prev:
                               update(key, U, scale, x0, ref, cmd, u_prev, cfg, model, B, lo, hi))
        self._plan = jax.jit(lambda x0, U: model.rollout_ctrl(
            x0, model.to_ctrl(jnp.broadcast_to(B @ U, (cfg.K, cfg.H, cfg.NU))))[0][0])
        self._compile()

    def _compile(self):
        """Run update once on the stand state so jit compiles now, not on the first tick."""
        cfg = self.cfg
        qpos = np.zeros(23)
        qpos[2], qpos[3] = cfg.Z_STAND, 1.0
        qpos[7 + LEG] = cfg.STAND_Q
        x0 = self.model.state(qpos, np.zeros(22))
        z = lambda *s: jnp.zeros(s, jnp.float32)
        out = self._update(jax.random.PRNGKey(0), z(cfg.N_KNOT, cfg.NU), jnp.float32(1.0), x0,
                           z(cfg.H, 3), z(2), z(cfg.NU))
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
        cmd_a = jnp.array([cmd.v, cmd.w], jnp.float32)
        u_prev = jnp.asarray(self.u_prev, jnp.float32)
        U = jnp.asarray(self.U, jnp.float32)
        n_pass = cfg.N_ANNEAL_FIRST if first else cfg.N_ANNEAL
        for i in range(n_pass):                  # pass i uses noise x ANNEAL_DECAY**i
            self.key, sub = jax.random.split(self.key)
            U, self.X, self.P, self.w = self._update(sub, U, jnp.float32(cfg.ANNEAL_DECAY ** i),
                                                     x0, ref, cmd_a, u_prev)

        self.U = np.asarray(jax.device_get(U), dtype=float)   # waits for the GPU
        a0 = self.U[0]                           # action at step 0 (row 0 of B is knot 0)
        self.u_prev = a0.copy()
        ctrl16 = self.scale_np * a0              # action units -> rad / rad/s
        ctrl16[LEG] += self.stand_np
        return ctrl16

    def plan_path(self, qpos, qvel) -> np.ndarray:
        """States (H, 46) from rolling out the current plan U from (qpos, qvel). For plots and video."""
        x0 = self.model.state(qpos, qvel)
        return np.asarray(self._plan(x0, jnp.asarray(self.U, jnp.float32)))