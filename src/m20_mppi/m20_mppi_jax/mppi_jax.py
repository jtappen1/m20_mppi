"""MPPI on the GPU: the JAX version of mppi.py.

Same algorithm, same Controller interface. One MPPI iteration (sample ->
rollout -> cost -> weights -> new plan) is a single jitted function, so the
samples, rollouts and costs never leave the GPU. Only the plan U (H x 2) goes
back and forth each tick.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np

from m20_mppi.config import RollConfig
from m20_mppi.model import LEG
from m20_mppi.model import yaw_of as yaw_of_np       # NumPy, for the reference on the CPU
from m20_mppi.mppi import warm_start                 # NumPy: U is tiny and stays on the CPU
from m20_mppi.reference import Command, Reference
from m20_mppi_jax.cost_jax import cost


def ar1(eps, alpha):
    """Smooth white noise along the horizon: eps (K, H, NU) -> noise (K, H, NU).

    noise[:, 0] = eps[:, 0];  noise[:, h] = alpha * noise[:, h-1] + sqrt(1 - alpha^2) * eps[:, h].
    The same filter as the loop in mppi.sample, as a lax.scan over h.
    """
    e = jnp.swapaxes(eps, 0, 1)                          # (H, K, NU): scan runs over the horizon

    def step(prev, e_h):
        n = alpha * prev + jnp.sqrt(1.0 - alpha * alpha) * e_h
        return n, n

    _, rest = jax.lax.scan(step, e[0], e[1:])
    return jnp.swapaxes(jnp.concatenate([e[:1], rest], axis=0), 0, 1)


def sample(key, U, cfg: RollConfig):
    """K noisy copies of the plan U (H, NU), clipped to the limits. V[0] = U, as in mppi.sample."""
    eps = jax.random.normal(key, (cfg.K, cfg.H, cfg.NU)) * jnp.asarray(cfg.U_STD)
    V = jnp.clip(U + ar1(eps, cfg.NOISE_ALPHA), cfg.U_MIN, cfg.U_MAX)
    return V.at[0].set(U)                                # the current plan is always one of the candidates


def update(key, U, x0, ref, cmd, u_prev, cfg: RollConfig, model):
    """One MPPI iteration from state x0. Returns (U_new (H, NU), X (K, H, 46), w (K, H)).

    Line for line the same as mppi.update. cmd is a jnp array [v, w] and u_prev
    a jnp array (NU,), so changing them doesn't recompile.
    """
    V = sample(key, U, cfg)
    X = model.rollout(x0, V)
    C = cost(X, V, ref, cmd, cfg, u_prev)                       # (K, H)
    S = jnp.cumsum(C[:, ::-1], axis=1)[:, ::-1]                 # cost-to-go from each step
    S_min, S_max = S.min(axis=0), S.max(axis=0)
    S_norm = (S - S_min) / (S_max - S_min + 1e-9)               # each step -> [0, 1]
    w = jnp.exp(-S_norm / cfg.LAMBDA)
    w = w / w.sum(axis=0)                                       # weights sum to 1 at each step
    U_new = jnp.einsum("kh,khu->hu", w, V)                      # weighted average per step
    return U_new, X, w


class Controller:
    """MPPI wheel controller on the GPU. Same interface as mppi.Controller.

    Compiles at construction (seconds), so the first step() is already fast.
    self.X and self.w stay on the GPU; they are only copied over if something
    reads them (the harness video does).
    """

    def __init__(self, model, cfg: RollConfig, seed: int = 0):
        self.model = model
        self.cfg = cfg
        self.key = jax.random.PRNGKey(seed)
        self.reference = Reference(cfg)
        self.U = np.zeros((cfg.H, cfg.NU))     # current plan: [left, right] rad/s per control step
        self.u_prev = np.zeros(cfg.NU)         # what was sent last tick
        self.t_last = None
        self.clock = 0.0                       # time into the current control step
        # Kept from the last step() for plotting and markers.
        self.X = self.w = self.ref = None

        # cfg and model are fixed for the controller's life: bake them into the compiled function.
        self._update = jax.jit(functools.partial(update, cfg=cfg, model=model))
        self._plan = jax.jit(lambda x0, U: model.rollout(x0, jnp.broadcast_to(U, (cfg.K,) + U.shape))[0])
        self._compile()

    def _compile(self):
        """Run update once on the stand state so jit compiles now, not on the first tick."""
        cfg = self.cfg
        qpos = np.zeros(23)
        qpos[2], qpos[3] = cfg.Z_STAND, 1.0
        qpos[7 + LEG] = cfg.STAND_Q
        x0 = self.model.state(qpos, np.zeros(22))
        ref = jnp.zeros((cfg.H, 3), jnp.float32)
        out = self._update(jax.random.PRNGKey(0), jnp.zeros((cfg.H, cfg.NU), jnp.float32), x0, ref,
                           jnp.zeros(2, jnp.float32), jnp.zeros(cfg.NU, jnp.float32))
        jax.block_until_ready(out)

    def step(self, t: float, qpos, qvel, cmd: Command) -> np.ndarray:
        """Plan from the state at time t and return the wheel speeds to send, [left, right] rad/s."""
        cfg = self.cfg
        first = self.t_last is None
        dt = 0.0 if first else t - self.t_last
        self.t_last = t

        # Warm start: drop the control steps that have elapsed since the last plan.
        self.clock += dt
        n = int(self.clock // cfg.DT)
        self.clock -= n * cfg.DT
        self.U = warm_start(self.U, n)

        yaw = yaw_of_np(np.concatenate([[0.0], qpos]))
        self.ref = self.reference.update((qpos[0], qpos[1], yaw), cmd, dt)

        # Inputs to the GPU. Commands go in as arrays: Python floats would be baked into the compiled function.
        x0 = self.model.state(qpos, qvel)
        ref = jnp.asarray(self.ref, jnp.float32)
        cmd_a = jnp.array([cmd.v, cmd.w], jnp.float32)
        u_prev = jnp.asarray(self.u_prev, jnp.float32)
        U = jnp.asarray(self.U, jnp.float32)
        for _ in range(5 if first else 1):     # a few extra iterations from the cold start
            self.key, sub = jax.random.split(self.key)
            U, self.X, self.w = self._update(sub, U, x0, ref, cmd_a, u_prev)

        self.U = np.asarray(jax.device_get(U), dtype=float)   # waits for the GPU
        self.u_prev = self.U[0].copy()
        return self.U[0].copy()

    def plan_path(self, qpos, qvel) -> np.ndarray:
        """States (H, 46) from rolling out the current plan U from (qpos, qvel). For plots and video."""
        x0 = self.model.state(qpos, qvel)
        return np.asarray(self._plan(x0, jnp.asarray(self.U, jnp.float32)))
