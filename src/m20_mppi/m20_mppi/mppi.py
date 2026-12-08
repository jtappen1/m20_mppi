import numpy as np

from m20_mppi.config import RollConfig
from m20_mppi.cost import cost
from m20_mppi.model import M20Model, yaw_of
from m20_mppi.reference import Command, Reference

def sample(rng, U, cfg: RollConfig) ->np.ndarray:
    a = cfg.NOISE_ALPHA
    eps = rng.normal(0.0, cfg.U_STD, size=(cfg.K, cfg.H, cfg.NU))
    noise = np.empty_like(eps)
    noise[:, 0] = eps[:, 0]
    for h in range(1, cfg.H):
        noise[:, h] = a * noise[:, h - 1] + np.sqrt(1.0 - a * a) * eps[:, h]
    V = np.clip(U + noise, cfg.U_MIN, cfg.U_MAX)
    V[0] = U                                   # the current plan is always one of the candidates
    return V

def update(rng, U, x0, ref, cmd: Command, cfg: RollConfig, model: M20Model, u_prev=None):
    """One MPPI iteration from state x0. Returns (U_new (H, 2), X (K, H, 46), w (K, H))."""
    V = sample(rng, U, cfg)
    X = model.rollout(x0, V)
    C = cost(X, V, ref, cmd, cfg, u_prev)                       # (K, H)
    S = np.cumsum(C[:, ::-1], axis=1)[:, ::-1]                  # cost-to-go from each step
    S_min, S_max = S.min(axis=0), S.max(axis=0)
    S_norm = (S - S_min) / (S_max - S_min + 1e-9)               # each step -> [0, 1]
    w = np.exp(-S_norm / cfg.LAMBDA)
    w /= w.sum(axis=0)                                          # weights sum to 1 at each step
    U_new = np.einsum("kh,khu->hu", w, V)                       # weighted average per step
    return U_new, X, w


def warm_start(U, n: int) -> np.ndarray:
    """Shift the plan forward n control steps, repeating the last step at the end."""
    if n <= 0:
        return U
    n = min(n, len(U))
    return np.concatenate([U[n:], np.repeat(U[-1:], n, axis=0)])

class Controller:
    """MPPI wheel controller. Call step() at any rate (e.g. 50 Hz) with the robot's state."""

    def __init__(self, model: M20Model, cfg: RollConfig, seed: int = 0):
        self.model = model
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.reference = Reference(cfg)
        self.U = np.zeros((cfg.H, cfg.NU))     # current plan: [left, right] rad/s per control step
        self.u_prev = np.zeros(cfg.NU)         # what was sent last tick
        self.t_last = None
        self.clock = 0.0                       # time into the current control step
        # Kept from the last step() for plotting and markers.
        self.X = self.w = self.ref = None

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

        yaw = yaw_of(np.concatenate([[0.0], qpos]))
        self.ref = self.reference.update((qpos[0], qpos[1], yaw), cmd, dt)
        x0 = self.model.state(qpos, qvel)
        for _ in range(5 if first else 1):     # a few extra iterations from the cold start
            self.U, self.X, self.w = update(self.rng, self.U, x0, self.ref, cmd, cfg,
                                            self.model, self.u_prev)
        self.u_prev = self.U[0].copy()
        return self.U[0].copy()

