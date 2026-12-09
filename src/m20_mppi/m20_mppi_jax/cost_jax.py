"""The MPPI cost for rolling, in JAX. A line-for-line port of cost.py."""
import jax.numpy as jnp

from m20_mppi.config import RollConfig
from m20_mppi.model import WHEEL, qpos_of, qvel_of


def wrap_angle(a):
    """Wrap angles to [-pi, pi)."""
    return (a + jnp.pi) % (2.0 * jnp.pi) - jnp.pi


def yaw_of(X):
    """Base yaw [rad] from the free joint quaternion (w, x, y, z). jnp version of model.yaw_of."""
    w, x, y, z = (X[..., 4 + i] for i in range(4))
    return jnp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def cost(X, V, ref, cmd, cfg: RollConfig, u_prev):
    """Cost of each control step of each rollout, shape (K, H).

    X: (K, H, 46) rollout states.   V: (K, H, 2) the controls that produced X.
    ref: (H, 3) reference poses.     cmd: jnp array [v, w], NOT a Command (see note in mppi_jax).
    u_prev: (2,) the control sent last tick (zeros on the first tick).
    """
    q, qd = qpos_of(X), qvel_of(X)
    x, y, z = q[..., 0], q[..., 1], q[..., 2]
    qx, qy = q[..., 4], q[..., 5]
    yaw = yaw_of(X)
    ref_x, ref_y, ref_yaw = ref[:, 0], ref[:, 1], ref[:, 2]

    v_fwd = qd[..., 0] * jnp.cos(yaw) + qd[..., 1] * jnp.sin(yaw)
    e_heading = wrap_angle(yaw - ref_yaw)
    e_lat = -jnp.sin(ref_yaw) * (x - ref_x) + jnp.cos(ref_yaw) * (y - ref_y)

    c = (cfg.W_V * (v_fwd - cmd[0]) ** 2
         + cfg.W_HEADING * e_heading ** 2
         + cfg.W_LAT * e_lat ** 2
         + cfg.W_Z * (z - cfg.Z_STAND) ** 2
         + cfg.W_TILT * (qx ** 2 + qy ** 2))
    c = c.at[:, -1].multiply(cfg.Qf)              # NumPy: c[:, -1] *= cfg.Qf

    wheel_target = -V[..., jnp.array([0, 1, 0, 1])]
    tau = cfg.KD_WHEEL * (wheel_target - qd[..., 6 + WHEEL])
    c = c + cfg.W_TAU * jnp.sum(tau ** 2, axis=-1)

    first = jnp.broadcast_to(u_prev, V[:, :1].shape)
    dV = jnp.diff(V, axis=1, prepend=first)
    c = c + cfg.R * jnp.sum(V ** 2, axis=-1) + cfg.Rd * jnp.sum(dV ** 2, axis=-1)
    return c
