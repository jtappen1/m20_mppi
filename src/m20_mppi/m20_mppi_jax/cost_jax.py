"""The MPPI cost for rolling, in JAX. A line-for-line port of cost.py."""
import jax
import jax.numpy as jnp
import numpy as np

from m20_mppi.config import MPPIConfig, RollConfig
from m20_mppi.model import LEG, WHEEL, qpos_of, qvel_of

# Wheel pairs for the clearance cost, as indices into P's 4 wheels (fl, fr, hl, hr)
CLEAR_PAIRS = np.array([[0, 2], [1, 3],     # front-hind, same side
                        [0, 1], [2, 3]])    # left-right, same end


def wrap_angle(a):
    """Wrap angles to [-pi, pi)."""
    return (a + jnp.pi) % (2.0 * jnp.pi) - jnp.pi


def yaw_of(X):
    """Base yaw [rad] from the free joint quaternion (w, x, y, z). jnp version of model.yaw_of."""
    w, x, y, z = (X[..., 4 + i] for i in range(4))
    return jnp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def state_cost(X, ref, cmd, cfg: MPPIConfig):
    """Tracking cost of the states alone, shape (K, H). Shared by rolling and walking.

    Forward speed, heading, sideways distance from the reference path, base height and tilt,
    with the last step multiplied by Qf.
    X: (K, H, 46) rollout states.   ref: (H, 3) reference poses.   cmd: jnp array [v, w].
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
    return c.at[:, -1].multiply(cfg.Qf)           # NumPy: c[:, -1] *= cfg.Qf


def cost(X, V, ref, cmd, cfg: RollConfig, u_prev):
    """Cost of each control step of each rollout, shape (K, H).

    X: (K, H, 46) rollout states.   V: (K, H, 2) the controls that produced X.
    ref: (H, 3) reference poses.     cmd: jnp array [v, w], NOT a Command (see note in mppi_jax).
    u_prev: (2,) the control sent last tick (zeros on the first tick).
    """
    c = state_cost(X, ref, cmd, cfg)

    qd = qvel_of(X)
    wheel_target = -V[..., jnp.array([0, 1, 0, 1])]
    tau = cfg.KD_WHEEL * (wheel_target - qd[..., 6 + WHEEL])
    c = c + cfg.W_TAU * jnp.sum(tau ** 2, axis=-1)

    first = jnp.broadcast_to(u_prev, V[:, :1].shape)
    dV = jnp.diff(V, axis=1, prepend=first)
    c = c + cfg.R * jnp.sum(V ** 2, axis=-1) + cfg.Rd * jnp.sum(dV ** 2, axis=-1)
    return c

def cost_walk(X, P, V, ref, cmd, u_prev, cfg, leg_range):
    """Walking cost of each control step of each rollout, shape (K, H).

    X: (K, H, 46) states.   
    P: (K, H, 4, 3) wheel centres.   
    V: (K, H, 16) actions (action units).
    ref: (H, 3).   
    cmd: jnp [v, w].   
    u_prev: (16,) action sent last tick.   
    leg_range: (12, 2) [rad].
    """
    # 1. Body Tracking costs
    c = state_cost(X, ref, cmd, cfg)
    q, qd = qpos_of(X), qvel_of(X)

    # 2. Cost of action changes between steps
    first = jnp.broadcast_to(u_prev, V[:, :1].shape) # Prepend the previous vector in so we can get differences for all steps
    dV = jnp.diff(V, axis=1, prepend=first)                  # (K, H, 16)

    # 3. Wheel effort costs
    scale_w = jnp.asarray(cfg.ACTION_SCALE)[WHEEL]           # 5.0 each
    w_tgt = scale_w * V[..., WHEEL]                          # target wheel speed (K, H, 4)
    dw = scale_w * dV[..., WHEEL]
    tau = cfg.KD_WHEEL * (w_tgt - qd[..., 6 + WHEEL])        # wheel torque the PD would apply
    c = c + cfg.R * jnp.sum(w_tgt ** 2, -1) + cfg.Rd * jnp.sum(dw ** 2, -1) + cfg.W_TAU * jnp.sum(tau ** 2, -1)

    # 4. Legs: Effort and smoothness in action  units
    c = c + cfg.R_LEG * jnp.sum(V[..., LEG] ** 2, -1) + cfg.RD_LEG * jnp.sum(dV[..., LEG] ** 2, -1)

    # Base angular rate: roll and pitch only, so turning (yaw) is free but body wobble costs
    c = c + cfg.W_ANGRATE * (qd[..., 3] ** 2 + qd[..., 4] ** 2)

    # 5. Posture
    q_leg = q[..., 7 + LEG]
    excess = jax.nn.relu(jnp.abs(q_leg - jnp.asarray(cfg.STAND_Q)) - cfg.POSTURE_DEADBAND)   # 0 within the deadband
    c = c + cfg.W_POSTURE * jnp.sum(excess ** 2, -1)

    # 6. Joint limits: zero until within LEG_MARGIN of a limit, then grows quadratically
    lo = jnp.asarray(leg_range[:, 0]) + cfg.LEG_MARGIN
    hi = jnp.asarray(leg_range[:, 1]) - cfg.LEG_MARGIN
    c = c + cfg.W_LIMIT * jnp.sum(jax.nn.relu(q_leg - hi) ** 2 + jax.nn.relu(lo - q_leg) ** 2, -1)

    # 7. Clearance: wheel centres closer than CLEAR_MIN in x-y
    xy = P[..., :2]                                          # (K, H, 4, 2)
    d = jnp.linalg.norm(xy[..., CLEAR_PAIRS[:, 0], :] - xy[..., CLEAR_PAIRS[:, 1], :], axis=-1)   # (K, H, 4)
    c = c + cfg.W_CLEAR * jnp.sum(jax.nn.relu(cfg.CLEAR_MIN - d) ** 2, -1)
    return c







