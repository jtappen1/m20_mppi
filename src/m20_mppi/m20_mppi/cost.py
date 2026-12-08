"""Step 4: the MPPI cost for rolling."""
import numpy as np

from m20_mppi.config import RollConfig
from m20_mppi.model import WHEEL, qpos_of, qvel_of, yaw_of
from m20_mppi.reference import Command


def wrap_angle(a):
    """Wrap angles to [-pi, pi)."""
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def cost(X, V, ref, cmd: Command, cfg: RollConfig, u_prev=None) -> np.ndarray:
    """Cost of each control step of each rollout, shape (K, H).

    X: rollout states (K, H, 46) from M20Model.rollout.
    V: the controls (K, H, 2) that produced X.
    ref: reference poses (H, 3) from Reference.update.
    cmd: the command; its v is the target forward speed.
    u_prev: the control sent to the robot last tick (2,). If given, the change
            from it to each sample's first step is penalised too, so the plan
            stays smooth from one tick to the next.
    """
    q, qd = qpos_of(X), qvel_of(X)
    x, y, z = q[..., 0], q[..., 1], q[..., 2]
    qx, qy = q[..., 4], q[..., 5]                 # base quaternion is (w, x, y, z) at qpos[3:7]
    yaw = yaw_of(X)
    ref_x, ref_y, ref_yaw = ref[:, 0], ref[:, 1], ref[:, 2]   # (H,), broadcast over K

    # The free joint's linear velocity is in the world frame; project it onto the heading.
    v_fwd = qd[..., 0] * np.cos(yaw) + qd[..., 1] * np.sin(yaw)
    # Heading error, 
    e_heading = wrap_angle(yaw - ref_yaw)
    # Lateral error
    # Sideways distance from the reference point, measured across the reference heading.
    e_lat = -np.sin(ref_yaw) * (x - ref_x) + np.cos(ref_yaw) * (y - ref_y)

    # State errors, 
    c = (cfg.W_V * (v_fwd - cmd.v) ** 2
         + cfg.W_HEADING * e_heading ** 2
         + cfg.W_LAT * e_lat ** 2
         + cfg.W_Z * (z - cfg.Z_STAND) ** 2
         + cfg.W_TILT * (qx ** 2 + qy ** 2))
    c[:, -1] *= cfg.Qf                            # weight the state at the end of the horizon more

    # Wheel torque the PD would apply: large when the wheels push against the ground
    # or against each other (scrubbing) instead of rolling freely.
    wheel_target = -V[..., [0, 1, 0, 1]]          # fl, fr, hl, hr, MJCF signs (forward is negative)
    tau = cfg.KD_WHEEL * (wheel_target - qd[..., 6 + WHEEL])
    c += cfg.W_TAU * np.sum(tau ** 2, axis=-1)

    first = V[:, :1] if u_prev is None else np.broadcast_to(u_prev, V[:, :1].shape)
    dV = np.diff(V, axis=1, prepend=first)        # change between consecutive control steps
    c += cfg.R * np.sum(V ** 2, axis=-1) + cfg.Rd * np.sum(dV ** 2, axis=-1)
    return c