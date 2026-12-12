"""MPPI costs in JAX: rolling (a line-for-line port of cost.py), walking and stepping."""
import jax
import jax.numpy as jnp
import numpy as np

from m20_mppi.config import MPPIConfig, RollConfig
from m20_mppi.model import LEG, WHEEL, qpos_of, qvel_of
from m20_mppi_jax.gait import foot_ref, stance_mask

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

def leg_terms(X, P, V, u_prev, cfg, leg_range, q_nom=None, posture_w=None):
    """Cost terms shared by walking and stepping, shape (K, H).

    Wheel effort, leg effort and smoothness, base roll / pitch rate, posture, joint limits
    and wheel clearance. Arguments as in cost_walk. q_nom: the pose posture is measured from,
    (12,) or (H, 12) [rad]; STAND_Q if None. posture_w: (H, 12) weight per joint and step on the
    posture term; 1 if None.
    """
    q, qd = qpos_of(X), qvel_of(X)

    # Action changes between steps; u_prev is prepended so step 0 has one too
    first = jnp.broadcast_to(u_prev, V[:, :1].shape)
    dV = jnp.diff(V, axis=1, prepend=first)                  # (K, H, 16)

    # Wheel effort, in rad/s as in rolling
    scale_w = jnp.asarray(cfg.ACTION_SCALE)[WHEEL]           # 5.0 each
    w_tgt = scale_w * V[..., WHEEL]                          # target wheel speed (K, H, 4)
    dw = scale_w * dV[..., WHEEL]
    tau = cfg.KD_WHEEL * (w_tgt - qd[..., 6 + WHEEL])        # wheel torque the PD would apply
    c = cfg.R * jnp.sum(w_tgt ** 2, -1) + cfg.Rd * jnp.sum(dw ** 2, -1) + cfg.W_TAU * jnp.sum(tau ** 2, -1)

    # Leg effort and smoothness, in action units
    c = c + cfg.R_LEG * jnp.sum(V[..., LEG] ** 2, -1) + cfg.RD_LEG * jnp.sum(dV[..., LEG] ** 2, -1)

    # Base angular rate: roll and pitch only, so turning (yaw) is free but body wobble costs
    c = c + cfg.W_ANGRATE * (qd[..., 3] ** 2 + qd[..., 4] ** 2)

    # Posture: zero within POSTURE_DEADBAND of STAND_Q
    q_leg = q[..., 7 + LEG]
    q_nom = jnp.asarray(cfg.STAND_Q) if q_nom is None else q_nom
    excess = jax.nn.relu(jnp.abs(q_leg - q_nom) - cfg.POSTURE_DEADBAND) ** 2
    if posture_w is not None:
        excess = excess * posture_w
    c = c + cfg.W_POSTURE * jnp.sum(excess, -1)

    # Joint limits: zero until within LEG_MARGIN of a limit, then grows quadratically
    lo = jnp.asarray(leg_range[:, 0]) + cfg.LEG_MARGIN
    hi = jnp.asarray(leg_range[:, 1]) - cfg.LEG_MARGIN
    c = c + cfg.W_LIMIT * jnp.sum(jax.nn.relu(q_leg - hi) ** 2 + jax.nn.relu(lo - q_leg) ** 2, -1)

    # Clearance: wheel centres closer than CLEAR_MIN in x-y
    xy = P[..., :2]                                          # (K, H, 4, 2)
    d = jnp.linalg.norm(xy[..., CLEAR_PAIRS[:, 0], :] - xy[..., CLEAR_PAIRS[:, 1], :], axis=-1)   # (K, H, 4)
    c = c + cfg.W_CLEAR * jnp.sum(jax.nn.relu(cfg.CLEAR_MIN - d) ** 2, -1)
    return c


def cost_walk(X, P, V, ref, cmd, u_prev, cfg, leg_range):
    """Walking cost of each control step of each rollout, shape (K, H).

    X: (K, H, 46) states.
    P: (K, H, 4, 3) wheel centres.
    V: (K, H, 16) actions (action units).
    ref: (H, 3).
    cmd: jnp [v, w, vy] (vy unused here).
    u_prev: (16,) action sent last tick.
    leg_range: (12, 2) [rad].
    """
    return state_cost(X, ref, cmd, cfg) + leg_terms(X, P, V, u_prev, cfg, leg_range)


def foot_cost(P, phase, z_stance, cfg):
    """W_FOOT * sum over wheels of (wheel-centre height - gait reference)^2, shape (K, H).

    P[:, h] is the wheels at h * DT, and phase[h] (H, 4) is the clock at the same time.
    """
    z_ref = foot_ref(phase, z_stance, cfg)                   # (H, 4)
    return cfg.W_FOOT * jnp.sum((P[..., 2] - z_ref) ** 2, -1)


def slip_cost(X, P, phase, cfg):
    """W_SLIP * sum over stance wheels of wheel-centre speed^2, shape (K, H).

    Speed over step h is (P[:, h+1] - P[:, h]) / DT, counted when the wheel is in stance at both
    ends. "braked": the whole x-y speed. "rolling": only the part along the base's y axis (the
    wheel axle at hipx 0), so rolling along the wheel is free. The last step has no speed: 0.
    """
    v = (P[:, 1:, :, :2] - P[:, :-1, :, :2]) / cfg.DT        # (K, H-1, 4, 2)
    st = stance_mask(phase, cfg)
    st = st[:-1] * st[1:]                                    # (H-1, 4)
    if cfg.WHEEL_MODE == "rolling":
        yaw = yaw_of(X[:, :-1])[..., None]                   # X[:, h] is the state at (h+1) * DT
        s2 = (-jnp.sin(yaw) * v[..., 0] + jnp.cos(yaw) * v[..., 1]) ** 2
    else:
        s2 = jnp.sum(v ** 2, -1)
    c = cfg.W_SLIP * jnp.sum(st * s2, -1)                    # (K, H-1)
    return jnp.pad(c, ((0, 0), (0, 1)))


def cost_gait(X, P, V, ref, cmd, u_prev, extra, z_stance, cfg, leg_range):
    """Stepping cost of each control step of each rollout, shape (K, H).

    As cost_walk, plus wheel height against the gait clock, stance slip, sideways speed,
    along-track position, yaw rate, base vertical speed and (optionally) leg torque. extra = (phase (H, 4) from gait_phase, bias (H, 16) the swing
    template in action units); posture is measured from STAND_Q + the template.
    z_stance: wheel-centre height on the ground [m].   cmd: jnp [v, w, vy].
    """
    phase, bias = extra
    q_nom = jnp.asarray(cfg.STAND_Q) + jnp.asarray(cfg.ACTION_SCALE)[LEG] * bias[:, LEG]   # (H, 12)
    # Posture weight: hipx always 1; hipy / knee 1 in stance, SWING_POSTURE in swing. X[:, h] is at (h+1) * DT
    st = stance_mask((phase + cfg.DT * cfg.GAIT_FREQ) % 1.0, cfg)                          # (H, 4)
    w_leg = st + (1.0 - st) * cfg.SWING_POSTURE
    posture_w = jnp.stack([jnp.ones_like(w_leg), w_leg, w_leg], axis=-1).reshape(-1, 12)   # (H, 12) hipx, hipy, knee
    c = state_cost(X, ref, cmd, cfg) + leg_terms(X, P, V, u_prev, cfg, leg_range, q_nom, posture_w)
    c = c + foot_cost(P, phase, z_stance, cfg) + slip_cost(X, P, phase, cfg)

    # What state_cost leaves out: sideways speed, along-track position, yaw rate
    q, qd = qpos_of(X), qvel_of(X)
    yaw = yaw_of(X)
    v_lat = -qd[..., 0] * jnp.sin(yaw) + qd[..., 1] * jnp.cos(yaw)
    e_lon = jnp.cos(ref[:, 2]) * (q[..., 0] - ref[:, 0]) + jnp.sin(ref[:, 2]) * (q[..., 1] - ref[:, 1])
    c = c + cfg.W_VY * (v_lat - cmd[2]) ** 2 + cfg.W_LON * e_lon ** 2 + cfg.W_WZ * (qd[..., 5] - cmd[1]) ** 2
    c = c + cfg.W_VZ * qd[..., 2] ** 2                       # base bounce

    if cfg.W_TAU_LEG > 0:                                    # leg PD torque, as the actuators apply it
        scale = jnp.asarray(cfg.ACTION_SCALE)[LEG]
        target = jnp.asarray(cfg.STAND_Q) + scale * V[..., LEG]
        tau = cfg.KP_LEG * (target - q[..., 7 + LEG]) - cfg.KD_LEG * qd[..., 6 + LEG]
        c = c + cfg.W_TAU_LEG * jnp.sum(tau ** 2, -1)
    return c


# Hybrid cost: each term's components, and the config weight on each
HYBRID_TERMS = {"track": ("v", "wz", "pos", "heading", "z", "tilt", "angrate"), "stance": ("foot_xy", "foot_z", "qd_leg"),
                "energy": ("tau_leg", "tau_wheel"), "smooth": ("d_wheel", "d_leg")}
HYBRID_WEIGHTS = {"v": "W_V", "wz": "W_WZ", "pos": "W_POS", "heading": "W_HEADING", "z": "W_Z", "tilt": "W_TILT", "angrate": "W_ANGRATE",
                  "foot_xy": "W_FOOT_XY", "foot_z": "W_FOOT_Z", "qd_leg": "W_QD_LEG", "tau_leg": "W_TAU_LEG", "tau_wheel": "W_TAU",
                  "d_wheel": "Rd", "d_leg": "RD_LEG"}


def hybrid_components(X, P, V, ref, cmd, u_prev, cfg, foot_nom, z_nom, z_stance, phase):
    """The hybrid cost's components, unweighted, by name, each (K, H). Arguments as in cost_hybrid.

    v        base velocity error in the heading frame, forward and sideways [(m/s)^2]
    wz       yaw-rate error [(rad/s)^2]
    pos      base x-y distance from the reference point [m^2]
    heading  heading error from the reference [rad^2]
    z        height error from z_nom [m^2]
    tilt     qx^2 + qy^2 of the base quaternion, sin^2(tilt / 2); DIAL-MPC's upright |R z - z|^2 is 4x this
    angrate  base roll and pitch rate, wx^2 + wy^2 [(rad/s)^2]
    foot_xy  wheel-centre x-y offset from foot_nom (base heading frame), summed over wheels [m^2]
    foot_z   wheel-centre height from the gait clock's reference (gait.foot_ref), summed over wheels [m^2]
    qd_leg   leg joint speed, summed over the 12 joints [(rad/s)^2]
    tau_leg  leg PD torque, summed over the 12 joints [(Nm)^2]
    tau_wheel  wheel torque, summed over the 4 wheels [(Nm)^2]
    d_wheel  wheel target change between steps (u_prev before step 0) [(rad/s)^2]
    d_leg    leg action change between steps [action^2]
    """
    q, qd = qpos_of(X), qvel_of(X)
    yaw = yaw_of(X)
    c, s = jnp.cos(yaw), jnp.sin(yaw)
    out = {}

    v_fwd = qd[..., 0] * c + qd[..., 1] * s
    v_side = -qd[..., 0] * s + qd[..., 1] * c
    out["v"] = (v_fwd - cmd[0]) ** 2 + (v_side - cmd[2]) ** 2
    out["wz"] = (qd[..., 5] - cmd[1]) ** 2
    out["pos"] = (q[..., 0] - ref[:, 0]) ** 2 + (q[..., 1] - ref[:, 1]) ** 2
    out["heading"] = wrap_angle(yaw - ref[:, 2]) ** 2
    out["z"] = (q[..., 2] - z_nom) ** 2
    out["tilt"] = q[..., 4] ** 2 + q[..., 5] ** 2
    out["angrate"] = qd[..., 3] ** 2 + qd[..., 4] ** 2

    dx, dy = P[..., 0] - q[..., 0, None], P[..., 1] - q[..., 1, None]      # (K, H, 4) wheel minus base, world
    fx, fy = c[..., None] * dx + s[..., None] * dy, -s[..., None] * dx + c[..., None] * dy
    out["foot_xy"] = jnp.sum((fx - foot_nom[:, 0]) ** 2 + (fy - foot_nom[:, 1]) ** 2, -1)
    out["foot_z"] = jnp.sum((P[..., 2] - foot_ref(phase, z_stance, cfg)) ** 2, -1)
    qd_leg = qd[..., 6 + LEG]
    out["qd_leg"] = jnp.sum(qd_leg ** 2, -1)

    scale = jnp.asarray(cfg.ACTION_SCALE)
    q_tgt = jnp.asarray(cfg.STAND_Q) + scale[LEG] * V[..., LEG]
    out["tau_leg"] = jnp.sum((cfg.KP_LEG * (q_tgt - q[..., 7 + LEG]) - cfg.KD_LEG * qd_leg) ** 2, -1)
    out["tau_wheel"] = jnp.sum((cfg.KD_WHEEL * (scale[WHEEL] * V[..., WHEEL] - qd[..., 6 + WHEEL])) ** 2, -1)

    dV = jnp.diff(V, axis=1, prepend=jnp.broadcast_to(u_prev, V[:, :1].shape))
    out["d_wheel"] = jnp.sum((scale[WHEEL] * dV[..., WHEEL]) ** 2, -1)
    out["d_leg"] = jnp.sum(dV[..., LEG] ** 2, -1)
    return out


def cost_hybrid(X, P, V, ref, cmd, u_prev, cfg, foot_nom, z_nom, z_stance, phase, blend):
    """Hybrid rolling / stepping cost (HybridConfig): its four terms by name, each (K, H), each a weighted
    sum of hybrid_components (weights in HYBRID_WEIGHTS); the last step's track is multiplied by Qf.

    X: (K, H, 46) states.   P: (K, H, 4, 3) wheel centres.   V: (K, H, 16) actions, bias included.
    ref: (H, 3) reference poses.   cmd: jnp [v, w, vy].   u_prev: (16,) action sent last tick.
    foot_nom: (4, 2) each wheel's x-y relative to the base in the settled nominal pose (base heading frame) [m].
    z_nom: base height in the settled nominal pose [m].   z_stance: wheel-centre height on the ground [m].
    phase: (H, 4) gait clock (gait.gait_phase).   blend: scalar in [0, 1] multiplying foot_z's weight.
    """
    comp = hybrid_components(X, P, V, ref, cmd, u_prev, cfg, foot_nom, z_nom, z_stance, phase)
    w = {n: getattr(cfg, f) * (blend if n == "foot_z" else 1.0) for n, f in HYBRID_WEIGHTS.items()}
    terms = {t: sum(w[n] * comp[n] for n in names) for t, names in HYBRID_TERMS.items()}
    terms["track"] = terms["track"].at[:, -1].multiply(cfg.Qf)
    return terms
