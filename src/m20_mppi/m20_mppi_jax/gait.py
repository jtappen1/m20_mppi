"""Gait clock and wheel-height reference for GaitController (docs/gait_plan.md).

Phases are built on the CPU each tick and passed to the GPU as an array, so a new
clock time never recompiles. foot_ref and stance_mask use jnp, so they run inside
the jitted cost and on NumPy arrays alike.
"""
import jax.numpy as jnp
import mujoco
import numpy as np

from m20_mppi.config import GaitConfig


def gait_phase(t0: float, cfg: GaitConfig) -> np.ndarray:
    """Each leg's phase in [0, 1) at each rollout step, shape (H, 4).

    Row h is the phase at t0 + h * DT, the time of the wheel positions P[:, h].
    """
    t = t0 + cfg.DT * np.arange(cfg.H)
    return (t[:, None] * cfg.GAIT_FREQ + np.asarray(cfg.GAIT_OFFSET)) % 1.0


def stance_mask(phase, cfg: GaitConfig):
    """1.0 where the leg is in stance (phase < DUTY), else 0.0. Same shape as phase."""
    return (phase < cfg.DUTY).astype(jnp.float32)


def swing_bump(phase, cfg: GaitConfig):
    """Lift shape in [0, 1], same shape as phase: 0 in stance, 1 at mid-swing (SWING_PROFILE)."""
    s = jnp.clip((phase - cfg.DUTY) / (1.0 - cfg.DUTY), 0.0, 1.0)   # 0 -> 1 across the swing, 0 in stance
    if cfg.SWING_PROFILE == "cosine":
        return 0.5 * (1.0 - jnp.cos(2.0 * jnp.pi * s))              # zero speed at lift-off and touchdown
    return jnp.sin(jnp.pi * s)


def foot_ref(phase, z_stance, cfg: GaitConfig):
    """Wheel-centre height reference [m], same shape as phase: z_stance + SWING_APEX x swing_bump."""
    return z_stance + cfg.SWING_APEX * swing_bump(phase, cfg)


def stance_height(model: mujoco.MjModel, wheel_body) -> float:
    """Wheel-centre height on flat ground [m]: the radius of the wheels' collision cylinders.

    Not the kinematics at (Z_STAND, STAND_Q): Z_STAND is the height after the legs sag from
    STAND_Q, so those kinematics put the wheels ~1.3 cm into the ground.
    """
    r = [model.geom_size[g, 0] for g in range(model.ngeom)
         if model.geom_bodyid[g] in set(np.asarray(wheel_body).tolist())
         and model.geom_contype[g] and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER]
    if len(r) != 4 or not np.allclose(r, r[0]):
        raise ValueError(f"expected 4 equal wheel collision cylinders, found radii {r}")
    return float(r[0])


def swing_template(model: mujoco.MjModel, wheel_body, cfg: GaitConfig) -> np.ndarray:
    """Leg offsets from STAND_Q at swing apex [rad], shape (4, 2): (hipy, knee) for fl, fr, hl, hr.

    Solved by IK on the base-fixed kinematics: raise each wheel centre by SWING_APEX plus the
    stance sag (at Z_STAND the STAND_Q kinematics sit z_stance - z below the ground; an unloaded
    leg springs back by that much) and keep it at the same x under the hip.
    """
    from m20_mppi.model import LEG
    d = mujoco.MjData(model)
    d.qpos[2], d.qpos[3] = cfg.Z_STAND, 1.0
    d.qpos[7 + LEG] = cfg.STAND_Q
    body = np.asarray(wheel_body)
    mujoco.mj_kinematics(model, d)
    p0 = d.xpos[body].copy()
    sag = stance_height(model, wheel_body) - p0[:, 2].mean()
    out = np.zeros((4, 2))
    for leg in range(4):
        idx = 7 + 4 * leg + np.array([1, 2])          # qpos of this leg's hipy and knee
        goal = p0[leg, [0, 2]] + [0.0, cfg.SWING_APEX + sag]
        q = d.qpos.copy()
        for _ in range(20):                           # Newton on (x, z) of the wheel centre
            d.qpos[:] = q
            mujoco.mj_kinematics(model, d)
            err = goal - d.xpos[body[leg], [0, 2]]
            if np.abs(err).max() < 1e-6:
                break
            J = np.empty((2, 2))
            for j in range(2):
                d.qpos[:] = q
                d.qpos[idx[j]] += 1e-6
                mujoco.mj_kinematics(model, d)
                J[:, j] = (d.xpos[body[leg], [0, 2]] - (goal - err)) / 1e-6
            q[idx] += np.linalg.solve(J, err)
        out[leg] = q[idx] - np.asarray(cfg.STAND_Q)[3 * leg + np.array([1, 2])]
    return out


def template_actions(phase, offsets, cfg: GaitConfig) -> np.ndarray:
    """Swing template in action units, shape (H, 16): offsets (4, 2) [rad] x SWING_TEMPLATE x
    swing_bump, on each swing leg's hipy and knee; 0 in stance and on hipx and wheels."""
    bump = np.asarray(swing_bump(np.asarray(phase), cfg)) * cfg.SWING_TEMPLATE   # (H, 4)
    scale = np.asarray(cfg.ACTION_SCALE)
    T = np.zeros((len(bump), 16))
    for leg in range(4):
        for j, joint in enumerate((1, 2)):            # hipy, knee
            a = 4 * leg + joint
            T[:, a] = bump[:, leg] * offsets[leg, j] / scale[a]
    return T
