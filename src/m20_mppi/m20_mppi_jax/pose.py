"""Leg poses for the walking controllers: a crouch by IK, as actions, and where a pose settles under load."""
import mujoco
import numpy as np

from m20_mppi.config import WalkConfig
from m20_mppi.model import LEG


def leg_offsets(model: mujoco.MjModel, wheel_body, cfg: WalkConfig, dz: float) -> np.ndarray:
    """Leg offsets from STAND_Q [rad], shape (4, 2): (hipy, knee) for fl, fr, hl, hr, that raise each
    wheel centre by dz relative to the base and keep it at the same x under the hip.

    IK (Newton on the wheel's x, z) on the base-fixed kinematics. Raising the wheels by dz is the
    same as lowering the base by dz, so leg_offsets(dz=CROUCH) is the crouched pose.
    """
    out = np.zeros((4, 2))
    if dz == 0:
        return out
    d = mujoco.MjData(model)
    d.qpos[2], d.qpos[3] = cfg.Z_STAND, 1.0
    d.qpos[7 + LEG] = cfg.STAND_Q
    body = np.asarray(wheel_body)
    mujoco.mj_kinematics(model, d)
    p0 = d.xpos[body].copy()
    for leg in range(4):
        idx = 7 + 4 * leg + np.array([1, 2])          # qpos of this leg's hipy and knee
        goal = p0[leg, [0, 2]] + [0.0, dz]
        q = d.qpos.copy()
        for _ in range(30):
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
        else:
            raise ValueError(f"leg_offsets: IK did not converge for leg {leg}, dz {dz} m")
        out[leg] = q[idx] - np.asarray(cfg.STAND_Q)[3 * leg + np.array([1, 2])]
    return out


def pose_actions(offsets, cfg: WalkConfig, hip_tuck: float = 0.0) -> np.ndarray:
    """A pose's (hipy, knee) offsets (4, 2) [rad], and hipx hip_tuck [rad] inward, as the 16 actions
    [action units]; 0 on the wheels."""
    scale = np.asarray(cfg.ACTION_SCALE)
    a = np.zeros(16)
    for leg in range(4):
        a[4 * leg] = (1 if leg % 2 == 0 else -1) * hip_tuck / scale[4 * leg]   # inward is + on the left, - on the right
        for j, joint in enumerate((1, 2)):            # hipy, knee
            a[4 * leg + joint] = offsets[leg, j] / scale[4 * leg + joint]
    return a


def settled(model: mujoco.MjModel, wheel_body, cfg: WalkConfig, actions, seconds: float = 2.0):
    """Hold actions (16,) [action units] on flat ground for this long in model (the rollout model, so it
    sags as the rollouts do); returns (wheel x-y relative to the base, base yaw 0 (4, 2) [m], base height [m]).

    At the RL's leg gains the legs sag under load, so the wheels sit further out and the base lower than the
    kinematics of the targets say; the controllers' references come from here, sag included.
    """
    d = mujoco.MjData(model)
    d.qpos[2], d.qpos[3] = cfg.Z_STAND, 1.0
    d.qpos[7 + LEG] = cfg.STAND_Q
    ctrl = np.asarray(cfg.ACTION_SCALE) * np.asarray(actions)
    ctrl[LEG] += np.asarray(cfg.STAND_Q)
    d.ctrl[:] = ctrl
    for _ in range(round(seconds / model.opt.timestep)):
        mujoco.mj_step(model, d)
    mujoco.mj_kinematics(model, d)                    # xpos for the final qpos
    q = d.qpos
    yaw = np.arctan2(2 * (q[3] * q[6] + q[4] * q[5]), 1 - 2 * (q[5] ** 2 + q[6] ** 2))
    c, s = np.cos(yaw), np.sin(yaw)
    rel = d.xpos[np.asarray(wheel_body), :2] - q[:2]
    return np.stack([c * rel[:, 0] + s * rel[:, 1], -s * rel[:, 0] + c * rel[:, 1]], axis=1), float(q[2])
