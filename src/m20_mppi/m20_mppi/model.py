"""The MuJoCo model MPPI simulates in its rollouts."""
import mujoco
from mujoco import rollout
import numpy as np

from m20_mppi.config import MPPIConfig

# Actuator and joint order in M20.xml / M20_MPPI.xml: fl, fr, hl, hr, each (hipx, hipy, knee, wheel)
LEG = np.array([i for i in range(16) if i % 4 != 3])  # 12 leg actuators
WHEEL = np.array([3, 7, 11, 15])                      # fl, fr, hl, hr wheels

NQ = 23   # free joint (x, y, z, qw, qx, qy, qz) + 16 joints
NV = 22   # free joint (vx, vy, vz in world, wx, wy, wz in body) + 16 joints
STATE_SPEC = mujoco.mjtState.mjSTATE_FULLPHYSICS



def load_mppi_model(xml_path, cfg: MPPIConfig) -> mujoco.MjModel:
    """Load M20_MPPI.xml, set its timestep from cfg, and check its PD gains match cfg.

    The timestep comes from cfg.SIM_DT (the XML's 0.02 is just the default), so
    benchmarks and model checks can try other steps. The gains must match what
    sdk_deploy sends, so a mismatch raises instead of being overwritten.
    """
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    model.opt.timestep = cfg.SIM_DT

    problems = []
    if model.nu != 16:
        problems.append(f"expected 16 actuators, found {model.nu}")
    else:
        kp = model.actuator_gainprm[LEG, 0]    # position actuator: gain = kp
        kd = -model.actuator_biasprm[LEG, 2]   # position actuator: bias = [0, -kp, -kv]
        kw = model.actuator_gainprm[WHEEL, 0]  # velocity actuator: gain = kv
        if not np.allclose(kp, cfg.KP_LEG):
            problems.append(f"leg kp {np.unique(kp)} != KP_LEG {cfg.KP_LEG}")
        if not np.allclose(kd, cfg.KD_LEG):
            problems.append(f"leg kv {np.unique(kd)} != KD_LEG {cfg.KD_LEG}")
        if not np.allclose(kw, cfg.KD_WHEEL):
            problems.append(f"wheel kv {np.unique(kw)} != KD_WHEEL {cfg.KD_WHEEL}")
        arm = model.dof_armature[6 + WHEEL]    # dofs: 6 for the free joint, then the 16 joints in actuator order
        if not np.allclose(arm, cfg.WHEEL_ARMATURE):
            problems.append(f"wheel armature {np.unique(arm)} != WHEEL_ARMATURE {cfg.WHEEL_ARMATURE}")
    if problems:
        raise ValueError(f"{xml_path} does not match the config: " + "; ".join(problems))
    return model


class M20Model:
    def __init__(self, xml_path, cfg: MPPIConfig):
        self.cfg = cfg
        self.model = load_mppi_model(xml_path, cfg)

        if (self.model.nq, self.model.nv) != (NQ, NV):
            raise ValueError(f"expected nq={NQ}, nv={NV}, found {self.model.nq}, {self.model.nv}")
        self.nstate = mujoco.mj_stateSize(self.model, STATE_SPEC)   # 1 + 23 + 22 = 46

        # One MjData per thread for the rollouts, plus one to build states in.
        self.datas = [mujoco.MjData(self.model) for _ in range(cfg.NTHREAD)]
        self.scratch = mujoco.MjData(self.model)

        self.pool = rollout.Rollout(nthread=cfg.NTHREAD)

        self.stand_q = np.array(cfg.STAND_Q)

    def state(self, qpos, qvel) -> np.ndarray:
        """Pack qpos (23) and qvel (22) into a MuJoCo state vector x0 (46)."""
        self.scratch.qpos[:] = qpos
        self.scratch.qvel[:] = qvel
        x0 = np.empty(self.nstate)
        mujoco.mj_getState(self.model, self.scratch, x0, STATE_SPEC)
        return x0

    def to_ctrl(self, V) -> np.ndarray:
        """Turn MPPI controls (K, H, 2) into MuJoCo ctrl (K, H*SUB, 16)."""
        K, H, _ = V.shape
        ctrl = np.empty((K, H, self.model.nu))
        ctrl[..., LEG] = self.stand_q
        # fl, fr, hl, hr <- left, right, left, right. Negated: the wheel axes
        # point along -Y, so forward rolling is a negative joint velocity.
        ctrl[..., WHEEL] = -V[..., [0, 1, 0, 1]]
        # Hold each control step for SUB physics steps.
        return np.repeat(ctrl, self.cfg.SUB, axis=1)

    def rollout(self, x0, V) -> np.ndarray:
        """Roll out every control sequence in V from x0.

        Returns the states at the end of each control step, shape (K, H, 46).
        """
        ctrl = self.to_ctrl(V)
        # x0[None] has a batch dimension of 1; MuJoCo copies it to all K rollouts.
        states, _ = self.pool.rollout(self.model, self.datas, x0[None], ctrl)
        # states[:, j] is the state after physics step j. Keep the last physics
        # step of each control step: j = SUB-1, 2*SUB-1, ...
        return states[:, self.cfg.SUB - 1::self.cfg.SUB]

    def close(self):
        """Stop the rollout threads."""
        self.pool.close()

def qpos_of(X):
    return X[..., 1:1 + NQ]


def qvel_of(X):
    return X[..., 1 + NQ:1 + NQ + NV]


def yaw_of(X):
    """Base yaw [rad] from the free joint quaternion (w, x, y, z)."""
    w, x, y, z = (X[..., 4 + i] for i in range(4))
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

