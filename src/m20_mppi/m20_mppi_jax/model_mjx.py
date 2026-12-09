"""The MuJoCo model MPPI simulates in its rollouts."""
import mujoco
from mujoco import rollout
from mujoco import mjx
import numpy as np
import jax
import jax.numpy as jnp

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
        m = load_mppi_model(xml_path, cfg)
        m.opt.iterations = cfg.SOLVER_ITERS
        m.opt.ls_iterations = cfg.SOLVER_LS_ITERS
        self.mx = mjx.put_model(m, impl="warp")

        #  The normal MuJoCo model
        self.model = m

        if (self.mx.nq, self.model.nv) != (NQ, NV):
            raise ValueError(f"expected nq={NQ}, nv={NV}, found {self.model.nq}, {self.model.nv}")

        # Set up the starting position, set height, w, and initial standing position configs.
        d = mujoco.MjData(self.model)
        d.qpos[2], d.qpos[3] = cfg.Z_STAND, 1.0
        d.qpos[7 + LEG] = cfg.STAND_Q

        mujoco.mj_forward(self.model, d)

        template = mjx.put_data(self.model, d, impl="warp", naconmax=cfg.NCON_PER_SAMPLE * cfg.K, njmax=cfg.NJMAX)
        qpos_k = jnp.tile(jnp.asarray(d.qpos, jnp.float32), (cfg.K, 1))

        self.dx0 = jax.jit(jax.vmap(lambda q: mjx.forward(self.mx, template.replace(qpos=q))))(qpos_k)

        self.stand_q = jnp.asarray(cfg.STAND_Q, jnp.float32)


    def state(self, qpos, qvel) -> np.ndarray:
        """Pack qpos (23) and qvel (22) into a MuJoCo state vector x0 (46)."""
        return jnp.concatenate([jnp.zeros(1), qpos, qvel]).astype(jnp.float32)   # [time, qpos, qvel] = 46

    def to_ctrl(self, V) -> np.ndarray:
        """Turn MPPI controls (K, H, 2) into MuJoCo ctrl (K, H*SUB, 16)."""
        K, H, _ = V.shape
        ctrl = jnp.zeros((K, H, 16))
        ctrl = ctrl.at[..., LEG].set(self.stand_q)                    # NumPy: ctrl[..., LEG] = stand_q
        ctrl = ctrl.at[..., WHEEL].set(-V[..., jnp.array([0, 1, 0, 1])])
        return jnp.repeat(ctrl, self.cfg.SUB, axis=1)

    def rollout(self, x0, V) -> np.ndarray:
        """Roll out every control sequence in V from x0, on the GPU.

        x0: (46,) from state().  V: (K, H, 2) wheel speeds. V is K candidate action sequences, U + smoothed noise.
        Returns the states at the end of each control step, shape (K, H, 46),
        the same layout as the CPU model: [time, qpos, qvel].
        Call it inside jax.jit; the first call compiles.
        """
        # x0 is the current state we are in, measured from the plant or robot.
        dx = jax.vmap(lambda d: mjx.set_state(self.mx, d, x0, STATE_SPEC))(self.dx0)
        ctrl = jnp.swapaxes(self.to_ctrl(V), 0, 1)          # (H*SUB, K, 16): time first, for the scan

        def physics_step(dx, c):                            # one physics step for all K robots
            dx = jax.vmap(lambda d, u: mjx.step(self.mx, d.replace(ctrl=u)))(dx, c)
            x = jax.vmap(lambda d: mjx.get_state(self.mx, d, STATE_SPEC))(dx)   # (K, 46), mj_getState on the GPU
            return dx, x

        _, X = jax.lax.scan(physics_step, dx, ctrl)        # (H*SUB, K, 46)
        X = X[self.cfg.SUB - 1::self.cfg.SUB]               # end of each control step: (H, K, 46)
        return jnp.swapaxes(X, 0, 1)            


    def close(self):
        """Stop the rollout threads. (NOT needed in GPU version)"""
        pass

