"""The MuJoCo model MPPI simulates in its rollouts."""
import mujoco
from mujoco import rollout
from mujoco import mjx
import numpy as np
import jax
import jax.numpy as jnp

from m20_mppi.config import MPPIConfig

# Actuator and joint order in M20.xml / M20_MPPI.xml: fl, fr, hl, hr, each (hipx, hipy, knee, wheel)
LEG = np.array([i for i in range(16) if i % 4 != 3])  # 12 leg actuators (leaves out wheels)
WHEEL = np.array([3, 7, 11, 15])                      # fl, fr, hl, hr wheels

NQ = 23   # free joint (x, y, z, qw, qx, qy, qz) + 16 joints
NV = 22   # free joint (vx, vy, vz in world, wx, wy, wz in body) + 16 joints
STATE_SPEC = mujoco.mjtState.mjSTATE_FULLPHYSICS

# The names of the wheels 
WHEEL_BODIES = ("fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel")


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

        # Rollouts collide only the wheels with the floor.
        # Legs and body pass through each other and the floor here; the plant and the robot keep every contact.
        wheel_bodies = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name) for name in WHEEL_BODIES]
        keep = np.isin(m.geom_bodyid, wheel_bodies) | (m.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
        m.geom_contype[~keep] = 0
        m.geom_conaffinity[~keep] = 0

        self.mx = mjx.put_model(m, impl="warp")
        # Don't warn when a sample hits SOLVER_ITERS: each such sample prints from the GPU, which costs more than
        # the iterations saved (_solve_done 0.35 -> 4.8 ms per tick at 4 iterations)
        self.mx = self.mx.replace(opt=self.mx.opt.replace(_impl=self.mx.opt._impl.replace(warn_overflow=0)))

        #  The normal MuJoCo model
        self.model = m

        self.wheel_body = jnp.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name) for name in WHEEL_BODIES])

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

    def rollout_ctrl(self, x0, ctrl): 
        """
        Inputs:
        - x0 : (46,) robot's current state, time, qpos, qvel from plant
        - ctrl: (K, H * SUB (T), 16): The actuator commmands for every sample at every physics step
        """
        dx = jax.vmap(lambda d: mjx.set_state(self.mx, d, x0, STATE_SPEC))(self.dx0)        
        ctrl = jnp.swapaxes(ctrl, 0, 1)

        def physics_step(dx, c): # one physics step for all K robots
            dx = jax.vmap(lambda d, u: mjx.step(self.mx, d.replace(ctrl=u)))(dx, c)
            x = jax.vmap(lambda d: mjx.get_state(self.mx, d, STATE_SPEC))(dx)   # (K, 46) Robots state
            p = dx.xpos[:, self.wheel_body] # wheel location in the world
            return dx, (x, p)

        _, (X, P) = jax.lax.scan(physics_step, dx, ctrl)
        X = X[self.cfg.SUB - 1::self.cfg.SUB]
        P = P[::self.cfg.SUB]    
        return jnp.swapaxes(X, 0, 1) , jnp.swapaxes(P, 0, 1)

    def rollout(self, x0, V) -> np.ndarray:
        """
        Do the rollout, return the first  as the next step.
        """
        return self.rollout_ctrl(x0, self.to_ctrl(V))[0]


    def close(self):
        """Stop the rollout threads. (NOT needed in GPU version)"""
        pass

class M20ModelWalking(M20Model):
    """
    Model for Walking policy
    """
    def __init__(self, xml_path, cfg):
        super().__init__(xml_path, cfg)
        m = self.model

        self.wheel_body = jnp.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name) for name in WHEEL_BODIES])

        # joint limits of the 12 leg joints (12, 2)  (lo, hi)
        self.leg_range = m.jnt_range[1 + LEG]

        self.action_scale = jnp.asarray(cfg.ACTION_SCALE, jnp.float32)

    def to_ctrl(self, A):
        """
        A: (K, H, 16) NOTE: Action scaled, not raw V.
        return: 
        """
        K, H, _ = A.shape
        ctrl = A * self.action_scale
        ctrl = ctrl.at[..., LEG].add(self.stand_q) # leg actions are offset from stand
        # physics is faster than DT, so holds commands for the duration of the dt
        return jnp.repeat(ctrl, self.cfg.SUB, axis=1)
    

