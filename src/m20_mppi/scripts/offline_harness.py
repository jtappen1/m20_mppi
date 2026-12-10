#!/usr/bin/env python3
"""Step 5: MPPI drives the M20 wheels in a plain MuJoCo loop. No ROS, no sdk_deploy.

The "real robot" is M20.xml stepped at 1 ms with the PD computed in Python, the
same way mujoco_simulation_ros2_flat.py runs it, plus two things from the RL
policy's training setup: the wheel rotor inertia (armature) and a command delay
(each new command reaches the motors PLANT_DELAY later). MPPI plans with M20Model
(M20_MPPI.xml at SIM_DT) every 20 ms and its first wheel speeds are held until
the next plan. Simulated time does not wait for planning, so this runs as fast
as the computer allows; plan time is measured and reported separately.

    python3 src/m20_mppi/scripts/offline_harness.py              # plots + summary
    python3 src/m20_mppi/scripts/offline_harness.py --video      # also an MP4
    python3 src/m20_mppi/scripts/offline_harness.py --set K=64 --set SIM_DT=0.01   # override RollConfig
    python3 src/m20_mppi/scripts/offline_harness.py --backend jax                  # MPPI on the GPU (MJX Warp)
    python3 src/m20_mppi/scripts/offline_harness.py --backend jax --controller walk   # 16 controls (WalkConfig)

--set applies to the config of the chosen controller (RollConfig or WalkConfig). The S1
regression, walk with leg noise off and tied wheels:
    ... --controller walk --set TIE_WHEELS=True \
        --set "U_STD=(0,0,0,0.3, 0,0,0,0.3, 0,0,0,0.3, 0,0,0,0.3)"
"""
import argparse
import ast
import os
import time
from collections import deque
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")      # offscreen rendering for --video
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")   # --backend jax: don't grab 75% of the GPU up front

import mujoco
import numpy as np

from m20_mppi.config import MPPIConfig, RollConfig, WalkConfig
from m20_mppi.model import LEG, WHEEL, M20Model, qpos_of
from m20_mppi.mppi import Controller
from m20_mppi.reference import Command

ROOT = Path(__file__).resolve().parents[3]  # src/m20_mppi/scripts/ -> repo root
MJCF = ROOT / "src/M20_sdk_deploy/M20_description/m20_mjcf/mjcf"
OUT = ROOT / "log/offline_harness"

PLANT_DT = 0.001        # the flat sim's physics step
PLANT_DELAY = 0.010     # command delay [s]; RL training draws 5-15 ms, the robot measured 10-12 ms
CONTROL_PERIOD = 0.02   # replan at 50 Hz
FPS = 30

# (start time [s], command, label)
SCRIPT = [
    (0.0, Command(0.0, 0.0), "hold"),
    (1.0, Command(0.3, 0.0), "straight 0.3 m/s"),
    (5.0, Command(0.0, 0.0), "stop"),
    (7.0, Command(0.0, 0.5), "turn in place 0.5 rad/s"),
    (10.0, Command(0.0, 0.0), "stop"),
    (12.0, Command(0.3, 0.3), "arc 0.3 m/s, 0.3 rad/s"),
    (16.0, Command(0.0, 0.0), "stop"),
]
T_END = 18.0


def command_at(t):
    return [s for s in SCRIPT if s[0] <= t + 1e-9][-1]


def euler(qpos):
    """(yaw, pitch) of the base from its quaternion."""
    w, x, y, z = qpos[3:7]
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    return yaw, pitch


class Plant:
    """M20.xml at 1 ms with Python PD: legs track position targets, wheels track a speed.

    The M20.xml file is left as it is; the wheel armature is set on the loaded model.
    """

    def __init__(self, cfg: MPPIConfig, delay: float = PLANT_DELAY):
        self.cfg = cfg
        self.delay = delay
        self.model = mujoco.MjModel.from_xml_path(str(MJCF / "M20.xml"))
        self.model.opt.timestep = PLANT_DT
        self.model.dof_armature[6 + WHEEL] = cfg.WHEEL_ARMATURE   # dofs: 6 free-joint, then the 16 joints
        self.data = mujoco.MjData(self.model)
        self.stand_q = np.array(cfg.STAND_Q)
        self.target = np.zeros(16)               # leg angles [rad] and wheel speeds [rad/s], MJCF signs
        self.target[LEG] = self.stand_q
        self.pending = deque()                   # (time it takes effect, 16 targets), oldest first
        self.leg_of_geom = self._leg_of_geom()
        d = self.data
        d.qpos[2], d.qpos[3] = cfg.Z_STAND, 1.0
        d.qpos[7 + LEG] = cfg.STAND_Q
        mujoco.mj_forward(self.model, d)
        for _ in range(round(0.5 / PLANT_DT)):  # settle before t = 0
            self.step()
        d.time = 0.0

    def _leg_of_geom(self):
        """Leg index (0-3: fl, fr, hl, hr) of each geom's body, or -1 for the base and the world."""
        m = self.model
        base = m.body("base_link").id
        legs = [b for b in range(m.nbody) if m.body_parentid[b] == base]   # hipx body of each leg
        leg_of_body = np.full(m.nbody, -1)
        for b in range(m.nbody):
            a = b
            while a > 0 and a not in legs:
                a = m.body_parentid[a]
            if a in legs:
                leg_of_body[b] = legs.index(a)
        return leg_of_body[m.geom_bodyid]

    def leg_contacts(self):
        """Number of active contacts between geoms of two different legs."""
        d, g = self.data, self.leg_of_geom
        c1, c2 = g[d.contact.geom1[:d.ncon]], g[d.contact.geom2[:d.ncon]]
        return int(np.sum((c1 >= 0) & (c2 >= 0) & (c1 != c2)))

    def set_targets(self, ctrl16):
        """16 targets in MJCF terms (leg angles [rad], wheel speeds [rad/s]). Take effect self.delay from now."""
        self.pending.append((self.data.time + self.delay, np.array(ctrl16, dtype=float)))

    def set_wheels(self, u):
        """u = [left, right] forward wheel speed [rad/s], legs at stand. Takes effect self.delay from now."""
        target = np.empty(16)
        target[LEG] = self.stand_q
        target[WHEEL] = -np.asarray(u)[[0, 1, 0, 1]]
        self.set_targets(target)

    def step(self):
        cfg, d = self.cfg, self.data
        while self.pending and self.pending[0][0] <= d.time + 1e-9:
            self.target = self.pending.popleft()[1]
        q, qd = d.qpos[7:], d.qvel[6:]
        tau = np.empty(16)
        tau[LEG] = cfg.KP_LEG * (self.target[LEG] - q[LEG]) - cfg.KD_LEG * qd[LEG]
        tau[WHEEL] = cfg.KD_WHEEL * (self.target[WHEEL] - qd[WHEEL])
        d.ctrl[:] = tau                          # M20.xml's ctrlrange clips to the torque limits
        mujoco.mj_step(self.model, d)


def run(cfg: MPPIConfig, video: bool, backend: str = "cpu", delay: float = PLANT_DELAY,
        controller: str = "roll"):
    walk = controller == "walk"
    if walk:
        from m20_mppi_jax.model_mjx import M20ModelWalking
        from m20_mppi_jax.mppi_walk import WalkController
        model = M20ModelWalking(MJCF / "M20_MPPI.xml", cfg)
        ctrl = WalkController(model, cfg)
    elif backend == "jax":
        from m20_mppi_jax.model_mjx import M20Model as M20ModelMJX     # imported here so the CPU path needs no JAX
        from m20_mppi_jax.mppi_jax import Controller as ControllerJAX
        model = M20ModelMJX(MJCF / "M20_MPPI.xml", cfg)
        ctrl = ControllerJAX(model, cfg)
    else:
        model = M20Model(MJCF / "M20_MPPI.xml", cfg)
        ctrl = Controller(model, cfg)
    plant = Plant(cfg, delay)
    d = plant.data
    steps_per_tick = round(CONTROL_PERIOD / PLANT_DT)
    steps_per_frame = round(1.0 / FPS / PLANT_DT)
    log, frames = [], []
    step_count = 0
    while d.time < T_END - 1e-9:
        t = d.time
        _, cmd, label = command_at(t)
        t0 = time.perf_counter()
        out = ctrl.step(t, d.qpos.copy(), d.qvel.copy(), cmd)
        plan_ms = 1e3 * (time.perf_counter() - t0)
        if walk:
            plant.set_targets(out)
            u = -np.array([out[[3, 11]].mean(), out[[7, 15]].mean()])   # [left, right] forward speed [rad/s]
        else:
            plant.set_wheels(out)
            u = out

        yaw, pitch = euler(d.qpos)
        v_fwd = d.qvel[0] * np.cos(yaw) + d.qvel[1] * np.sin(yaw)
        leg_dev = np.abs(d.qpos[7 + LEG] - plant.stand_q).max()
        row = [t, cmd.v, cmd.w, v_fwd, d.qvel[5], yaw, pitch, d.qpos[0], d.qpos[1],
               u[0], u[1], plan_ms, leg_dev, 0, np.hypot(d.qvel[3], d.qvel[4])]

        overlay = None
        if video:
            w = np.asarray(ctrl.w)
            best = np.argsort(-(w if w.ndim == 1 else w.sum(axis=1)))[:25]
            if walk or backend == "jax":
                X_plan = ctrl.plan_path(d.qpos, d.qvel)
            else:
                X_plan = model.rollout(model.state(d.qpos, d.qvel), ctrl.U[None])[0]
            overlay = dict(start=d.qpos[:3].copy(), samples=qpos_of(np.asarray(ctrl.X)[best])[..., :3],
                           plan=qpos_of(X_plan)[:, :3], ref=ctrl.ref.copy(),
                           text=(label, cmd, u, plan_ms))
        for _ in range(steps_per_tick):
            plant.step()
            row[13] = max(row[13], plant.leg_contacts())
            step_count += 1
            if video and step_count % steps_per_frame == 0:
                frames.append((d.time, d.qpos.copy(), d.qvel.copy(), overlay))
        log.append(row)
    model.close()
    return np.array(log), frames, plant.model


def summarize(log, cfg):
    t, v_cmd, w_cmd, v, wz, yaw, pitch = (log[:, i] for i in range(7))
    plan_ms = log[:, 11]
    results = []

    def target(name, value, limit, unit):
        results.append((name, value, limit, unit, value <= limit))

    m = (t >= 2.0) & (t < 5.0)
    target("straight: speed error RMS (after 1 s)", np.sqrt(np.mean((v[m] - 0.3) ** 2)), 0.05, "m/s")
    m = (t >= 1.0) & (t < 5.0)
    target("straight: heading drift", np.degrees(np.max(np.abs(np.unwrap(yaw[m]) - yaw[m][0]))), 3.0, "deg")
    m = (t >= 5.0) & (t < 7.0)
    slow = np.abs(v[m]) < 0.02
    settled = next((i for i in range(len(slow)) if slow[i:].all()), None)
    target("stop: time to < 0.02 m/s", (t[m][settled] - 5.0) if settled is not None else np.inf, 1.0, "s")
    m = (t >= 8.0) & (t < 10.0)
    target("turn: yaw-rate error RMS", np.sqrt(np.mean((wz[m] - 0.5) ** 2)), 0.1, "rad/s")
    m = (t >= 13.0) & (t < 16.0)
    target("arc: speed error RMS", np.sqrt(np.mean((v[m] - 0.3) ** 2)), 0.05, "m/s")
    target("arc: yaw-rate error RMS", np.sqrt(np.mean((wz[m] - 0.3) ** 2)), 0.1, "rad/s")
    target("pitch: max", np.degrees(np.max(np.abs(pitch))), 3.0, "deg")
    target("plan time: p95", np.percentile(plan_ms[1:], 95), 15.0, "ms")
    if isinstance(cfg, WalkConfig):
        target("legs: max deviation from stand", log[:, 12].max(), 0.1, "rad")
        target("leg-leg contacts (max at once)", log[:, 13].max(), 0.0, "")
    if log.shape[1] > 14:
        print(f"  info  body roll/pitch rate RMS (jitter)      {np.sqrt(np.mean(log[1:, 14] ** 2)):7.3f} rad/s")

    print(f"\nK={cfg.K}  H={cfg.H}  SIM_DT={cfg.SIM_DT}  threads={cfg.NTHREAD}  LAMBDA={cfg.LAMBDA}"
          + (f"  NOISE_ALPHA={cfg.NOISE_ALPHA}" if isinstance(cfg, RollConfig) else "")
          + (f"  WEIGHTING={cfg.WEIGHTING}  TIE_WHEELS={cfg.TIE_WHEELS}" if isinstance(cfg, WalkConfig) else "")
          + f"  R={cfg.R}")
    for name, value, limit, unit, ok in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name:40s} {value:7.3f} {unit:6s} (target <= {limit})")
    return results


def plot(log, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = log[:, 0]
    fig, ax = plt.subplots(3, 2, figsize=(13, 9), sharex=True)
    ax[0, 0].plot(t, log[:, 1], "k--", label="command")
    ax[0, 0].plot(t, log[:, 3], label="actual")
    ax[0, 0].set_ylabel("forward speed [m/s]")
    ax[0, 1].plot(t, log[:, 2], "k--", label="command")
    ax[0, 1].plot(t, log[:, 4], label="actual")
    ax[0, 1].set_ylabel("yaw rate [rad/s]")
    ax[1, 0].plot(t, np.degrees(np.unwrap(log[:, 5])))
    ax[1, 0].set_ylabel("heading [deg]")
    ax[1, 1].plot(t, np.degrees(log[:, 6]))
    ax[1, 1].set_ylabel("pitch [deg]")
    ax[2, 0].plot(t, log[:, 9], label="left")
    ax[2, 0].plot(t, log[:, 10], label="right")
    ax[2, 0].set_ylabel("wheel target [rad/s]")
    ax[2, 1].plot(t, log[:, 11])
    ax[2, 1].axhline(15, color="r", ls=":", label="15 ms target")
    ax[2, 1].set_ylabel("plan time [ms]")
    for a in ax.flat:
        a.grid(alpha=0.3)
        for start, _, _ in SCRIPT[1:]:
            a.axvline(start, color="0.8", lw=0.8)
    for a in (ax[0, 0], ax[0, 1], ax[2, 0], ax[2, 1]):
        a.legend(loc="upper right", fontsize=8)
    ax[2, 0].set_xlabel("time [s]")
    ax[2, 1].set_xlabel("time [s]")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def add_path(scene, pts, rgba, width, z):
    pts = np.array(pts, dtype=float)
    pts[:, 2] = z
    for a, b in zip(pts[:-1], pts[1:]):
        if scene.ngeom >= scene.maxgeom:
            return
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                            np.zeros(9), np.asarray(rgba, dtype=np.float32))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, width, a, b)
        scene.ngeom += 1


def render(frames, model, path):
    import cv2
    W, H = 960, 540
    model.vis.global_.offwidth, model.vis.global_.offheight = W, H
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 3.0, 150.0, -50.0
    opt = mujoco.MjvOption()
    opt.geomgroup[1] = 0                         # hide collision geoms
    data = mujoco.MjData(model)
    write, close = h264_writer(path, W, H)
    trail = []
    with mujoco.Renderer(model, H, W, max_geom=4000) as r:
        for t, qpos, qvel, ov in frames:
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            cam.lookat[:] = [qpos[0], qpos[1], 0.3]
            r.update_scene(data, cam, scene_option=opt)
            trail.append(qpos[:3].copy())
            if len(trail) > 1:
                add_path(r.scene, trail[::3] + [trail[-1]], (0.5, 0.5, 0.5, 0.9), 0.006, 0.004)
            if ov is not None:
                for s in ov["samples"]:
                    add_path(r.scene, np.vstack([ov["start"], s]), (0.2, 0.6, 1.0, 0.35), 0.004, 0.010)
                ref = np.c_[ov["ref"][:, :2], np.zeros(len(ov["ref"]))]
                add_path(r.scene, np.vstack([ov["start"], ref]), (1.0, 0.65, 0.1, 0.9), 0.008, 0.014)
                add_path(r.scene, np.vstack([ov["start"], ov["plan"]]), (0.15, 0.85, 0.3, 1.0), 0.009, 0.018)
            img = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
            label, cmd, u, ms = ov["text"] if ov is not None else ("", Command(), (0, 0), 0)
            yaw, _ = euler(qpos)
            v = qvel[0] * np.cos(yaw) + qvel[1] * np.sin(yaw)
            cv2.rectangle(img, (0, 0), (W, 46), (40, 33, 27), -1)
            cv2.putText(img, f"M20  /  MPPI wheels  /  {label}", (18, 31),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (240, 240, 240), 1, cv2.LINE_AA)
            cv2.rectangle(img, (0, 470), (W, H), (40, 33, 27), -1)
            line1 = (f"{t:5.2f} s   command v {cmd.v:+.2f} m/s  w {cmd.w:+.2f} rad/s   |   "
                     f"actual v {v:+.2f} m/s  w {qvel[5]:+.2f} rad/s")
            line2 = (f"wheels L {u[0]:+.1f}  R {u[1]:+.1f} rad/s   plan {ms:4.1f} ms   "
                     f"blue: samples  green: plan  orange: ref")
            cv2.putText(img, line1, (18, 498), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
            cv2.putText(img, line2, (18, 526), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
            write(img)
    close()


def h264_writer(path, W, H):
    """(write(bgr_frame), close()) for an H.264 MP4.

    The system OpenCV encodes H.264; the venv's pip OpenCV can't, so it falls
    back to the ffmpeg that ships with imageio-ffmpeg.
    """
    import cv2
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), FPS, (W, H))
    if writer.isOpened():
        return writer.write, writer.release
    try:
        import imageio_ffmpeg
    except ImportError:
        raise RuntimeError("H.264 encoder unavailable: install imageio-ffmpeg") from None
    gen = imageio_ffmpeg.write_frames(str(path), (W, H), pix_fmt_in="bgr24", fps=FPS, codec="libx264",
                                      macro_block_size=4)
    gen.send(None)                                   # start ffmpeg
    return (lambda img: gen.send(np.ascontiguousarray(img))), gen.close


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", action="store_true", help="also render an MP4")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config field (RollConfig or WalkConfig, per --controller), "
                        "e.g. --set K=64 --set U_STD='(2.0, 2.0)'")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--backend", choices=["cpu", "jax"], default="cpu",
                   help="cpu: mujoco.rollout threads (mppi.py); jax: MJX Warp on the GPU (m20_mppi_jax)")
    p.add_argument("--controller", choices=["roll", "walk"], default="roll",
                   help="roll: 2 wheel controls (RollConfig); walk: 16 controls as spline knots "
                        "(WalkConfig, needs --backend jax)")
    p.add_argument("--plant-delay", type=float, default=PLANT_DELAY,
                   help=f"plant command delay [s], default {PLANT_DELAY}")
    args = p.parse_args()

    overrides = {}
    for item in args.set:
        key, value = item.split("=", 1)
        overrides[key] = ast.literal_eval(value)
    if args.controller == "walk" and args.backend != "jax":
        p.error("--controller walk needs --backend jax")
    cfg = replace(WalkConfig() if args.controller == "walk" else RollConfig(), **overrides)

    args.out.mkdir(parents=True, exist_ok=True)
    log, frames, plant_model = run(cfg, args.video, args.backend, args.plant_delay, args.controller)
    summarize(log, cfg)
    np.save(args.out / "log.npy", log)
    plot(log, args.out / "plots.png")
    print(f"\nwrote {args.out / 'plots.png'} and {args.out / 'log.npy'}")
    if args.video:
        render(frames, plant_model, args.out / "mppi_wheels.mp4")
        print(f"wrote {args.out / 'mppi_wheels.mp4'}")


if __name__ == "__main__":
    main()