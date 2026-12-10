#!/usr/bin/env python3
"""Offline checks for the gait clock and the stepping cost (docs/gait_plan.md).

    PYTHONPATH=src/m20_mppi .venv/bin/python src/m20_mppi/scripts/check_gait.py
    ... check_gait.py --set GAIT_FREQ=2.5             # override GaitConfig

1. gait_phase: trot pairs are 0.5 apart, phases stay in [0, 1), and the clock advances by DT per row.
2. foot_ref: z_stance in stance, z_stance + SWING_APEX mid-swing, never below z_stance.
3. The wheel kd on the MPPI model matches KD_WHEEL, and z_stance is the 0.09 m wheel radius.
4. cost_gait:
   a. the foot term is lowest for wheels that lift on schedule, against no lift and lift half a cycle late;
   b. the slip term is 0 with still wheels; rolling along the wheel costs only in braked mode;
   c. cost_gait = cost_walk + foot + slip + vy + lon + wz on a real rollout, no template, SWING_POSTURE = 1,
      W_TAU_LEG = 0.
5. Swing template: 0 in stance, and at apex it lifts each wheel by SWING_APEX + the stance sag
   (base-fixed kinematics), within the action limits.
"""
import argparse
import ast
import os
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax.numpy as jnp
import numpy as np

from m20_mppi.config import GaitConfig
from m20_mppi.model import LEG, WHEEL
from m20_mppi_jax.cost_jax import cost_gait, cost_walk, foot_cost, slip_cost
from m20_mppi_jax.gait import foot_ref, gait_phase, stance_height, stance_mask, swing_template, template_actions
from m20_mppi_jax.mppi_walk import action_limits
from m20_mppi_jax.model_mjx import M20ModelWalking, load_mppi_model, WHEEL_BODIES

ROOT = Path(__file__).resolve().parents[3]  # src/m20_mppi/scripts/ -> repo root
XML = ROOT / "src/M20_sdk_deploy/M20_description/m20_mjcf/mjcf/M20_MPPI.xml"


def check(ok, msg):
    print(("  OK   " if ok else "  FAIL ") + msg)
    return bool(ok)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = p.parse_args()
    overrides = {k: ast.literal_eval(v) for k, v in (s.split("=", 1) for s in args.set)}
    cfg = replace(GaitConfig(), **{"K": 64, **overrides})
    print(f"GAIT_FREQ={cfg.GAIT_FREQ} DUTY={cfg.DUTY} GAIT_OFFSET={cfg.GAIT_OFFSET} SWING_APEX={cfg.SWING_APEX} "
          f"WHEEL_MODE={cfg.WHEEL_MODE} N_KNOT={cfg.N_KNOT} DT_KNOT={cfg.DT_KNOT}")
    ok = True

    print("1. gait_phase")
    t0 = 1.234
    ph = gait_phase(t0, cfg)
    ok &= check(ph.shape == (cfg.H, 4), f"shape {ph.shape} (want ({cfg.H}, 4))")
    ok &= check((ph >= 0).all() and (ph < 1).all(), f"phases in [0, 1): min {ph.min():.3f}, max {ph.max():.3f}")
    gap = lambda a, b: np.abs(((ph[:, a] - ph[:, b]) + 0.5) % 1.0 - 0.5)   # circular distance
    if cfg.GAIT_OFFSET == (0.0, 0.5, 0.5, 0.0):
        e = max(gap(0, 3).max(), gap(1, 2).max(), np.abs(gap(0, 1) - 0.5).max())
        ok &= check(e < 1e-9, f"trot: fl = hr, fr = hl, fl - fr = 0.5: max error {e:.1e}")
    step = (np.diff(ph[:, 0]) % 1.0)
    e = np.abs(step - cfg.DT * cfg.GAIT_FREQ).max()
    ok &= check(e < 1e-9, f"advances {cfg.DT * cfg.GAIT_FREQ:.3f} per row, wrapping: max error {e:.1e}")
    e = np.abs(gait_phase(t0 + 1.0 / cfg.GAIT_FREQ, cfg) - ph)
    e = np.minimum(e, 1 - e).max()
    ok &= check(e < 1e-9, f"one period later the phases repeat: max error {e:.1e}")

    print("2. foot_ref")
    z0 = 0.09
    phi = np.linspace(0, 1, 1001, endpoint=False)
    z = np.asarray(foot_ref(phi, z0, cfg))
    st = np.asarray(stance_mask(phi, cfg)) > 0
    ok &= check(np.abs(z[st] - z0).max() < 1e-6, f"stance: z = z_stance (max error {np.abs(z[st] - z0).max():.1e})")
    mid = (cfg.DUTY + 1.0) / 2
    z_mid = float(foot_ref(np.array(mid), z0, cfg))
    ok &= check(abs(z_mid - z0 - cfg.SWING_APEX) < 1e-6, f"mid-swing (phase {mid:.2f}): lift {z_mid - z0:.4f} m "
                                                         f"(want {cfg.SWING_APEX})")
    ok &= check((z >= z0 - 1e-7).all() and z.max() <= z0 + cfg.SWING_APEX + 1e-6,
                f"lift within [0, SWING_APEX]: [{z.min() - z0:.4f}, {z.max() - z0:.4f}] m")
    ok &= check(abs(st.mean() - cfg.DUTY) < 2e-3, f"stance fraction {st.mean():.3f} (want DUTY {cfg.DUTY})")
    cc = replace(cfg, SWING_PROFILE="cosine")
    zc = np.asarray(foot_ref(phi, z0, cc))
    eps = 1e-4
    ends = [cfg.DUTY + eps, 1.0 - eps]
    slope = np.abs(np.asarray(foot_ref(np.array(ends), z0, cc)) - z0).max() / eps * (1 - cfg.DUTY)   # [m per unit s]
    ok &= check(np.abs(zc[st] - z0).max() < 1e-6 and abs(float(foot_ref(np.array(mid), z0, cc)) - z0 - cfg.SWING_APEX) < 1e-6
                and slope < 1e-3, f"cosine profile: z_stance in stance, apex mid-swing, slope at the ends {slope:.1e}")

    print("3. model")
    m = load_mppi_model(XML, cfg)
    kw = m.actuator_gainprm[WHEEL, 0]
    kb = -m.actuator_biasprm[WHEEL, 2]
    ok &= check(np.allclose(kw, cfg.KD_WHEEL) and np.allclose(kb, cfg.KD_WHEEL),
                f"wheel kv gain {np.unique(kw)}, bias {np.unique(kb)} (want KD_WHEEL {cfg.KD_WHEEL})")
    import mujoco
    body = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in WHEEL_BODIES]
    z_st = stance_height(m, body)
    ok &= check(abs(z_st - 0.09) < 1e-6, f"z_stance {z_st:.4f} m (want the 0.09 m wheel radius)")

    print("4. cost_gait")
    phase = gait_phase(0.0, cfg)                                       # (H, 4)
    z_ref = np.asarray(foot_ref(phase, z_st, cfg))
    P = np.zeros((3, cfg.H, 4, 3), np.float32)
    P[..., 0] = np.array([0.35, 0.35, -0.35, -0.35])                    # wheels at a plausible stance, still
    P[..., 1] = np.array([0.24, -0.24, 0.24, -0.24])
    P[0, ..., 2] = z_ref                                                # lifts on schedule
    P[1, ..., 2] = z_st                                                 # never lifts
    P[2, ..., 2] = np.asarray(foot_ref((phase + 0.5) % 1.0, z_st, cfg))  # lifts half a cycle off
    Cf = np.asarray(foot_cost(jnp.asarray(P), jnp.asarray(phase), z_st, cfg)).sum(1)
    ok &= check(Cf[0] < 1e-6 and Cf[0] < Cf[1] and Cf[0] < Cf[2],
                f"a. foot term: on schedule {Cf[0]:.2e}, no lift {Cf[1]:.3f}, half a cycle off {Cf[2]:.3f}")

    X = np.zeros((3, cfg.H, 46), np.float32)
    X[..., 4] = 1.0                                                     # qw: yaw 0, so the wheel rolls along x
    Pr = P.copy()
    Pr[..., 2] = z_st
    Pr[2, ..., 0] += 0.3 * cfg.DT * np.arange(cfg.H)[:, None]           # sample 2 rolls forward at 0.3 m/s
    Pr[1, ..., 1] += 0.3 * cfg.DT * np.arange(cfg.H)[:, None]           # sample 1 slides sideways at 0.3 m/s
    out = {}
    for mode in ("braked", "rolling"):
        c = replace(cfg, WHEEL_MODE=mode)
        out[mode] = np.asarray(slip_cost(jnp.asarray(X), jnp.asarray(Pr), jnp.asarray(phase), c)).sum(1)
    b, r = out["braked"], out["rolling"]
    ok &= check(b[0] == 0 and r[0] == 0, f"b. still wheels: braked {b[0]:.1e}, rolling {r[0]:.1e} (want 0)")
    ok &= check(b[2] > 0 and r[2] < 1e-6, f"   rolling forward: braked {b[2]:.3f} (> 0), rolling {r[2]:.1e} (want 0)")
    ok &= check(b[1] > 0 and abs(r[1] - b[1]) < 1e-3 * b[1],
                f"   sliding sideways: braked {b[1]:.3f}, rolling {r[1]:.3f} (want equal, > 0)")

    model = M20ModelWalking(XML, cfg)
    qpos = np.zeros(23)
    qpos[2], qpos[3] = cfg.Z_STAND, 1.0
    qpos[7 + LEG] = cfg.STAND_Q
    x0 = model.state(jnp.asarray(qpos), jnp.zeros(22))
    rng = np.random.default_rng(0)
    V = jnp.asarray(rng.normal(size=(cfg.K, cfg.H, 16)) * np.asarray(cfg.U_STD), jnp.float32)
    Xr, Prr = model.rollout_ctrl(x0, model.to_ctrl(V))
    ref = jnp.zeros((cfg.H, 3))
    cmd = jnp.array([0.0, 0.0, 0.0])
    u_prev = jnp.zeros(16)
    ph = jnp.asarray(phase, jnp.float32)
    cfg_full = replace(cfg, SWING_POSTURE=1.0)                         # posture as in cost_walk
    c_gait = cost_gait(Xr, Prr, V, ref, cmd, u_prev, (ph, jnp.zeros((cfg.H, 16))), z_st, cfg_full, model.leg_range)
    c_walk = cost_walk(Xr, Prr, V, ref, cmd, u_prev, cfg, model.leg_range)
    from m20_mppi.model import qvel_of
    from m20_mppi_jax.cost_jax import yaw_of
    qd, yaw = qvel_of(Xr), yaw_of(Xr)
    qp = Xr[..., 1:24]
    c_new = (cfg.W_VY * (-qd[..., 0] * jnp.sin(yaw) + qd[..., 1] * jnp.cos(yaw)) ** 2   # ref = 0, cmd = 0
             + cfg.W_LON * qp[..., 0] ** 2 + cfg.W_WZ * qd[..., 5] ** 2)
    expect = c_walk + foot_cost(Prr, ph, z_st, cfg) + slip_cost(Xr, Prr, ph, cfg) + c_new
    e = float(jnp.abs(c_gait - expect).max() / jnp.abs(expect).max())
    ok &= check(c_gait.shape == (cfg.K, cfg.H) and e < 1e-5,
                f"c. cost_gait = cost_walk + foot + slip + vy + lon + wz: shape {c_gait.shape}, "
                f"max relative error {e:.1e}")
    f0 = float(foot_cost(Prr, ph, z_st, cfg)[:, 0].std())
    print(f"         (foot term at step 0 is the same for every sample: std {f0:.1e}; "
          f"stand rollouts: foot {float(foot_cost(Prr, ph, z_st, cfg).sum(1).mean()):.2f}, "
          f"slip {float(slip_cost(Xr, Prr, ph, cfg).sum(1).mean()):.3f}, total {float(c_gait.sum(1).mean()):.2f})")

    print("5. swing template")
    off = swing_template(m, body, cfg)
    print(f"         apex offsets (hipy, knee) [rad]: fl {off[0].round(3)}, fr {off[1].round(3)}, "
          f"hl {off[2].round(3)}, hr {off[3].round(3)}")
    T = template_actions(phase, off, replace(cfg, SWING_TEMPLATE=1.0))
    st = np.asarray(stance_mask(phase, cfg)) > 0
    leg_cols = np.array([[4 * l + 1, 4 * l + 2] for l in range(4)])               # (4, 2) hipy, knee
    e = max(np.abs(T[st[:, l]][:, leg_cols[l]]).max() for l in range(4))
    ok &= check(e == 0 and np.abs(T[:, [0, 3, 4, 7, 8, 11, 12, 15]]).max() == 0,
                f"0 in stance and on hipx / wheels: max {e:.1e}")
    d = mujoco.MjData(m)
    d.qpos[2], d.qpos[3] = cfg.Z_STAND, 1.0
    d.qpos[7 + LEG] = cfg.STAND_Q
    mujoco.mj_kinematics(m, d)
    p0 = d.xpos[body].copy()
    sag = z_st - p0[:, 2].mean()
    a_apex = template_actions(np.full((1, 4), (cfg.DUTY + 1) / 2), off, replace(cfg, SWING_TEMPLATE=1.0))[0]
    d.qpos[7 + LEG] = np.asarray(cfg.STAND_Q) + np.asarray(cfg.ACTION_SCALE)[LEG] * a_apex[LEG]
    mujoco.mj_kinematics(m, d)
    dp = d.xpos[body] - p0
    e = max(np.abs(dp[:, 2] - cfg.SWING_APEX - sag).max(), np.abs(dp[:, 0]).max())
    ok &= check(e < 1e-4, f"apex lifts each wheel {dp[:, 2].mean():.4f} m (want {cfg.SWING_APEX + sag:.4f}: "
                          f"apex + sag {sag:.4f}), x moves {np.abs(dp[:, 0]).max():.1e} m: max error {e:.1e}")
    lo, hi = action_limits(cfg, model.leg_range)
    inside = (a_apex >= lo - 1e-9).all() and (a_apex <= hi + 1e-9).all()
    ok &= check(inside, "apex actions within action_limits (LEG_DELTA_MAX)")

    print("\nALL OK" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
