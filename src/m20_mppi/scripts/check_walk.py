#!/usr/bin/env python3
"""S1 checks for the walking machinery (docs/stepping_plan.md, S1 item 7).

    PYTHONPATH=src/m20_mppi .venv/bin/python src/m20_mppi/scripts/check_walk.py
    ... check_walk.py --set K=128                     # override both configs

1. interp_matrix: every row sums to 1, and constant knots give constant controls.
2. shift_knots: a shift of DT_KNOT moves knot n+1 to n, and a shift of 0 changes nothing.
3. Walking to_ctrl: zero leg actions and tied wheels a_w = -V/5 give rolling's to_ctrl(V).
4. rollout_ctrl:
   a. walking X equals rolling X for the matching controls, and both are close to the CPU model;
   b. P[:, 0] is the wheel centres of x0, and P[:, h] those of X[:, h-1] (xpos lags one step).
"""
import argparse
import ast
import os
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax.numpy as jnp
import mujoco
import numpy as np

from m20_mppi.config import RollConfig, WalkConfig
from m20_mppi.model import LEG, M20Model, qpos_of
from m20_mppi_jax.knots import interp_matrix, shift_knots
from m20_mppi_jax.model_mjx import WHEEL_BODIES, M20Model as M20ModelMJX, M20ModelWalking

ROOT = Path(__file__).resolve().parents[3]  # src/m20_mppi/scripts/ -> repo root
XML = ROOT / "src/M20_sdk_deploy/M20_description/m20_mjcf/mjcf/M20_MPPI.xml"


def check(ok, msg):
    print(("  OK   " if ok else "  FAIL ") + msg)
    return bool(ok)


def wheel_centres(model, X, body):
    """World positions of the wheel bodies for each state in X (..., 46) -> (..., 4, 3), on the CPU."""
    d = mujoco.MjData(model)
    flat = np.asarray(X, float).reshape(-1, X.shape[-1])
    out = np.empty((len(flat), len(body), 3))
    for i, x in enumerate(flat):
        mujoco.mj_setState(model, d, x, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        mujoco.mj_kinematics(model, d)
        out[i] = d.xpos[body]
    return out.reshape(*X.shape[:-1], len(body), 3)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = p.parse_args()
    overrides = {k: ast.literal_eval(v) for k, v in (s.split("=", 1) for s in args.set)}
    base = {"K": 64, **overrides}
    wcfg = replace(WalkConfig(), **base)
    rcfg = replace(RollConfig(), **base)
    print(f"K={wcfg.K} H={wcfg.H} DT={wcfg.DT} SIM_DT={wcfg.SIM_DT} N_KNOT={wcfg.N_KNOT} DT_KNOT={wcfg.DT_KNOT}")
    rng = np.random.default_rng(0)
    ok = True

    print("1. interp_matrix")
    B = interp_matrix(wcfg)
    ok &= check(B.shape == (wcfg.H, wcfg.N_KNOT), f"B is {B.shape} (want ({wcfg.H}, {wcfg.N_KNOT}))")
    e = np.abs(B.sum(1) - 1).max()
    ok &= check(e < 1e-12, f"rows sum to 1: max error {e:.1e}")
    knots = np.broadcast_to(rng.normal(size=(1, 1, wcfg.NU)), (3, wcfg.N_KNOT, wcfg.NU))
    V = np.einsum("hn,knu->khu", B, knots)
    e = np.abs(V - knots[:, :1]).max()
    ok &= check(e < 1e-12, f"constant knots -> constant V: max error {e:.1e}")

    print("2. shift_knots")
    U = rng.normal(size=(wcfg.N_KNOT, wcfg.NU))
    S = shift_knots(U, wcfg.DT_KNOT, wcfg)
    e = max(np.abs(S[:-1] - U[1:]).max(), np.abs(S[-1] - U[-1]).max())
    ok &= check(e < 1e-12, f"shift by DT_KNOT: knot n+1 -> n, last held: max error {e:.1e}")
    e = np.abs(shift_knots(U, 0.0, wcfg) - U).max()
    ok &= check(e < 1e-12, f"shift by 0 changes nothing: max error {e:.1e}")

    print("3. walking to_ctrl vs rolling to_ctrl")
    walk = M20ModelWalking(XML, wcfg)
    roll = M20ModelMJX(XML, rcfg)
    V2 = rng.normal(-3.3, 1.5, (wcfg.K, wcfg.H, 2)).astype(np.float32)   # [left, right] forward speed [rad/s]
    A = np.zeros((wcfg.K, wcfg.H, 16), np.float32)
    A[..., [3, 7, 11, 15]] = -V2[..., [0, 1, 0, 1]] / 5.0                 # wheel actions, MJCF signs
    c_walk = np.asarray(walk.to_ctrl(jnp.asarray(A)))
    c_roll = np.asarray(roll.to_ctrl(jnp.asarray(V2)))
    e = np.abs(c_walk - c_roll).max()
    ok &= check(c_walk.shape == c_roll.shape and e < 1e-5,
                f"shape {c_walk.shape}, max difference {e:.1e} (want < 1e-5)")

    print("4. rollout_ctrl")
    qpos = np.zeros(23)
    qpos[2], qpos[3] = wcfg.Z_STAND, 1.0
    qpos[7 + LEG] = wcfg.STAND_Q
    qvel = np.zeros(22)
    x0 = walk.state(jnp.asarray(qpos), jnp.asarray(qvel))

    X_w, P_w = walk.rollout_ctrl(x0, walk.to_ctrl(jnp.asarray(A)))
    X_r = roll.rollout(x0, jnp.asarray(V2))
    X_w, P_w, X_r = np.asarray(X_w), np.asarray(P_w), np.asarray(X_r)
    ok &= check(X_w.shape == (wcfg.K, wcfg.H, 46) and P_w.shape == (wcfg.K, wcfg.H, 4, 3),
                f"X {X_w.shape}, P {P_w.shape} (want ({wcfg.K}, {wcfg.H}, 46) and ({wcfg.K}, {wcfg.H}, 4, 3))")
    e = np.abs(X_w - X_r).max()
    # The two ctrls differ by float32 rounding (check 3), so the states differ slightly too; X holds velocities
    ok &= check(e < 1e-4, f"a. walking X vs rolling X, same controls: max difference {e:.1e} (want < 1e-4)")

    cpu = M20Model(XML, rcfg)
    X_c = cpu.rollout(cpu.state(qpos, qvel), V2.astype(float))
    cpu.close()
    dq = np.abs(qpos_of(X_w)[..., :3] - qpos_of(X_c)[..., :3]).max()
    ok &= check(dq < 5e-3, f"   Warp vs CPU: max base position difference {dq:.1e} m over {wcfg.HORIZON:.2f} s "
                           f"(want < 5e-3; float32 vs float64)")

    # 4b with the legs moving too: random actions on all 16 controls
    A_rand = rng.normal(0.0, 1.0, (wcfg.K, wcfg.H, 16)).astype(np.float32) * np.asarray(wcfg.U_STD, np.float32)
    X, P = walk.rollout_ctrl(x0, walk.to_ctrl(jnp.asarray(A_rand)))
    X, P = np.asarray(X), np.asarray(P)
    body = np.asarray(walk.wheel_body)
    ok &= check(list(body) == [mujoco.mj_name2id(walk.model, mujoco.mjtObj.mjOBJ_BODY, n) for n in WHEEL_BODIES]
                and (body >= 0).all(), f"wheel_body = {list(body)}")
    k = np.arange(min(8, wcfg.K))                                         # a few samples are enough on the CPU
    e0 = np.abs(P[k, 0] - wheel_centres(walk.model, np.asarray(x0)[None], body)[0]).max()
    ok &= check(e0 < 1e-4, f"b. P[:, 0] vs wheel centres of x0: max difference {e0:.1e} m (want < 1e-4)")
    eh = np.abs(P[k, 1:] - wheel_centres(walk.model, X[k, :-1], body)).max()
    ok &= check(eh < 1e-4, f"   P[:, h] vs wheel centres of X[:, h-1]: max difference {eh:.1e} m (want < 1e-4)")
    leg_dev = np.abs(qpos_of(X)[..., 7 + LEG] - np.asarray(wcfg.STAND_Q)).max()
    print(f"         (legs moved up to {leg_dev:.3f} rad from stand in 4b)")

    print("\nALL OK" if ok else "\nSOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
