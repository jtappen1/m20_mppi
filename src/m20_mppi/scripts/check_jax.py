#!/usr/bin/env python3
"""Step E checks: the JAX controller (m20_mppi_jax) does what the NumPy one does.

    PYTHONPATH=src/m20_mppi .venv/bin/python src/m20_mppi/scripts/check_jax.py
    ... check_jax.py --set K=1024                     # override RollConfig, as in offline_harness

1. cost_jax.cost matches cost.cost on the same rollouts.
2. ar1 matches the noise filter loop in mppi.sample on the same white noise.
3. The same samples V give the same new plan U:
   a. the weighting math alone, with both updates given the same rollouts X;
   b. end to end, the Warp rollouts against mujoco.rollout (float32 vs float64, so not exact).
4. The Controller compiles once, in under 30 s, and changing the command or reference doesn't recompile.
"""
import argparse
import ast
import os
import time
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax
import jax.numpy as jnp
import numpy as np

import m20_mppi.mppi as mppi_np
import m20_mppi_jax.mppi_jax as mppi_jax
from m20_mppi.config import RollConfig
from m20_mppi.cost import cost as cost_np
from m20_mppi.model import LEG, M20Model, qpos_of, qvel_of, yaw_of
from m20_mppi.reference import Command, Reference
from m20_mppi_jax.cost_jax import cost as cost_jax
from m20_mppi_jax.model_mjx import M20Model as M20ModelMJX

ROOT = Path(__file__).resolve().parents[3]  # src/m20_mppi/scripts/ -> repo root
XML = ROOT / "src/M20_sdk_deploy/M20_description/m20_mjcf/mjcf/M20_MPPI.xml"


def rel_err(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.abs(a - b).max() / max(np.abs(b).max(), 1e-12)


def check(ok, msg):
    print(("  OK   " if ok else "  FAIL ") + msg)
    return ok


def rolling_state(cpu, cfg):
    """A state with the robot already rolling forward: stand, then 3.3 rad/s (~0.3 m/s) for one horizon."""
    qpos = np.zeros(23)
    qpos[2], qpos[3] = cfg.Z_STAND, 1.0
    qpos[7 + LEG] = cfg.STAND_Q
    V = np.full((cfg.K, cfg.H, cfg.NU), 3.3)
    x = cpu.rollout(cpu.state(qpos, np.zeros(22)), V)[0, -1]
    return qpos_of(x), qvel_of(x)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = p.parse_args()
    overrides = {k: ast.literal_eval(v) for k, v in (s.split("=", 1) for s in args.set)}
    cfg = replace(RollConfig(), **{"K": 256, "H": 20, "DT": 0.02, "SIM_DT": 0.02, **overrides})
    print(f"K={cfg.K} H={cfg.H} DT={cfg.DT} SIM_DT={cfg.SIM_DT}")

    cpu = M20Model(XML, cfg)
    gpu = M20ModelMJX(XML, cfg)
    qpos, qvel = rolling_state(cpu, cfg)
    cmd = Command(0.3, 0.2)
    ref = Reference(cfg).update((qpos[0], qpos[1], yaw_of(np.concatenate([[0.0], qpos]))), cmd, 0.0)
    rng = np.random.default_rng(0)
    U = rng.normal(-3.3, 0.5, (cfg.H, cfg.NU))
    u_prev = U[0] + 0.3
    V = mppi_np.sample(rng, U, cfg)
    x0 = cpu.state(qpos, qvel)
    X = cpu.rollout(x0, V)
    j32 = lambda a: jnp.asarray(a, jnp.float32)
    cmd_a = j32([cmd.v, cmd.w])
    ok = True

    print("1. cost")
    C_np = cost_np(X, V, ref, cmd, cfg, u_prev)
    C_jx = cost_jax(j32(X), j32(V), j32(ref), cmd_a, cfg, j32(u_prev))
    ok &= check(rel_err(C_jx, C_np) < 1e-5, f"relative difference {rel_err(C_jx, C_np):.1e} (want < 1e-5)")

    print("2. ar1 noise filter")
    eps = rng.normal(0.0, 1.0, (cfg.K, cfg.H, cfg.NU))
    a = cfg.NOISE_ALPHA
    noise = np.empty_like(eps)
    noise[:, 0] = eps[:, 0]
    for h in range(1, cfg.H):                                   # the loop from mppi.sample
        noise[:, h] = a * noise[:, h - 1] + np.sqrt(1.0 - a * a) * eps[:, h]
    e = rel_err(mppi_jax.ar1(j32(eps), a), noise)
    ok &= check(e < 1e-5, f"relative difference {e:.1e} (want < 1e-5)")

    print("3. same V -> same U_new")
    # Both updates draw their own noise: make them return this V instead.
    mppi_np.sample = lambda rng, U, cfg: V
    mppi_jax.sample = lambda key, U, cfg: j32(V)

    class FixedRollouts:                                        # 3a: hand both updates the same X
        def rollout(self, x0, V_):
            return X
    U_np, _, w_np = mppi_np.update(rng, U, x0, ref, cmd, cfg, FixedRollouts(), u_prev)

    class FixedRolloutsJAX:
        def rollout(self, x0, V_):
            return j32(X)
    U_a, _, w_a = mppi_jax.update(jax.random.PRNGKey(0), j32(U), j32(x0), j32(ref), cmd_a, j32(u_prev),
                                  cfg, FixedRolloutsJAX())
    e = np.abs(np.asarray(U_a) - U_np).max()
    ok &= check(e < 1e-3, f"a. same X: max |U_jax - U_np| = {e:.1e} rad/s (want < 1e-3)")

    X_b = gpu.rollout(gpu.state(qpos, qvel), j32(V))           # 3b: Warp rollouts, end to end
    dq = np.abs(qpos_of(np.asarray(X_b))[..., :3] - qpos_of(X)[..., :3]).max()
    U_b, _, _ = mppi_jax.update(jax.random.PRNGKey(0), j32(U), j32(x0), j32(ref), cmd_a, j32(u_prev),
                                cfg, gpu)
    e = np.abs(np.asarray(U_b) - U_np).max()
    print(f"         Warp vs CPU rollouts: max base position difference {dq:.1e} m over {cfg.H * cfg.DT:.2f} s")
    ok &= check(e < 0.05, f"b. Warp vs CPU: max |U_jax - U_np| = {e:.1e} rad/s (want < 0.05; U_STD is "
                          f"{cfg.U_STD[0]})")
    mppi_np.sample, mppi_jax.sample = sample_np, sample_jx      # put the real samplers back

    print("4. compile once")
    t0 = time.perf_counter()
    ctrl = mppi_jax.Controller(gpu, cfg)
    t_compile = time.perf_counter() - t0
    ok &= check(t_compile < 30.0, f"Controller built and compiled in {t_compile:.1f} s (want < 30 s)")
    times = []
    for i, c in enumerate([Command(0.0, 0.0), Command(0.3, 0.0), Command(0.3, 0.3), Command(0.0, -0.5)] * 5):
        t0 = time.perf_counter()
        u = ctrl.step(0.02 * i, qpos, qvel, c)
        times.append(1e3 * (time.perf_counter() - t0))
    n = ctrl._update._cache_size()
    ok &= check(n == 1, f"{n} compiled version(s) of update after 20 steps with 4 commands (want 1)")
    ok &= check(np.all(np.isfinite(u)), f"last command {u.round(2)} rad/s is finite")
    print(f"         step time: median {np.median(times[1:]):.1f} ms, max {np.max(times[1:]):.1f} ms "
          f"(first step, 5 iterations: {times[0]:.1f} ms)")

    print("\nALL OK" if ok else "\nSOME CHECKS FAILED")
    cpu.close()
    raise SystemExit(0 if ok else 1)


sample_np, sample_jx = mppi_np.sample, mppi_jax.sample

if __name__ == "__main__":
    main()
