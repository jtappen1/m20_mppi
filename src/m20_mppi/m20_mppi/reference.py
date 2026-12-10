"""Step 4: the reference path MPPI tracks, built from a velocity command."""
from typing import NamedTuple

import numpy as np

from m20_mppi.config import MPPIConfig


class Command(NamedTuple):
    v: float = 0.0   # forward speed [m/s], positive = forward
    w: float = 0.0   # yaw rate [rad/s], positive = turn left
    vy: float = 0.0  # sideways speed [m/s], positive = left (walking only; rolling can't)


def arc(pose, cmd: Command, t) -> np.ndarray:
    """Poses (x, y, yaw) reached from pose by driving cmd for each time in t.

    Constant body velocity (v forward, vy sideways) and turn rate trace a circular arc
    (a straight line if w = 0). Returns shape (len(t), 3), or (3,) for a scalar t.
    """
    x, y, yaw = pose
    t = np.asarray(t, dtype=float)
    yaw_t = yaw + cmd.w * t
    if abs(cmd.w) < 1e-6:
        x_t = x + t * (cmd.v * np.cos(yaw) - cmd.vy * np.sin(yaw))
        y_t = y + t * (cmd.v * np.sin(yaw) + cmd.vy * np.cos(yaw))
    else:
        ds, dc = np.sin(yaw_t) - np.sin(yaw), np.cos(yaw_t) - np.cos(yaw)
        x_t = x + (cmd.v * ds + cmd.vy * dc) / cmd.w
        y_t = y + (-cmd.v * dc + cmd.vy * ds) / cmd.w
    return np.stack([x_t, y_t, yaw_t], axis=-1)


class Reference:
    """Anchored reference path.

    The anchor is where the robot should be right now. Each tick it moves along
    the command, independently of the robot, so drift in heading or sideways
    position shows up as error and gets corrected. A reference rebuilt from the
    robot's own pose every tick would forget any drift.

    Re-anchoring:
      - The command changes direction, or starts or stops: anchor = robot pose.
      - The robot is more than max_error from the anchor: move the anchor's x, y
        to the robot but keep its yaw, so the heading goal survives.
    """

    def __init__(self, cfg: MPPIConfig, max_error: float = 0.3):
        self.cfg = cfg
        self.max_error = max_error
        self.anchor = None      # (x, y, yaw)
        self.cmd = None         # command the anchor last moved with

    def update(self, pose, cmd: Command, dt: float) -> np.ndarray:
        """Advance the anchor by dt (time since the last update) and return the reference.

        pose: robot (x, y, yaw) now. Returns (H, 3): the reference (x, y, yaw) at
        the end of each control step, matching the rows of M20Model.rollout.
        """
        pose = np.asarray(pose, dtype=float)
        if self.anchor is None or self._direction_changed(cmd):
            self.anchor = pose.copy()
        else:
            self.anchor = arc(self.anchor, self.cmd, dt)
            if np.hypot(*(self.anchor[:2] - pose[:2])) > self.max_error:
                self.anchor[:2] = pose[:2]
        self.cmd = cmd
        steps = self.cfg.DT * np.arange(1, self.cfg.H + 1)
        return arc(self.anchor, cmd, steps)

    def _direction_changed(self, cmd: Command, deadband: float = 1e-3) -> bool:
        def sign(a):
            return 0 if abs(a) < deadband else np.sign(a)
        return any(sign(a) != sign(b) for a, b in zip(cmd, self.cmd))   # v, w and vy