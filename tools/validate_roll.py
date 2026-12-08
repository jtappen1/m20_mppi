"""Drive only the wheels of the SDK standing controller on the M20 flat scene."""
import numpy as np
from validate_stand import FPS, MuJoCoSimulationNode, RecordingComplete, StandRecording, run_recording
from std_msgs.msg import Float32

LEG = np.array([i for i in range(16) if i % 4 != 3])


class RollRecording(StandRecording):
    def __init__(self, controller):
        super().__init__(controller)
        self.speed_command = self.create_publisher(Float32, "/rl_deploy/stand_roll_speed", 1)
        self.samples = []
        self.captions = []

    def _publish_robot_state(self, step):
        MuJoCoSimulationNode._publish_robot_state(self, step)
        if not self.controller_ready():
            return
        state = self.status.current_state
        elapsed = self.timestamp - self.events[-1][0]
        if state == "idle" and not self.sent and elapsed >= 1.5:
            self.press("L1")
        if state == "stand" and step % 50 == 0:
            # One early pulse checks the rise interlock. Later, drive at 1.5 rad/s
            # for 3 s. Ceasing publication exercises the stale-command stop.
            if 2. <= elapsed < 2.4 or 5. <= elapsed < 8.:
                self.speed_command.publish(Float32(data=1.5))
        if step % 40 == 0:
            if self.timestamp - self.status_time > 0.3 or not self.status.telemetry_fresh:
                raise RuntimeError("Stale status in rolling run")
            pose = self.data.qpos.copy()
            self.frames.append((self.timestamp, state, pose))
            wheel_speed = -self.vel_cmd.ravel()[3]
            self.captions.append(f"    Wheel ref: {abs(wheel_speed):.2f} rad/s")
            if state == "stand":
                leg_cmd = np.column_stack([a.ravel()[LEG] for a in
                                           (self.pos_cmd, self.vel_cmd, self.kp_cmd, self.kd_cmd)])
                self.samples.append((elapsed, pose, self.data.qvel[:3].copy(),
                                     self.vel_cmd.ravel()[3::4].copy(), leg_cmd))
        if state == "stand" and elapsed >= 11.5:
            raise RecordingComplete


def check_roll(sim):
    if [s for _, s in sim.events] != ["idle", "stand"]:
        raise RuntimeError(f"Unexpected SDK states {sim.events}")
    t, poses, velocities, wheels, legs = map(np.asarray, zip(*sim.samples))
    # Express translation in the horizontal frame the robot faced just before moving.
    ref = np.searchsorted(t, 4.8)
    w, x, y, z = poses[ref, 3:7]
    yaw = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    forward = np.array([np.cos(yaw), np.sin(yaw)])
    travel = (poses[:, :2] - poses[ref, :2]) @ forward
    speed = velocities[:, :2] @ forward
    stand = t >= t[ref]
    settled = t >= 10.5
    pitch_deg = np.degrees(np.arcsin(np.clip(
        2*(poses[:, 3]*poses[:, 5]-poses[:, 6]*poses[:, 4]), -1, 1)))
    summary = dict(frames=len(sim.frames), fps=FPS, states=sim.events,
                   forward_travel_m=float(travel[-1]),
                   cruise_speed_m_s=float(np.mean(speed[(t >= 6.3) & (t < 7.8)])),
                   final_max_speed_m_s=float(np.max(np.linalg.norm(velocities[settled, :2], axis=1))),
                   max_abs_pitch_while_rolling_deg=float(max(abs(pitch_deg[stand]))),
                   max_leg_target_change_rad=float(np.max(np.abs(legs[stand, :, 0]-legs[ref, :, 0]))))
    if (not np.isfinite(poses).all() or not np.allclose(wheels[(t >= 1.8) & (t < 4.95)], 0)
            or not np.allclose(wheels[(t >= 6.3) & (t < 7.8)], -1.5)
            or not np.allclose(wheels[settled], 0) or not np.allclose(legs[stand], legs[ref])
            or summary["cruise_speed_m_s"] < 0.06 or travel[-1] < 0.15
            or summary["final_max_speed_m_s"] > 0.03 or summary["max_abs_pitch_while_rolling_deg"] > 3
            or np.min(poses[stand, 2]) < 0.4):
        raise RuntimeError(f"Rolling validation failed: {summary}")
    return summary


if __name__ == "__main__":
    run_recording(RollRecording, check_roll, "roll", "Stand, roll and stop",
                  ("--ros-args", "-p", "sim_stand_roll:=true"))
