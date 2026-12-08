"""Record the copied SDK's gamepad lie_down -> stand transition in flat MuJoCo."""
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "src/M20_sdk_deploy"
OUTPUT = ROOT / "validation"
os.environ.update(ROS_LOCALHOST_ONLY="1", ROS_DOMAIN_ID="93", SDK_SIM_HEADLESS="1",
                  SDK_SIM_STREAM="0", MUJOCO_GL="egl")
os.environ.pop("SDK_FAULT_INJECT", None)
sys.path.insert(0, str(PKG / "scripts"))
sys.path.insert(0, str(PKG / "interface/robot/simulation"))

import cv2
import mujoco
import numpy as np
import rclpy
from drdds.msg import RobotStatus
from mujoco_simulation_ros2_flat import MuJoCoSimulationNode
from xbox_teleop import Link

FPS = 25


class RecordingComplete(Exception):
    pass


class StandRecording(MuJoCoSimulationNode):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.status = None
        self.status_time = 0.
        self.create_subscription(RobotStatus, "/rl_deploy/status", self.on_status, 1)
        self.link = Link("127.0.0.1", 30000)
        self.events = []
        self.sent = []
        self.frames = []
        self.deadline = time.monotonic() + 65
        self.heartbeat_at = 0.

    def on_status(self, msg):
        if msg.command_source != "gamepad" or msg.safety_mode:
            raise RuntimeError(f"Unexpected controller status: {msg.command_source}, safety {msg.safety_mode}")
        if not self.events or msg.current_state != self.events[-1][1]:
            self.events.append((self.timestamp, msg.current_state))
            print(f"{self.timestamp:.3f} s: {msg.current_state}", flush=True)
        self.status = msg
        self.status_time = self.timestamp

    def press(self, key):
        self.link.key("G20_KEY_" + key)
        self.sent.append((self.timestamp, key))

    def controller_ready(self):
        if time.monotonic() > self.deadline or self.controller.poll() is not None:
            raise RuntimeError(f"Controller stopped or timed out, states {self.events}, buttons {self.sent}")
        if self.status is None:
            return False
        if self.timestamp >= self.heartbeat_at:
            self.link.heartbeat()
            self.heartbeat_at = self.timestamp + 0.5
        return True

    def _publish_robot_state(self, step):
        super()._publish_robot_state(step)
        if not self.controller_ready():
            return
        state = self.status.current_state
        elapsed = self.timestamp - self.events[-1][0]
        if state == "idle" and not self.sent and elapsed >= 0.5:
            self.press("L1")
        elif state == "stand" and len(self.sent) == 1 and elapsed >= 4.5:
            self.press("R1")
        elif state == "lie_down" and len(self.sent) == 2 and elapsed >= 6.5:
            self.press("L1")
        # The first stand and lie-down establish a real FSM LieDown starting state.
        # Keep the last two seconds lying down, the button press, rise, and hold.
        if len(self.sent) >= 2 and (state == "stand" and len(self.sent) == 3
                                    or state == "lie_down" and elapsed >= 4.5):
            if step % 40 == 0:
                if self.timestamp - self.status_time > 0.3 or not self.status.telemetry_fresh:
                    raise RuntimeError("Controller telemetry became stale during recording")
                self.frames.append((self.timestamp, state, self.data.qpos.copy()))
        if len(self.sent) == 3 and state == "stand" and elapsed >= 6:
            raise RecordingComplete


def validate(sim):
    states = [state for _, state in sim.events]
    if states != ["idle", "stand", "lie_down", "stand"]:
        raise RuntimeError(f"Unexpected controller transitions {states}")
    times = np.array([t for t, _, _ in sim.frames])
    poses = np.array([q for _, _, q in sim.frames])
    hold = poses[times >= times[-1] - 2]
    before = poses[times < sim.sent[-1][0]]
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (hold[:, 4]**2 + hold[:, 5]**2), -1, 1)))
    if (not np.isfinite(poses).all() or len(before) < FPS or len(hold) < 2 * FPS
            or not np.allclose(np.diff(times), 1 / FPS)
            or before[:, 2].max() >= 0.25 or hold[:, 2].min() <= 0.40
            or np.ptp(hold[:, 2]) > 0.005 or tilt.max() > 3):
        raise RuntimeError("Stand-up posture, timing, or hold check failed")
    return dict(states=sim.events, buttons=sim.sent, frames=len(poses), fps=FPS,
                clip_start_sim_s=times[0], stand_button_video_s=sim.sent[-1][0]-times[0],
                initial_base_height_m=poses[0, 2], final_base_height_m=poses[-1, 2],
                final_2s_height_range_m=[hold[:, 2].min(), hold[:, 2].max()],
                final_2s_max_tilt_deg=tilt.max())


def render(sim, path, title="Flat-ground stand-up", captions=None):
    model = sim.model
    model.vis.global_.offwidth, model.vis.global_.offheight = 960, 540
    model.vis.map.znear = 0.035 / model.stat.extent
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [*sim.frames[0][2][:2], 0.32]
    camera.distance, camera.azimuth, camera.elevation = 1.8, 112., -12.
    scene_options = mujoco.MjvOption()
    scene_options.geomgroup[1] = 0  # hide collision overlays
    data = mujoco.MjData(model)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), FPS, (960, 540))
    if not writer.isOpened():
        raise RuntimeError("H.264 encoder unavailable")
    try:
        with mujoco.Renderer(model, 540, 960) as renderer:
            for index, (t, state, pose) in enumerate(sim.frames):
                data.qpos[:] = pose
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera, scene_option=scene_options)
                frame = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                cv2.rectangle(frame, (0, 0), (960, 46), (40, 33, 27), -1)
                cv2.putText(frame, f"M20  /  {title}", (18, 31),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (240, 240, 240), 1, cv2.LINE_AA)
                caption = (f"{t - sim.frames[0][0]:.2f} s    SDK: {state}"
                           f"    Base height: {pose[2]:.3f} m")
                if captions is not None:
                    caption += captions[index]
                if 0 <= t - sim.sent[-1][0] < 1:
                    caption += "    LB / L1 pressed"
                cv2.rectangle(frame, (0, 495), (960, 540), (40, 33, 27), -1)
                cv2.putText(frame, caption, (18, 525), cv2.FONT_HERSHEY_SIMPLEX,
                            0.67, (240, 240, 240), 1, cv2.LINE_AA)
                writer.write(frame)
    finally:
        writer.release()


def run_recording(recording_class=StandRecording, check=validate, name="standup",
                  title="Flat-ground stand-up", controller_args=()):
    OUTPUT.mkdir(exist_ok=True)
    # The SDK gamepad uses a fixed port, independent of ROS domain.
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("0.0.0.0", 30000))
    rclpy.init()
    binary = ROOT / "install/m20_sdk_deploy/lib/m20_sdk_deploy/rl_deploy"
    log_name = "controller.log" if name == "standup" else f"{name}-controller.log"
    with (OUTPUT / log_name).open("w") as log:
        controller = subprocess.Popen(["stdbuf", "-oL", str(binary), *controller_args], stdout=log, stderr=log)
        try:
            sim = recording_class(controller)
            sim.start()
        except RecordingComplete:
            pass
        finally:
            if controller.poll() is None:
                controller.send_signal(signal.SIGTERM)
                try:
                    controller.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    controller.kill()
                    controller.wait()
            if rclpy.ok():
                rclpy.shutdown()
    summary = check(sim)
    video = OUTPUT / f"flat-{name}.mp4"
    render(sim, video, title, getattr(sim, "captions", None))
    capture = cv2.VideoCapture(str(video))
    count = 0
    while capture.read()[0]:
        count += 1
    capture.release()
    if count != summary["frames"]:
        raise RuntimeError(f"Decoded {count} frames, expected {summary['frames']}")
    (OUTPUT / f"{name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run_recording()
