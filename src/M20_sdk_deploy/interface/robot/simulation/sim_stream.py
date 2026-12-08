"""
MJPEG stream of the MuJoCo simulation, for watching it from another machine.

Renders a camera that follows the robot off-screen (EGL, no display needed),
encodes JPEG in a background thread and serves it over HTTP on 127.0.0.1 only.
Reach it through an SSH tunnel:

    ssh -L 8080:localhost:8080 <user>@<sim-host>
    # then open http://localhost:8080

Enable with SDK_SIM_STREAM=1 when running mujoco_simulation_ros2.py.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import mujoco
import numpy as np

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>M20 Sim View</title>
<style>
  :root { --bg:#111418; --fg:#e6e8eb; --muted:#9aa3ad; --panel:#1b2026; --warn:#ffb020; --bad:#ff5a5a; }
  body { margin:0; background:var(--bg); color:var(--fg); font:14px/1.4 system-ui, sans-serif; }
  main { max-width:1000px; margin:0 auto; padding:12px 16px; }
  img { width:100%; height:auto; display:block; background:#000; border-radius:6px; }
  .bar { display:flex; flex-wrap:wrap; gap:8px 18px; align-items:center; margin:10px 0; }
  .stat b { font-variant-numeric:tabular-nums; }
  .warn { color:var(--warn); } .bad { color:var(--bad); }
  button { background:var(--panel); color:var(--fg); border:1px solid #333a42; border-radius:6px;
           padding:6px 12px; font-size:14px; cursor:pointer; }
  .muted { color:var(--muted); }
</style></head>
<body><main>
  <img src="/stream" alt="Simulation view">
  <div class="bar" id="stats"><span class="muted">waiting for sim...</span></div>
  <div class="bar">
    <button data-cam="left">&#x27F2; rotate</button>
    <button data-cam="right">rotate &#x27F3;</button>
    <button data-cam="in">zoom in</button>
    <button data-cam="out">zoom out</button>
    <button data-cam="up">higher</button>
    <button data-cam="down">lower</button>
    <span class="muted">keys: arrows rotate/tilt, +/- zoom. Robot control stays in the rl_deploy terminal.</span>
  </div>
</main>
<script>
const send = c => fetch('/camera?move=' + c, {method:'POST'}).catch(() => {});
document.querySelectorAll('button[data-cam]').forEach(b => b.onclick = () => send(b.dataset.cam));
const keys = {ArrowLeft:'left', ArrowRight:'right', ArrowUp:'up', ArrowDown:'down', '+':'in', '=':'in', '-':'out'};
addEventListener('keydown', e => { if (keys[e.key]) { send(keys[e.key]); e.preventDefault(); } });
const fmt = (v, d) => (v === null || v === undefined) ? '-' : Number(v).toFixed(d);
async function poll() {
  try {
    const s = await (await fetch('/status.json')).json();
    const tilt = Math.max(Math.abs(s.roll_deg), Math.abs(s.pitch_deg));
    const rtf = s.real_time_factor;
    document.getElementById('stats').innerHTML =
      `<span class="stat">sim time <b>${fmt(s.sim_time, 1)} s</b></span>` +
      `<span class="stat ${rtf < 0.9 ? 'warn' : ''}">real-time <b>${fmt(rtf * 100, 0)}%</b></span>` +
      `<span class="stat">base height <b>${fmt(s.base_height, 2)} m</b></span>` +
      `<span class="stat ${tilt > 30 ? 'bad' : ''}">roll <b>${fmt(s.roll_deg, 1)}&deg;</b> pitch <b>${fmt(s.pitch_deg, 1)}&deg;</b></span>` +
      `<span class="stat">max |torque| <b>${fmt(s.max_abs_torque, 1)} Nm</b></span>` +
      `<span class="stat">stream <b>${fmt(s.stream_fps, 0)} fps</b></span>`;
  } catch (e) {
    document.getElementById('stats').innerHTML = '<span class="bad">sim not responding</span>';
  }
  setTimeout(poll, 250);
}
poll();
</script></body></html>
"""


class SimStreamer:
    """Call maybe_render() from the simulation loop.

    Rendering and encoding run on their own threads with a private MjData, so the
    physics loop only pays for copying qpos/qvel (microseconds) per frame. Rendering
    in the physics loop cost ~10 ms a frame and slowed the sim to ~80% of real time.
    """

    def __init__(self, model, port=8080, fps=20, width=960, height=540, host="127.0.0.1"):
        self._model = model
        # The MJCF's default off-screen buffer is 640x480; grow it rather than edit the XML.
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, height)
        # znear is relative to the scene extent, and the large scene mesh (~200 m) puts the
        # near plane ~2 m out, clipping the floor around the robot. Pin it to 5 cm.
        # Visual-only setting: physics is unaffected.
        model.vis.map.znear = 0.05 / model.stat.extent
        self._size = (height, width)
        self._render_data = mujoco.MjData(model)
        self._snapshot = None     # (qpos, qvel) from the sim loop, waiting for the renderer
        self._cam = mujoco.MjvCamera()
        self._cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        self._cam.trackbodyid = model.body("base_link").id
        self._cam.distance = 2.5
        self._cam.elevation = -20.0
        self._cam.azimuth = 135.0

        self._period = 1.0 / max(fps, 1)
        self._next_render = 0.0
        self._wall_start = None

        self._cond = threading.Condition()
        self._raw = None          # latest rendered frame, waiting for the encoder
        self._jpeg = None         # latest encoded frame
        self._seq = 0
        self._clients = 0
        self._status = {}
        self._frame_times = []
        self._running = True

        threading.Thread(target=self._render_loop, name="sim-stream-render", daemon=True).start()
        threading.Thread(target=self._encode_loop, name="sim-stream-encode", daemon=True).start()
        self._server = ThreadingHTTPServer((host, port), self._make_handler())
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, name="sim-stream-http", daemon=True).start()
        print(f"[sim_stream] serving on http://{host}:{port} "
              f"(tunnel: ssh -L {port}:localhost:{port} <this host>)", flush=True)

    # ---- called from the sim loop ----------------------------------------
    def maybe_render(self, data, sim_time, torque=None):
        now = time.monotonic()
        if self._wall_start is None:
            self._wall_start = now - sim_time
        if now < self._next_render:
            return
        self._next_render = now + self._period

        qw, qx, qy, qz = data.qpos[3:7]
        roll = np.degrees(np.arctan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy)))
        pitch = np.degrees(np.arcsin(np.clip(2 * (qw * qy - qz * qx), -1.0, 1.0)))
        wall = now - self._wall_start
        status = {
            "sim_time": float(sim_time),
            "real_time_factor": float(sim_time / wall) if wall > 0.5 else None,
            "base_height": float(data.qpos[2]),
            "roll_deg": float(roll),
            "pitch_deg": float(pitch),
            "max_abs_torque": float(np.max(np.abs(data.actuator_force))) if self._model.nu else 0.0,
            "stream_fps": self._fps(),
        }

        with self._cond:
            self._status = status
            if self._clients > 0:  # nobody watching: skip rendering entirely
                self._snapshot = (data.qpos.copy(), data.qvel.copy())
                self._cond.notify_all()

    def close(self):
        self._running = False
        with self._cond:
            self._cond.notify_all()
        try:
            self._server.shutdown()
        except Exception:
            pass

    # ---- internals --------------------------------------------------------
    def _render_loop(self):
        # The GL context belongs to the thread that creates it, so create it here.
        renderer = mujoco.Renderer(self._model, *self._size)
        rd = self._render_data
        try:
            while self._running:
                with self._cond:
                    while self._snapshot is None and self._running:
                        self._cond.wait(0.5)
                    snap, self._snapshot = self._snapshot, None
                if snap is None:
                    continue
                rd.qpos[:], rd.qvel[:] = snap
                mujoco.mj_forward(self._model, rd)
                renderer.update_scene(rd, self._cam)
                frame = renderer.render().copy()
                with self._cond:
                    self._raw = frame
                    self._cond.notify_all()
        finally:
            try:
                renderer.close()
            except Exception:
                pass  # EGL teardown errors at exit are harmless

    def _fps(self):
        t = time.monotonic()
        self._frame_times = [x for x in self._frame_times if t - x < 2.0]
        return len(self._frame_times) / 2.0

    def _encode_loop(self):
        while self._running:
            with self._cond:
                while self._raw is None and self._running:
                    self._cond.wait(0.5)
                raw, self._raw = self._raw, None
            if raw is None:
                continue
            ok, buf = cv2.imencode(".jpg", raw[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                continue
            with self._cond:
                self._jpeg = buf.tobytes()
                self._seq += 1
                self._frame_times.append(time.monotonic())
                self._cond.notify_all()

    def _move_camera(self, move):
        c = self._cam
        if move == "left":
            c.azimuth += 15
        elif move == "right":
            c.azimuth -= 15
        elif move == "up":
            c.elevation = max(c.elevation - 5, -85)
        elif move == "down":
            c.elevation = min(c.elevation + 5, 5)
        elif move == "in":
            c.distance = max(c.distance * 0.85, 0.6)
        elif move == "out":
            c.distance = min(c.distance / 0.85, 15)
        else:
            return False
        return True

    def _make_handler(self):
        streamer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, ctype, body):
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = self.path.split("?")[0]
                if path == "/":
                    self._send(200, "text/html; charset=utf-8", PAGE.encode())
                elif path == "/status.json":
                    with streamer._cond:
                        body = json.dumps(streamer._status).encode()
                    self._send(200, "application/json", body)
                elif path == "/stream":
                    self._stream()
                else:
                    self._send(404, "text/plain", b"not found")

            def do_POST(self):
                path, _, query = self.path.partition("?")
                move = dict(p.split("=", 1) for p in query.split("&") if "=" in p).get("move", "")
                if path == "/camera" and streamer._move_camera(move):
                    self._send(204, "text/plain", b"")
                else:
                    self._send(400, "text/plain", b"bad request")

            def _stream(self):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                with streamer._cond:
                    streamer._clients += 1
                last = 0  # _seq stays 0 until the first frame is encoded
                try:
                    while streamer._running:
                        with streamer._cond:
                            streamer._cond.wait_for(
                                lambda: streamer._seq != last or not streamer._running, timeout=1.0)
                            if streamer._seq == last:
                                continue
                            jpeg, last = streamer._jpeg, streamer._seq
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                         + f"Content-Length: {len(jpeg)}\r\n\r\n".encode()
                                         + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    with streamer._cond:
                        streamer._clients -= 1

        return Handler
