#!/usr/bin/env python3
"""
Record the sim's MJPEG stream (SDK_SIM_STREAM=1) to an H.264 MP4 with an overlay:
test label, sim time, base height/tilt, the controller's current state, and a red
banner once CommandGuard trips. State and trips are read from rl_deploy's log.

Usage: record_stream.py --port 8091 --out run.mp4 [--label NAME] [--log rl.log]
Stops and finalizes the file on SIGINT/SIGTERM.
"""

import argparse
import json
import re
import signal
import threading
import time
import urllib.request

import cv2
import numpy as np

FPS = 20


class Overlay:
    """State parsed from the rl_deploy log and the sim's status endpoint."""

    def __init__(self, port, log_path):
        self.port = port
        self.log_path = log_path
        self.status = {}
        self.state = "starting"
        self.trip = None
        self.stop = None  # (kind, reason) from PolicyMonitor
        self.noise = None  # current noise std for noiseramp faults
        self.events = []  # (sim_time, text)
        self.lock = threading.Lock()
        threading.Thread(target=self._poll_status, daemon=True).start()
        if log_path:
            threading.Thread(target=self._tail_log, daemon=True).start()

    def _poll_status(self):
        url = f"http://localhost:{self.port}/status.json"
        while True:
            try:
                s = json.loads(urllib.request.urlopen(url, timeout=1).read())
                with self.lock:
                    self.status = s
            except Exception:
                pass
            time.sleep(0.2)

    def _event(self, text):
        with self.lock:
            self.events.append((self.status.get("sim_time", 0.0), text))
            self.events = self.events[-4:]

    def _tail_log(self):
        pos = 0
        while True:
            try:
                with open(self.log_path, "rb") as f:
                    f.seek(pos)
                    chunk = f.read()
                    pos = f.tell()
            except FileNotFoundError:
                chunk = b""
            for raw in chunk.decode(errors="replace").replace("\r", "\n").splitlines():
                line = raw.strip()
                m = re.search(r"(\w+) -+> (\w+)", line)
                if m:
                    with self.lock:
                        self.state = m.group(2)
                    self._event(f"{m.group(1)} -> {m.group(2)}")
                elif "TRIP:" in line:
                    reason = line.split("TRIP:", 1)[1].strip()
                    with self.lock:
                        self.trip = reason
                    self._event("GUARD TRIP")
                elif "[PolicyMonitor]" in line and "STOP" in line:
                    kind, reason = line.split("]", 1)[1].strip().split(":", 1)
                    with self.lock:
                        self.stop = (kind.strip(), reason.strip())
                    self._event(kind.strip().split(" (")[0])
                elif "[fault] injecting" in line:
                    self._event(line.split("]", 1)[1].strip())
                elif "[fault] noise std now" in line:
                    with self.lock:
                        self.noise = line.split("now", 1)[1].strip()
                elif "[MODE]" in line:
                    self._event("key: " + line.split("]", 1)[1].strip())
            time.sleep(0.1)

    def draw(self, img, label):
        with self.lock:
            s, state, trip, stop, events = dict(self.status), self.state, self.trip, self.stop, list(self.events)
            noise = self.noise
        h, w = img.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX

        def text(t, x, y, scale=0.6, color=(255, 255, 255), thick=1):
            cv2.putText(img, t, (x, y), font, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
            cv2.putText(img, t, (x, y), font, scale, color, thick, cv2.LINE_AA)

        text(label, 12, 30, 0.8, (80, 220, 255), 2)
        if s:
            tilt = max(abs(s.get("roll_deg", 0)), abs(s.get("pitch_deg", 0)))
            text(f"sim {s.get('sim_time', 0):6.1f} s   height {s.get('base_height', 0):.2f} m   "
                 f"tilt {tilt:5.1f} deg   max torque {s.get('max_abs_torque', 0):5.1f} Nm", 12, 58)
        text(f"state: {state}" + (f"   noise std {noise}" if noise else ""), 12, 86, 0.65, (120, 255, 120), 2)
        for i, (t, e) in enumerate(events):
            text(f"{t:6.1f} s  {e}", 12, 116 + 22 * i, 0.5, (230, 230, 230))
        if trip:
            cv2.rectangle(img, (0, h - 64), (w, h), (0, 0, 170), -1)
            text("COMMANDGUARD TRIP -> joint damping", 12, h - 38, 0.7, (255, 255, 255), 2)
            text(trip[:110], 12, h - 12, 0.5, (255, 255, 255))
        elif stop:
            hard = stop[0].startswith("HARD")
            cv2.rectangle(img, (0, h - 64), (w, h), (0, 0, 170) if hard else (0, 120, 230), -1)
            text("POLICY " + ("HARD STOP -> joint damping (latched)" if hard else "SOFT STOP -> joint damping"),
                 12, h - 38, 0.7, (255, 255, 255), 2)
            text(stop[1][:110], 12, h - 12, 0.5, (255, 255, 255))
        return img


def frames(port):
    """Yield decoded frames from the multipart MJPEG stream."""
    resp = urllib.request.urlopen(f"http://localhost:{port}/stream", timeout=10)
    while True:
        line = resp.readline()
        if not line:
            return
        if line.lower().startswith(b"content-length:"):
            n = int(line.split(b":")[1])
            resp.readline()  # blank line
            jpeg = resp.read(n)
            img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                yield img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--log", default=None)
    args = ap.parse_args()

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    overlay = Overlay(args.port, args.log)
    writer = None
    written = 0
    start = None
    last = None
    try:
        for img in frames(args.port):
            if stop.is_set():
                break
            img = overlay.draw(img, args.label)
            if writer is None:
                h, w = img.shape[:2]
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"avc1"), FPS, (w, h))
                start = time.monotonic()
            # Pace by wall clock so playback runs at real time, repeating frames to fill gaps.
            due = int((time.monotonic() - start) * FPS) + 1
            while written < due:
                writer.write(img)
                written += 1
            last = img
    except Exception as e:
        if not stop.is_set():
            print(f"[record] stream ended: {e}")
    finally:
        if writer is not None:
            if last is not None:  # hold the final frame for a second
                for _ in range(FPS):
                    writer.write(last)
            writer.release()
            print(f"[record] wrote {args.out} ({written / FPS:.1f} s)")


if __name__ == "__main__":
    main()
