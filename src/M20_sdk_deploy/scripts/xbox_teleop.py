#!/usr/bin/env python3
"""Drive rl_deploy with an Xbox (or any Linux joystick) controller.

Stands in for the DeepRobotics gamepad app: it speaks the same UDP protocol that
GamepadInterface / UdpServer expect (JSON with a 16-byte header, port 30000), so
rl_deploy must be built with RemoteCommandType::kGamepad in main.cpp.

Controls (same layout as the vendor app: L1 stand, L2 RL control, R1 lie down, R2 damping):
    Left stick          forward/back and strafe   -> X, Y
    Right stick (horiz) turn                      -> Yaw
    LB  (L1)            stand up
    LT  (L2)            start RL control (only while standing)
    RB  (R1)            lie down
    RT  (R2)            joint damping: the emergency stop, the robot goes limp
    Ctrl+C              send zero velocity and quit

Only uses the standard library: reads /dev/input/js* through the Linux joystick API.
Run with --show to print raw axis/button numbers if your controller maps differently
(e.g. over Bluetooth with xpadneo), then pass --axes / --buttons.

Speeds default to the policy's training command range (2.0 m/s forward, 1.0 m/s strafe, 2.0 rad/s yaw),
the most the robot can take: rl_deploy passes the command to the policy unclamped, so never go above it.
Lower them with --max-x / --max-y / --max-yaw (e.g. 0.7 / 0.5 / 0.7) for careful hardware tests.

Safety: the SDK keeps the last velocity it received; it does not zero it on a
heartbeat timeout. This script sends zero on exit and when the controller drops out,
but if the script is killed hard the last command stays in effect.

Examples:
    python3 xbox_teleop.py                      # sim on this machine
    python3 xbox_teleop.py --host 10.21.31.103  # robot
    python3 xbox_teleop.py --show               # print raw controller events
"""

import argparse
import errno
import glob
import json
import os
import select
import socket
import struct
import sys
import time
from datetime import datetime

# Linux joystick API (linux/joystick.h): struct js_event { u32 time; s16 value; u8 type; u8 number; }
JS_EVENT = struct.Struct("IhBB")
JS_EVENT_BUTTON, JS_EVENT_AXIS, JS_EVENT_INIT = 0x01, 0x02, 0x80
AXIS_MAX = 32767.0

# Protocol constants from gamepad_interface.hpp
TYPE_HEARTBEAT, CMD_HEARTBEAT = 100, 100
TYPE_STEER, CMD_STEER = 2, 21
TYPE_KEY, CMD_KEY = 1101, 12

# Default xpad (wired / USB dongle) layout.
DEFAULT_AXES = {"lx": 0, "ly": 1, "lt": 2, "rx": 3}
DEFAULT_BUTTONS = {"lb": 4, "rb": 5}


def header(body_len, data_id):
    """16-byte header: eb 91 eb 90 | body len (LE u16) | data id (LE u16) | 0x01 | 7 x 0."""
    return bytes([0xEB, 0x91, 0xEB, 0x90]) + struct.pack("<HH", body_len, data_id & 0xFFFF) + bytes([1]) + bytes(7)


class Link:
    def __init__(self, host, port):
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.data_id = 0

    def send(self, type_, command, items):
        msg = {"PatrolDevice": {"Type": type_, "Command": command,
                                "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                                "Items": items}}
        body = json.dumps(msg).encode()
        self.data_id += 1
        try:
            self.sock.sendto(header(len(body), self.data_id) + body, self.addr)
        except OSError as e:
            print(f"[send] {e}", file=sys.stderr)

    def steer(self, x, y, yaw):
        self.send(TYPE_STEER, CMD_STEER, {"X": round(x, 4), "Y": round(y, 4), "Yaw": round(yaw, 4)})

    def key(self, name):
        self.send(TYPE_KEY, CMD_KEY, {"KeyList": [name]})

    def heartbeat(self):
        self.send(TYPE_HEARTBEAT, CMD_HEARTBEAT, {})

    def drain(self):
        """Read replies; print any that report an error."""
        while True:
            try:
                data = self.sock.recv(65536)
            except (BlockingIOError, ConnectionRefusedError):
                return
            try:
                items = json.loads(data[16:])["PatrolDevice"]["Items"]
                if items.get("ErrorCode", 0) != 0:
                    print(f"[rl_deploy] error {items.get('ErrorCode')}: {items.get('ErrorMessage', '')}")
            except (ValueError, KeyError, TypeError):
                pass


class Joystick:
    def __init__(self, path):
        self.path = path
        self.fd = None
        self.axes, self.buttons = {}, {}

    def open(self):
        paths = [self.path] if self.path else sorted(glob.glob("/dev/input/js*"))
        for p in paths:
            try:
                self.fd = os.open(p, os.O_RDONLY | os.O_NONBLOCK)
                self.axes, self.buttons = {}, {}
                print(f"[joystick] opened {p}")
                return True
            except OSError:
                pass
        return False

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
        self.fd = None

    def read(self):
        """Apply pending events. Returns a list of (type, number, value) and False if the device went away."""
        events = []
        while True:
            try:
                data = os.read(self.fd, JS_EVENT.size * 64)
            except BlockingIOError:
                return events, True
            except OSError as e:
                if e.errno in (errno.ENODEV, errno.EIO):
                    return events, False
                raise
            if not data:
                return events, False
            for i in range(0, len(data) - JS_EVENT.size + 1, JS_EVENT.size):
                _, value, etype, number = JS_EVENT.unpack_from(data, i)
                kind = etype & ~JS_EVENT_INIT
                if kind == JS_EVENT_AXIS:
                    self.axes[number] = value / AXIS_MAX
                elif kind == JS_EVENT_BUTTON:
                    self.buttons[number] = value
                events.append((kind, number, value, bool(etype & JS_EVENT_INIT)))


def deadzone(v, dz):
    if abs(v) < dz:
        return 0.0
    return (abs(v) - dz) / (1.0 - dz) * (1 if v > 0 else -1)


def parse_map(text, default):
    m = dict(default)
    if text:
        for pair in text.split(","):
            k, v = pair.split("=")
            m[k.strip()] = int(v)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1", help="machine running rl_deploy (default: this one)")
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--device", default=None, help="joystick device (default: first /dev/input/js*)")
    ap.add_argument("--max-x", type=float, default=2.0, help="forward speed at full stick, m/s")
    ap.add_argument("--max-y", type=float, default=1.0, help="strafe speed at full stick, m/s")
    ap.add_argument("--max-yaw", type=float, default=2.0, help="yaw rate at full stick, rad/s")
    ap.add_argument("--deadzone", type=float, default=0.12)
    ap.add_argument("--rate", type=float, default=50.0, help="steer messages per second")
    ap.add_argument("--axes", default=None, help="axis numbers, e.g. lx=0,ly=1,lt=2,rx=3")
    ap.add_argument("--buttons", default=None, help="button numbers, e.g. lb=4,rb=5")
    ap.add_argument("--rt-axis", type=int, default=5, help="RT axis number (damping)")
    ap.add_argument("--show", action="store_true", help="print raw controller events and send nothing")
    args = ap.parse_args()

    axes = parse_map(args.axes, DEFAULT_AXES)
    axes["rt"] = args.rt_axis
    buttons = parse_map(args.buttons, DEFAULT_BUTTONS)

    js = Joystick(args.device)
    while not js.open():
        print("[joystick] no controller found at /dev/input/js*; retrying...", end="\r")
        time.sleep(1.0)

    if args.show:
        print("Move sticks and press buttons; Ctrl+C to quit.")
        try:
            while True:
                select.select([js.fd], [], [], 0.5)
                events, ok = js.read()
                for kind, number, value, init in events:
                    if not init:
                        print(f"{'axis  ' if kind == JS_EVENT_AXIS else 'button'} {number:2d}  {value:6d}")
                if not ok:
                    print("[joystick] disconnected")
                    return
        except KeyboardInterrupt:
            return

    link = Link(args.host, args.port)
    print(f"[link] sending to {args.host}:{args.port}  max x {args.max_x} y {args.max_y} yaw {args.max_yaw}")
    print("LB stand | LT RL control | RB lie down | RT damping | left stick move | right stick turn")

    # Trigger axes rest at -1; treat "pulled past halfway" as pressed.
    trig_prev = {"lt": False, "rt": False}
    btn_prev = {"lb": 0, "rb": 0}
    period = 1.0 / args.rate
    next_hb = 0.0
    last_print = 0.0
    connected = True

    try:
        while True:
            t0 = time.monotonic()
            if t0 >= next_hb:
                link.heartbeat()
                next_hb = t0 + 1.0

            if connected:
                _, connected = js.read()
                if not connected:
                    print("\n[joystick] disconnected: sending zero velocity, waiting for it to come back")
                    js.close()
            if not connected:
                link.steer(0.0, 0.0, 0.0)
                if js.open():
                    connected = True
                    btn_prev = {k: 1 for k in btn_prev}   # ignore buttons held while reconnecting
                    trig_prev = {k: True for k in trig_prev}
                link.drain()
                time.sleep(0.2)
                continue

            a, b = js.axes, js.buttons
            # Stick up and stick left are negative on the joystick API; the robot wants +x forward, +y left, +yaw CCW.
            x = -deadzone(a.get(axes["ly"], 0.0), args.deadzone) * args.max_x
            y = -deadzone(a.get(axes["lx"], 0.0), args.deadzone) * args.max_y
            yaw = -deadzone(a.get(axes["rx"], 0.0), args.deadzone) * args.max_yaw
            link.steer(x, y, yaw)

            # Mode keys on press (rising edge) only.
            for name, key in (("lb", "G20_KEY_L1"), ("rb", "G20_KEY_R1")):
                v = b.get(buttons[name], 0)
                if v and not btn_prev[name]:
                    link.key(key)
                    print(f"\n[key] {name.upper()} -> {key}")
                btn_prev[name] = v
            for name, key in (("lt", "G20_KEY_L2"), ("rt", "G20_KEY_R2")):
                pressed = a.get(axes[name], -1.0) > 0.0
                if pressed and not trig_prev[name]:
                    link.key(key)
                    print(f"\n[key] {name.upper()} -> {key}")
                trig_prev[name] = pressed

            link.drain()
            if t0 - last_print > 0.1:
                print(f"x {x:+.2f} m/s  y {y:+.2f} m/s  yaw {yaw:+.2f} rad/s   ", end="\r")
                last_print = t0
            time.sleep(max(0.0, period - (time.monotonic() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        for _ in range(5):
            link.steer(0.0, 0.0, 0.0)
            time.sleep(0.02)
        print("\n[link] sent zero velocity, exiting")


if __name__ == "__main__":
    main()
