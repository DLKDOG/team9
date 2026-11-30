"""GuardedRobot: every Cartesian command of the push stack goes through the PushGuard (PRD §9.3, §9.11-12).

* XY: a move whose tool outline would leave the table is shortened to the last safe sample
  (``guard_clamp`` log entry); the tool lowest point / base keep-out / reach violations raise
  ``SafetyViolation`` and nothing is sent.
* Speed: capped by ``push_safety.max_tcp_speed`` (transit) / ``max_push_speed`` (contact-height moves).
  ``robot.vel_scale`` is applied by the Real adapter itself (DoosanRobot.move_to) — not here.
* Always offers ``move_to_timed(pose, seconds)`` (push_segment uses it for the 0.5 s step).
* Gripper commands are not reachable through this object.
"""
from __future__ import annotations

import math
import time

import numpy as np

from safety.guard import PushGuard, SafetyViolation, ForbiddenActionError


class GuardedRobot:
    def __init__(self, robot, guard: PushGuard, log_fn=None, on_pose=None, contact_z_band: float = 0.06,
                 dry_run_z_offset: float = 0.0):
        self.robot = robot
        self.guard = guard
        self.log_fn = log_fn
        self.on_pose = on_pose            # callback(pose) after every successful move (Rule Monitor EE checks)
        self.contact_z_band = contact_z_band
        self.dry_run_z_offset = dry_run_z_offset
        self.n_clamps = 0
        self.n_moves = 0
        self.last_cmd = None

    # ---------------------------------------------------------------- passthrough
    def connect(self):
        return self.robot.connect()

    def get_pose(self):
        return list(self.robot.get_pose())

    def stop(self):
        return self.robot.stop()

    def emergency_stop(self):
        return self.robot.emergency_stop()

    def move_home(self):
        return self.robot.move_home()

    def close(self):
        if hasattr(self.robot, "close"):
            self.robot.close()

    def __getattr__(self, name):
        if name in ("open_gripper", "close_gripper", "grasp", "release", "pick", "place"):
            raise ForbiddenActionError(f"{name} is disabled in the push stack (§9.1)")
        return getattr(self.robot, name)

    # ---------------------------------------------------------------- guarded motion
    def _log(self, kind, **kw):
        if self.log_fn:
            self.log_fn(kind, kw)

    def _is_push_height(self, pose) -> bool:
        return pose[2] < self.guard.table_top_z + self.contact_z_band + self.dry_run_z_offset

    def _prepare(self, pose):
        pose = [float(v) for v in pose]
        cur = self.get_pose()
        try:
            safe, clamped = self.guard.clamp_segment(cur, pose)
        except SafetyViolation as e:
            self._log("guard_reject", target=_r(pose), current=_r(cur), reason=str(e))
            raise
        if clamped:
            self.n_clamps += 1
            self._log("guard_clamp", target=_r(pose), clamped_to=_r(safe), current=_r(cur))
        return cur, safe, clamped

    def move_to(self, pose, speed=None):
        cur, safe, _ = self._prepare(pose)
        pushing = self._is_push_height(safe) and self._is_push_height(cur)
        v = self.guard.cap_speed(speed if speed is not None else self.guard.max_speed, pushing=pushing)
        self.last_cmd = safe
        ok = self.robot.move_to(safe, v)
        self._after(safe, ok, v)
        return ok

    def move_to_timed(self, pose, seconds: float):
        cur, safe, _ = self._prepare(pose)
        dist = float(np.linalg.norm(np.asarray(safe[:3]) - np.asarray(cur[:3])))
        pushing = self._is_push_height(safe) and self._is_push_height(cur)
        vmax = self.guard.max_push_speed if pushing else self.guard.max_speed
        seconds = max(float(seconds), dist / vmax if vmax > 0 else seconds)
        self.last_cmd = safe
        if hasattr(self.robot, "move_to_timed"):
            ok = self.robot.move_to_timed(safe, seconds)
        else:
            ok = self.robot.move_to(safe, max(dist / max(seconds, 1e-3), 1e-3))
        self._after(safe, ok, dist / max(seconds, 1e-3))
        return ok

    def _after(self, pose, ok, v):
        self.n_moves += 1
        if self.on_pose is not None:
            try:
                self.on_pose(self.get_pose())
            except Exception:
                pass
        if not ok:
            self._log("motion_error", target=_r(pose), speed=round(v, 4))

    def move_path(self, poses, speed=None) -> bool:
        for p in poses:
            if not self.move_to(p, speed):
                return False
        return True


def _r(p):
    return [round(float(x), 5) for x in p]
