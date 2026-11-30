"""Kinematic virtual world + fake robot (no physics engine).

Used by unit tests and by ``push_main.py --dry-run``: the tool's low part (points below the cube top) pushes
cubes kinematically along the motion direction (cube-cube chains included), cubes past the table edge fall,
and contact events are recorded with the same format as the Sim GT hooks (docs/interfaces_push_stack.md §2).

``virtual_z_offset``: the commanded z is lowered by this amount before computing contacts, so a dry run
executed 30 mm above the contact height still moves the virtual cubes as if it were at contact height.
"""
from __future__ import annotations

import math

import numpy as np

from interfaces.world_state import WorldState
from planning import geometry as G


class FakeRobot:
    """Minimal RobotInterface: teleports to the commanded pose (records the command history)."""

    def __init__(self, home=None):
        self.pose = list(home or [0.25, 0.25, 0.25, 0.0, 155.0, 180.0])
        self.home = list(self.pose)
        self.history = []
        self.fail_next = 0
        self.stopped = False

    def connect(self):
        pass

    def get_pose(self):
        return list(self.pose)

    def move_to(self, pose, speed=None):
        if self.fail_next > 0:
            self.fail_next -= 1
            return False
        self.history.append(("move_to", list(pose), speed))
        self.pose = list(map(float, pose))
        return True

    def move_to_timed(self, pose, seconds):
        if self.fail_next > 0:
            self.fail_next -= 1
            return False
        self.history.append(("move_to_timed", list(pose), seconds))
        self.pose = list(map(float, pose))
        return True

    def move_home(self):
        self.pose = list(self.home)
        return True

    def stop(self):
        self.stopped = True

    def emergency_stop(self):
        self.stopped = True


class KinematicWorld:
    def __init__(self, ws: WorldState, tool, cube_size: float = 0.04, virtual_z_offset: float = 0.0,
                 substep: float = 0.002, goal_contact_margin: float = 0.0):
        self.ws = ws.copy()
        self.ws.source = "kinematic"
        for c in self.ws.cubes:
            if c.z is None:
                c.z = self.ws.table.top_z + 0.5 * c.size
        self.tool = tool
        self.cube_size = cube_size
        self.virtual_z_offset = virtual_z_offset
        self.substep = substep
        self.goal_contact_margin = goal_contact_margin
        self._events = []
        self._current = set()
        self.t = 0.0
        self.tilt_override = {}   # goal_id -> tilt_deg (tests)

    # ---------------------------------------------------------------- provider + GT hooks
    def get_world_state(self) -> WorldState:
        ws = self.ws.copy()
        for g in ws.goals:
            if g.id in self.tilt_override:
                g.tilt_deg = self.tilt_override[g.id]
                g.upright = g.tilt_deg <= 15.0
        ws.rebuild_gates(self.cube_size)
        return ws

    def get_contact_events(self, clear: bool = True):
        ev = list(self._events)
        if clear:
            self._events = []
        return ev

    def get_current_contacts(self):
        return [{"a": a, "b": b, "t": self.t, "part": None, "impulse": None} for a, b in sorted(self._current)]

    def get_object_poses(self):
        out = {}
        for c in self.ws.cubes:
            out[c.id] = {"xyz": [float(c.xy[0]), float(c.xy[1]), float(c.z)], "yaw": c.yaw, "tilt_deg": c.tilt_deg}
        for g in self.ws.goals:
            out[g.id] = {"xyz": [float(g.xy[0]), float(g.xy[1]), self.ws.table.top_z], "yaw": 0.0,
                         "tilt_deg": self.tilt_override.get(g.id, g.tilt_deg)}
        return out

    def _contact(self, a, b, part=None):
        p = tuple(sorted((a, b)))
        self._current.add(p)
        self._events.append({"a": a, "b": b, "t": round(self.t, 3), "part": part, "impulse": None})

    # ---------------------------------------------------------------- kinematics
    def _tool_polys(self, pose):
        pose = list(pose)
        pose[2] -= self.virtual_z_offset
        pts = self.tool.points(pose, "all")
        top = self.ws.table.top_z
        low = pts[pts[:, 2] <= top + self.cube_size]
        base = pts[pts[:, 2] <= top + 0.012]
        cube_poly = G.convex_hull(low[:, :2]) if len(low) >= 3 else None
        base_poly = G.convex_hull(base[:, :2]) if len(base) >= 3 else None
        hi = pts[pts[:, 2] <= top + 0.16]
        pole_poly = G.convex_hull(hi[:, :2]) if len(hi) >= 3 else None
        return cube_poly, base_poly, pole_poly

    def apply_motion(self, a, b, dt: float = 0.5):
        """Move the tool from pose a to pose b and update the virtual scene."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = float(np.linalg.norm(b[:3] - a[:3]))
        n = max(1, int(math.ceil(L / self.substep)))
        self._current = set()
        for k in range(1, n + 1):
            p = a + (b - a) * (k / n)
            prev = a + (b - a) * ((k - 1) / n)
            u = p[:2] - prev[:2]
            nu = float(np.linalg.norm(u))
            u = u / nu if nu > 1e-12 else np.zeros(2)
            self.t += dt / n
            self._step(p, u)

    def _cube_poly(self, c):
        return G.rect(c.xy, c.yaw, 0.5 * c.size, 0.5 * c.size)

    def _active(self):
        return [c for c in self.ws.cubes if c.visible]

    def _separate(self, c, poly, u):
        """Smallest shift of cube c along u so that it no longer overlaps poly."""
        lo, hi = 0.0, 0.1
        if not G.polygons_intersect(self._cube_poly(c), poly):
            return 0.0
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            q = G.rect(c.xy + u * mid, c.yaw, 0.5 * c.size, 0.5 * c.size)
            if G.polygons_intersect(q, poly):
                lo = mid
            else:
                hi = mid
        return hi

    def _step(self, pose, u):
        cube_poly, base_poly, pole_poly = self._tool_polys(pose)
        # pusher vs goals
        for g in self.ws.goals:
            if base_poly is not None and G.polygons_intersect(base_poly, G.circle_poly(g.xy, g.base_radius),
                                                              self.goal_contact_margin):
                self._contact("pusher", g.id, "base")
            elif pole_poly is not None and G.polygons_intersect(pole_poly, G.circle_poly(g.xy, g.pole_radius), self.goal_contact_margin):
                self._contact("pusher", g.id, "pole")
        if cube_poly is None or not np.any(u):
            return
        # pusher pushes cubes, cubes push cubes (chain along u)
        queue = [("pusher", cube_poly)]
        moved_by = {}
        guard = 0
        while queue and guard < 50:
            guard += 1
            who, poly = queue.pop(0)
            for c in self._active():
                if c.id == who:
                    continue
                s = self._separate(c, poly, u)
                if s > 0:
                    c.xy = c.xy + u * s
                    self._contact(who, c.id)
                    moved_by[c.id] = who
                    queue.append((c.id, self._cube_poly(c)))
        for cid in moved_by:
            c = self.ws.cube(cid)
            cp = self._cube_poly(c)
            for g in self.ws.goals:
                if G.polygons_intersect(cp, G.circle_poly(g.xy, g.base_radius), self.goal_contact_margin):
                    self._contact(c.id, g.id, "base")
            if not self.ws.table.contains(c.xy):
                c.z = self.ws.table.top_z - 0.5   # fell off the edge
                c.visible = False


class TrackingRobot:
    """Wraps a robot and replays every successful move in a KinematicWorld."""

    def __init__(self, robot, world: KinematicWorld):
        self.robot = robot
        self.world = world

    def __getattr__(self, name):
        return getattr(self.robot, name)

    def get_pose(self):
        return self.robot.get_pose()

    def move_to(self, pose, speed=None):
        a = self.robot.get_pose()
        ok = self.robot.move_to(pose, speed)
        if ok:
            self.world.apply_motion(a, self.robot.get_pose())
        return ok

    def move_to_timed(self, pose, seconds):
        a = self.robot.get_pose()
        if hasattr(self.robot, "move_to_timed"):
            ok = self.robot.move_to_timed(pose, seconds)
        else:
            d = float(np.linalg.norm(np.asarray(pose[:3]) - np.asarray(a[:3])))
            ok = self.robot.move_to(pose, max(d / max(seconds, 1e-3), 1e-3))
        if ok:
            self.world.apply_motion(a, self.robot.get_pose(), seconds)
        return ok
