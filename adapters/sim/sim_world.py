"""SimWorld: ground-truth World State provider + Rule Monitor GT hooks + object reset/randomisation.

Implements (docs/interfaces_push_stack.md §1.1, §2):
  get_world_state() -> interfaces.world_state.WorldState   (source="ground_truth", robot base frame)
  get_contact_events(clear=True) -> list[dict]              (pairs touching at ANY physics step since last call)
  get_current_contacts() -> list[dict]                      (pairs touching at the last physics step)
  get_object_poses() -> {id: {"xyz", "yaw", "tilt_deg"}}    (base frame)

Contact item = {"a", "b", "t", "part", "impulse", ...}. ids: cube ids, goal ids, "pusher" (finger / gripper base /
link_6 / link_5 colliders), "robot" (link_1..link_4). Ordering convention: "pusher"/"robot" is always `a`; for
cube-goal pairs a = cube, b = goal; cube-cube and goal-goal pairs are sorted by id. `part` is "base" / "pole" for
pairs that involve a goal (classified by the contact point height in the goal frame; one item per touched part),
else None. `impulse` = max |contact force| x dt over the window [N s]. Extra keys: t_last, max_force_n, n_steps,
a_link / b_link (robot link name). Table and robot stand contacts are not reported (not in the filter list).
"""

from __future__ import annotations

import math
import os
import time

import numpy as np

from interfaces.world_state import CubeState, GoalState, PusherState, TableState, WorldState, now_iso

from .twin import CUBE_IDS, GOAL_IDS, quat_wxyz_to_mat, tilt_deg_of, yaw_of, yaw_quat_wxyz


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class SimWorld:
    def __init__(self, twin, robot=None, tool=None):
        self.twin = twin
        self.robot = robot
        self.tool = tool
        lay = twin.layout
        self.cube_spec = {c["id"]: c for c in lay["cubes"]}
        self.goal_spec = {g["id"]: g for g in lay["goals"]}
        self.gate_spec = {g["color"]: g for g in lay.get("gates", [])}
        self.cc = twin.cfg.get("contacts", {})
        self.rules = twin.cfg.get("rules", {})
        self.f_thr = float(self.cc.get("force_threshold", 0.01))
        self._acc: dict = {}
        self._cur: list = []
        self._frame_seq = 0
        self.current_layout = self.reference_layout()
        twin.add_step_callback(self._on_step)

    # ------------------------------------------------------------------------------------------- contacts
    def _classify(self, row: int, col: int):
        """-> (a, b, a_link, b_link) or None for ignored pairs."""
        tw = self.twin
        r_id = tw.body_ids[row]
        c_id = tw.filter_ids[col]
        if c_id.startswith("pusher:") or c_id.startswith("robot:"):
            kind, link = c_id.split(":", 1)
            return kind, r_id, link, None
        if c_id == r_id:
            return None
        r_cube, c_cube = r_id in CUBE_IDS, c_id in CUBE_IDS
        if r_cube != c_cube:
            return (r_id, c_id, None, None) if r_cube else (c_id, r_id, None, None)
        a, b = sorted([r_id, c_id])
        return a, b, None, None

    def _goal_part(self, goal_id: str, points_world: np.ndarray, gpos: dict) -> set:
        spec = self.goal_spec[goal_id]
        p, R = gpos[goal_id]
        h = float(spec.get("base_height", 0.01))
        parts = set()
        for pt in points_world:
            z_local = float((R.T @ (pt - p))[2])
            parts.add("base" if z_local <= h + 0.002 else "pole")
        return parts or {None}

    def _on_step(self, tw):
        F = tw.contact_force_matrix()
        mag = np.linalg.norm(F, axis=-1)
        rows, cols = np.nonzero(mag > self.f_thr)
        cur = {}
        data = None
        gpos = None
        for r, c in zip(rows.tolist(), cols.tolist()):
            cl = self._classify(r, c)
            if cl is None:
                continue
            a, b, a_link, b_link = cl
            parts = {None}
            if a in GOAL_IDS or b in GOAL_IDS:
                if data is None:
                    data = tw.contact_force_data()
                    gpos = self._goal_frames_world()
                f, pts, cnt, start = data
                n, s0 = int(cnt[r, c]), int(start[r, c])
                pts_rc = pts[s0:s0 + n] if n > 0 else np.zeros((0, 3))
                gid = b if b in GOAL_IDS else a
                parts = self._goal_part(gid, pts_rc, gpos) if n > 0 else {None}
                if a in GOAL_IDS and b in GOAL_IDS:
                    parts = {None}
            for part in parts:
                key = (a, b, part)
                fm = float(mag[r, c])
                if key not in cur or cur[key]["max_force_n"] < fm:
                    cur[key] = {"a": a, "b": b, "part": part, "max_force_n": fm, "a_link": a_link, "b_link": b_link}
        t = tw.sim_time
        self._cur = []
        for key, it in cur.items():
            item = {"a": it["a"], "b": it["b"], "t": t, "part": it["part"], "impulse": it["max_force_n"] * tw.dt,
                    "max_force_n": it["max_force_n"], "a_link": it["a_link"], "b_link": it["b_link"]}
            self._cur.append(item)
            acc = self._acc.get(key)
            if acc is None:
                self._acc[key] = dict(item, t_last=t, n_steps=1)
            else:
                acc["t_last"] = t
                acc["n_steps"] += 1
                if item["max_force_n"] > acc["max_force_n"]:
                    acc["max_force_n"] = item["max_force_n"]
                    acc["impulse"] = item["impulse"]
                if item["a_link"] and not acc.get("a_link"):
                    acc["a_link"] = item["a_link"]

    def get_contact_events(self, clear: bool = True) -> list[dict]:
        ev = sorted((dict(v) for v in self._acc.values()), key=lambda d: d["t"])
        if clear:
            self._acc = {}
        return ev

    def get_current_contacts(self) -> list[dict]:
        return [dict(v) for v in self._cur]

    def clear_contacts(self):
        self._acc = {}

    # ------------------------------------------------------------------------------------------- poses
    def _goal_frames_world(self) -> dict:
        p, q = self.twin.body_poses_world()
        out = {}
        for i, bid in enumerate(self.twin.body_ids):
            if bid in GOAL_IDS:
                out[bid] = (p[i], quat_wxyz_to_mat(q[i]))
        return out

    def get_object_poses(self) -> dict:
        p, q = self.twin.body_poses_world()
        out = {}
        for i, bid in enumerate(self.twin.body_ids):
            R = quat_wxyz_to_mat(q[i])
            out[bid] = {"xyz": self.twin.world_to_base(p[i]).tolist(), "yaw": _wrap(yaw_of(R)),
                        "tilt_deg": tilt_deg_of(R)}
        return out

    def get_world_state(self) -> WorldState:
        tw = self.twin
        lay = tw.layout
        b = tw.base_xyz
        t = lay["table"]
        ws = WorldState(table=TableState(t["top_z"] - b[2], np.asarray(t["xy_min"]) - b[:2],
                                         np.asarray(t["xy_max"]) - b[:2]),
                        source="ground_truth", timestamp=now_iso(),
                        robot_base_in_world={"xyz_m": b.tolist(), "yaw_rad": 0.0, "calibration_id": "sim_gt"},
                        frame_id=f"sim_step_{tw.n_steps}")
        poses = self.get_object_poses()
        for cid in CUBE_IDS:
            s, o = self.cube_spec[cid], poses[cid]
            ws.cubes.append(CubeState(cid, s["color"], o["xyz"][:2], o["yaw"], o["xyz"][2], float(s.get("size", 0.04)),
                                      "pending", True, o["tilt_deg"], 0.0))
        thr = float(self.rules.get("goal_tilt_fallen_deg", 15.0))
        for gid in GOAL_IDS:
            s, o = self.goal_spec[gid], poses[gid]
            ws.goals.append(GoalState(gid, s["color"], o["xyz"][:2], s.get("base_radius", 0.02), s.get("base_height", 0.01),
                                      s.get("pole_radius", 0.0075), s.get("height", 0.16), o["tilt_deg"] <= thr,
                                      o["tilt_deg"], True, o["xyz"][2]))
        ws.rebuild_gates(float(self.cube_spec[CUBE_IDS[0]].get("size", 0.04)))
        if self.robot is not None:
            tp = self.robot.tool_points()
            fixed = self.tool.is_fixed_closed() if self.tool is not None else True
            ws.pusher = PusherState([float(v) for v in tp["tcp"]], fixed, float(tp["lowest_z"]))
        return ws

    def fallen_flags(self) -> dict:
        """GT flags: cube dropped (centre z < table top - 20 mm), goal toppled (tilt > 15 deg)."""
        poses = self.get_object_poses()
        drop = float(self.rules.get("cube_drop_below_top", 0.02))
        thr = float(self.rules.get("goal_tilt_fallen_deg", 15.0))
        out = {}
        for cid in CUBE_IDS:
            out[cid] = poses[cid]["xyz"][2] < self.twin.table_top_z - drop
        for gid in GOAL_IDS:
            out[gid] = poses[gid]["tilt_deg"] > thr
        return out

    # ------------------------------------------------------------------------------------------- reset
    def reference_layout(self) -> dict:
        """{id: (x_world, y_world, yaw)} of the reference layout (scene_layout_1112.yaml)."""
        d = {cid: (c["xy"][0], c["xy"][1], float(c.get("yaw", 0.0))) for cid, c in self.cube_spec.items()}
        d.update({gid: (g["xy"][0], g["xy"][1], 0.0) for gid, g in self.goal_spec.items()})
        return d

    def layout_from_yaml(self, path: str) -> dict:
        """{id: (x_world, y_world, yaw)} from a scene-layout yaml (same schema as scene_layout_1112.yaml).

        Bodies missing from the file keep their reference pose."""
        import yaml
        if not os.path.isabs(path):
            path = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")), path)
        with open(path) as f:
            y = yaml.safe_load(f)
        d = self.reference_layout()
        for c in y.get("cubes", []) or []:
            d[c["id"]] = (float(c["xy"][0]), float(c["xy"][1]), float(c.get("yaw", 0.0)))
        for g in y.get("goals", []) or []:
            if "xy" in g:
                d[g["id"]] = (float(g["xy"][0]), float(g["xy"][1]), 0.0)
        return d

    def randomized_layout(self, rng: np.random.Generator, gates: bool = True, cubes: bool = True,
                          max_tries: int = 500) -> dict:
        rc = self.twin.cfg.get("randomize", {})
        base = self.reference_layout()
        t = self.twin.layout["table"]
        lo, hi = np.asarray(t["xy_min"]), np.asarray(t["xy_max"])
        for _ in range(max_tries):
            lay = dict(base)
            if gates:
                for color in ("red", "blue", "yellow"):
                    g1, g2 = f"{color}_goal_1", f"{color}_goal_2"
                    p1, p2 = np.array(base[g1][:2]), np.array(base[g2][:2])
                    c = 0.5 * (p1 + p2)
                    dth = math.radians(rng.uniform(-1, 1) * float(rc.get("gate_yaw_deg", 15.0)))
                    sh = rng.uniform(-1, 1, 2) * float(rc.get("gate_xy", 0.05))
                    Rz = np.array([[math.cos(dth), -math.sin(dth)], [math.sin(dth), math.cos(dth)]])
                    for gid, pp in ((g1, p1), (g2, p2)):
                        q = c + sh + Rz @ (pp - c)
                        lay[gid] = (float(q[0]), float(q[1]), 0.0)
            if cubes:
                for cid in CUBE_IDS:
                    x, y, yaw = base[cid]
                    j = rng.uniform(-1, 1, 2) * float(rc.get("cube_xy", 0.03))
                    lay[cid] = (x + j[0], y + j[1], yaw + math.radians(rng.uniform(-1, 1) * float(rc.get("cube_yaw_deg", 10))))
            if self._layout_ok(lay, lo, hi, rc):
                return lay
        raise RuntimeError("randomized_layout: no valid sample")

    def _layout_ok(self, lay, lo, hi, rc) -> bool:
        cg = float(rc.get("min_cube_gap", 0.065))
        gg = float(rc.get("min_goal_gap", 0.06))
        for gid in GOAL_IDS:
            p = np.array(lay[gid][:2])
            if np.any(p < lo + 0.02) or np.any(p > hi - 0.02):
                return False
        for i, a in enumerate(CUBE_IDS):
            pa = np.array(lay[a][:2])
            if np.any(pa < lo + 0.03) or np.any(pa > hi - 0.03):
                return False
            for bb in CUBE_IDS[i + 1:]:
                if np.linalg.norm(pa - np.array(lay[bb][:2])) < cg:
                    return False
            for gid in GOAL_IDS:
                if np.linalg.norm(pa - np.array(lay[gid][:2])) < gg:
                    return False
        return True

    def apply_layout(self, lay: dict, settle_s: float | None = None, robot_home: bool = True):
        """Teleport cubes / goals to `lay` ({id: (x_world, y_world, yaw)}), robot to home, settle, clear contacts."""
        tw = self.twin
        ids, pos, quat = [], [], []
        for bid in tw.body_ids:
            if bid not in lay:
                continue
            x, y, yaw = lay[bid]
            if bid in CUBE_IDS:
                z = float(self.cube_spec[bid]["z"]) + 0.001
            else:
                z = float(self.goal_spec[bid].get("bottom_z", tw.table_top_z_world)) + 0.001
            ids.append(bid)
            pos.append([x, y, z])
            quat.append(yaw_quat_wxyz(yaw))
        if robot_home and self.robot is not None:
            self.robot.teleport_home()
        tw.set_body_poses_world(ids, pos, quat)
        self.current_layout = dict(lay)
        tw.settle(float(tw.cfg.get("settle_s", 1.0)) if settle_s is None else settle_s)
        self.clear_contacts()

    def reset(self, randomize: bool = False, seed: int | None = None, gates: bool = True, cubes: bool = True,
              settle_s: float | None = None) -> dict:
        lay = self.randomized_layout(np.random.default_rng(seed), gates, cubes) if randomize else self.reference_layout()
        self.apply_layout(lay, settle_s)
        return lay

    def place(self, obj_id: str, xy_base, yaw: float = 0.0, settle_s: float = 0.3):
        """Move one cube / goal to a base-frame xy (scenario setup)."""
        lay = dict(self.current_layout)
        w = self.twin.base_to_world(np.asarray(xy_base, float)[:2])
        lay[obj_id] = (float(w[0]), float(w[1]), yaw)
        self.apply_layout({obj_id: lay[obj_id]}, settle_s, robot_home=False)
        self.current_layout = lay
