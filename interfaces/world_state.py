"""World State (PRD v3.3 §4.3) — dataclasses, JSON (de)serialisation, validator, provider protocol.

All coordinates are in the ROBOT BASE frame (metres, radians) unless a function says otherwise.
Sim: base = world - robot base position (identity rotation, assets/scene_layout_1112.yaml).
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

COLORS = ("red", "blue", "yellow")
CUBE_STATUSES = ("pending", "passed", "failed", "fallen")
FRAME = "robot_base"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LAYOUT = PROJECT_ROOT / "assets" / "scene_layout_1112.yaml"


def _xy(v) -> np.ndarray:
    return np.asarray(v, dtype=float).reshape(-1)[:2].copy()


def _r(v, n=5):
    if v is None:
        return None
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_r(x, n) for x in v]
    return round(float(v), n)


@dataclass
class CubeState:
    id: str
    color: str
    xy: np.ndarray
    yaw: float = 0.0
    z: float | None = None
    size: float = 0.04
    status: str = "pending"
    visible: bool = True
    tilt_deg: float = 0.0
    position_std: float = 0.0

    def __post_init__(self):
        self.xy = _xy(self.xy)


@dataclass
class GoalState:
    id: str
    color: str
    xy: np.ndarray
    base_radius: float = 0.02
    base_height: float = 0.01
    pole_radius: float = 0.0075
    height: float = 0.16
    upright: bool = True
    tilt_deg: float = 0.0
    visible: bool = True
    bottom_z: float | None = None
    position_std: float = 0.0

    def __post_init__(self):
        self.xy = _xy(self.xy)


@dataclass
class GateState:
    id: str
    color: str
    goal_ids: list
    segment_xy: np.ndarray  # (2, 2) pole centres
    center_distance: float = 0.10
    pole_gap: float = 0.085
    effective_opening: float = 0.06
    at_table_edge: bool = False
    edge_side_normal_xy: np.ndarray = field(default_factory=lambda: np.zeros(2))
    edge_distance: float = 0.0

    def __post_init__(self):
        self.segment_xy = np.asarray(self.segment_xy, dtype=float).reshape(2, 2).copy()
        self.edge_side_normal_xy = _xy(self.edge_side_normal_xy)

    @property
    def center(self) -> np.ndarray:
        return self.segment_xy.mean(axis=0)

    @property
    def direction(self) -> np.ndarray:
        d = self.segment_xy[1] - self.segment_xy[0]
        return d / max(np.linalg.norm(d), 1e-12)

    @property
    def normal(self) -> np.ndarray:
        u = self.direction
        return np.array([u[1], -u[0]])


@dataclass
class TableState:
    top_z: float
    xy_min: np.ndarray
    xy_max: np.ndarray

    def __post_init__(self):
        self.xy_min, self.xy_max = _xy(self.xy_min), _xy(self.xy_max)

    def contains(self, xy, margin: float = 0.0) -> bool:
        p = _xy(xy)
        return bool(np.all(p >= self.xy_min + margin) and np.all(p <= self.xy_max - margin))


@dataclass
class PusherState:
    tcp_xyz: list | None = None
    fixed_closed: bool = True
    lowest_point_z: float | None = None


@dataclass
class WorldState:
    table: TableState
    cubes: list = field(default_factory=list)
    goals: list = field(default_factory=list)
    gates: list = field(default_factory=list)
    pusher: PusherState = field(default_factory=PusherState)
    obstacles: list = field(default_factory=list)
    frame: str = FRAME
    source: str = "unknown"  # ground_truth | camera | layout | kinematic
    timestamp: str = ""
    robot_base_in_world: dict = field(default_factory=lambda: {"xyz_m": [0.0, 0.0, 0.0], "yaw_rad": 0.0,
                                                               "calibration_id": ""})
    frame_id: str | None = None

    # ---------------------------------------------------------------- lookup
    def cube(self, cid: str) -> CubeState | None:
        return next((c for c in self.cubes if c.id == cid), None)

    def goal(self, gid: str) -> GoalState | None:
        return next((g for g in self.goals if g.id == gid), None)

    def gate(self, gid: str) -> GateState | None:
        return next((g for g in self.gates if g.id == gid), None)

    def gate_for_color(self, color: str) -> GateState | None:
        return next((g for g in self.gates if g.color == color), None)

    def cubes_of(self, color: str) -> list:
        return [c for c in self.cubes if c.color == color]

    def copy(self) -> "WorldState":
        return copy.deepcopy(self)

    def cube_on_table(self, c: CubeState) -> bool:
        """Physically present on the table top (visible, not dropped below the top)."""
        if not c.visible:
            return False
        if c.z is not None and c.z < self.table.top_z - 0.02:
            return False
        return self.table.contains(c.xy, -1e-9)

    # ---------------------------------------------------------------- gates
    def rebuild_gates(self, cube_size: float = 0.04, inner_point=None) -> None:
        """Pair the goals of each colour into a gate (poles sorted by id) and compute at_table_edge.

        inner_point: a point on the "inner" side of the table (default: table centre) used only to break
        ties; the edge side is the normal direction with the smaller distance to the table boundary.
        """
        gates = []
        for color in COLORS:
            gs = sorted([g for g in self.goals if g.color == color], key=lambda g: g.id)
            if len(gs) != 2:
                continue
            seg = np.array([gs[0].xy, gs[1].xy])
            cd = float(np.linalg.norm(seg[1] - seg[0]))
            gate = GateState(id=f"{color}_gate", color=color, goal_ids=[gs[0].id, gs[1].id], segment_xy=seg,
                             center_distance=cd, pole_gap=cd - gs[0].pole_radius - gs[1].pole_radius,
                             effective_opening=cd - gs[0].base_radius - gs[1].base_radius)
            n = gate.normal
            best = None
            for s in (1.0, -1.0):
                dist = ray_box_distance(gate.center, s * n, self.table.xy_min, self.table.xy_max)
                if best is None or dist < best[0]:
                    best = (dist, s * n)
            gate.edge_distance = float(best[0])
            gate.edge_side_normal_xy = np.round(best[1], 9)
            gate.at_table_edge = bool(best[0] <= cube_size + 1e-9)
            gates.append(gate)
        self.gates = gates

    # ---------------------------------------------------------------- JSON (§4.3 keys)
    def to_json(self) -> dict:
        return {
            "frame": self.frame,
            "source": self.source,
            "frame_id": self.frame_id,
            "robot_base_in_world": self.robot_base_in_world,
            "timestamp": self.timestamp,
            "table": {"top_z_m": _r(self.table.top_z), "xy_min_m": _r(self.table.xy_min),
                      "xy_max_m": _r(self.table.xy_max)},
            "pusher": {"tcp_xyz_m": _r(self.pusher.tcp_xyz), "fixed_closed": self.pusher.fixed_closed,
                       "lowest_point_z_m": _r(self.pusher.lowest_point_z)},
            "objects": [{
                "id": c.id, "color": c.color, "size_m": c.size,
                "pose_xyyaw": _r([c.xy[0], c.xy[1], c.yaw]), "z_m": _r(c.z), "tilt_deg": _r(c.tilt_deg, 2),
                "status": c.status, "quality": {"visible": c.visible, "position_std_m": _r(c.position_std)},
            } for c in self.cubes],
            "goals": [{
                "id": g.id, "color": g.color, "xy_m": _r(g.xy), "base_radius_m": g.base_radius,
                "base_height_m": g.base_height, "pole_radius_m": g.pole_radius, "height_m": g.height,
                "upright": g.upright, "tilt_deg": _r(g.tilt_deg, 2), "visible": g.visible,
                "bottom_z_m": _r(g.bottom_z), "quality": {"position_std_m": _r(g.position_std)},
            } for g in self.goals],
            "gates": [{
                "id": g.id, "color": g.color, "goal_ids": list(g.goal_ids), "segment_xy_m": _r(g.segment_xy),
                "center_distance_m": _r(g.center_distance), "pole_gap_m": _r(g.pole_gap),
                "effective_opening_m": _r(g.effective_opening), "at_table_edge": g.at_table_edge,
                "edge_side_normal_xy": _r(g.edge_side_normal_xy), "edge_distance_m": _r(g.edge_distance),
            } for g in self.gates],
            "obstacles": list(self.obstacles),
        }

    @classmethod
    def from_json(cls, d: dict) -> "WorldState":
        t = d["table"]
        ws = cls(table=TableState(t["top_z_m"], t["xy_min_m"], t["xy_max_m"]),
                 frame=d.get("frame", FRAME), source=d.get("source", "unknown"), timestamp=d.get("timestamp", ""),
                 robot_base_in_world=d.get("robot_base_in_world") or {}, frame_id=d.get("frame_id"),
                 obstacles=list(d.get("obstacles", [])))
        p = d.get("pusher") or {}
        ws.pusher = PusherState(p.get("tcp_xyz_m"), bool(p.get("fixed_closed", True)), p.get("lowest_point_z_m"))
        for o in d.get("objects", []):
            q = o.get("quality") or {}
            x, y, yaw = o["pose_xyyaw"]
            ws.cubes.append(CubeState(o["id"], o["color"], [x, y], yaw, o.get("z_m"), o.get("size_m", 0.04),
                                      o.get("status", "pending"), bool(q.get("visible", True)),
                                      float(o.get("tilt_deg") or 0.0), float(q.get("position_std_m") or 0.0)))
        for g in d.get("goals", []):
            ws.goals.append(GoalState(g["id"], g["color"], g["xy_m"], g.get("base_radius_m", 0.02),
                                      g.get("base_height_m", 0.01), g.get("pole_radius_m", 0.0075),
                                      g.get("height_m", 0.16), bool(g.get("upright", True)),
                                      float(g.get("tilt_deg") or 0.0), bool(g.get("visible", True)),
                                      g.get("bottom_z_m"), float((g.get("quality") or {}).get("position_std_m") or 0)))
        for g in d.get("gates", []):
            ws.gates.append(GateState(g["id"], g["color"], list(g["goal_ids"]), g["segment_xy_m"],
                                      g.get("center_distance_m", 0.10), g.get("pole_gap_m", 0.085),
                                      g.get("effective_opening_m", 0.06), bool(g.get("at_table_edge", False)),
                                      g.get("edge_side_normal_xy", [0, 0]), g.get("edge_distance_m", 0.0)))
        return ws


@runtime_checkable
class WorldStateProvider(Protocol):
    def get_world_state(self) -> WorldState:
        """Fresh observation in the robot base frame (blocking)."""


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def ray_box_distance(o, d, lo, hi) -> float:
    """Distance from o (inside the box) along unit d to the box boundary."""
    o, d = _xy(o), _xy(d)
    ts = []
    for k in range(2):
        if d[k] > 1e-12:
            ts.append((hi[k] - o[k]) / d[k])
        elif d[k] < -1e-12:
            ts.append((lo[k] - o[k]) / d[k])
    return float(min(ts)) if ts else math.inf


# -------------------------------------------------------------------- layout -> World State
def load_layout(path=None) -> dict:
    import yaml
    p = Path(path) if path else DEFAULT_LAYOUT
    if not p.is_absolute() and not p.exists():
        p = PROJECT_ROOT / p
    with open(p) as f:
        return yaml.safe_load(f)


def base_offset_from_layout(lay: dict) -> np.ndarray:
    bp = lay["robot"]["base_pose_world"]
    q = bp.get("quat_wxyz", [1, 0, 0, 0])
    if abs(abs(q[0]) - 1.0) > 1e-6:
        raise ValueError("robot base rotation is not identity; world->base conversion not implemented")
    return np.asarray(bp["xyz"], dtype=float)


def world_to_base_xy(xy, base_xyz) -> np.ndarray:
    return _xy(xy) - np.asarray(base_xyz, float)[:2]


def base_to_world_xy(xy, base_xyz) -> np.ndarray:
    return _xy(xy) + np.asarray(base_xyz, float)[:2]


def world_state_from_layout(path=None, frame: str = "base", lay: dict | None = None) -> WorldState:
    """Reference World State from scene_layout_1112.yaml. frame='base' (default) or 'world'."""
    lay = lay or load_layout(path)
    b = base_offset_from_layout(lay) if frame == "base" else np.zeros(3)
    t = lay["table"]
    ws = WorldState(table=TableState(t["top_z"] - b[2], np.asarray(t["xy_min"]) - b[:2],
                                     np.asarray(t["xy_max"]) - b[:2]),
                    frame=FRAME if frame == "base" else "world", source="layout", timestamp=now_iso(),
                    robot_base_in_world={"xyz_m": base_offset_from_layout(lay).tolist(), "yaw_rad": 0.0,
                                         "calibration_id": "scene_layout_1112"})
    for c in lay["cubes"]:
        ws.cubes.append(CubeState(c["id"], c["color"], np.asarray(c["xy"]) - b[:2], float(c.get("yaw", 0.0)),
                                  float(c["z"]) - b[2], float(c.get("size", 0.04))))
    for g in lay["goals"]:
        ws.goals.append(GoalState(g["id"], g["color"], np.asarray(g["xy"]) - b[:2], g.get("base_radius", 0.02),
                                  g.get("base_height", 0.01), g.get("pole_radius", 0.0075), g.get("height", 0.16),
                                  bottom_z=float(g.get("bottom_z", t["top_z"])) - b[2]))
    for g in lay.get("gates", []):
        ws.gates.append(GateState(g["id"], g["color"], list(g["goal_ids"]),
                                  np.asarray(g["segment_xy"]) - b[:2], g.get("center_distance", 0.1),
                                  g.get("pole_gap", 0.085), g.get("effective_opening", 0.06),
                                  bool(g.get("at_table_edge", False)), g.get("edge_side_normal_xy", [0, 0]),
                                  g.get("edge_distance", 0.0)))
    if not ws.gates:
        ws.rebuild_gates()
    return ws


# -------------------------------------------------------------------- validator
def validate_world_state(ws: WorldState, mode: str = "run", required_colors=None, cfg: dict | None = None,
                         target_ids=None) -> list[str]:
    """Returns a list of problems (empty = OK). mode='run' requires 6 cubes + 6 goals + 3 gates (§4.1)."""
    cfg = cfg or {}
    vc = cfg.get("world_validation", {})
    max_std = float(vc.get("max_position_std_m", 0.005))
    lat_tol = float(vc.get("entry_lateral_tol_m", 0.003))
    errs = []
    if ws.frame != FRAME:
        errs.append(f"frame must be '{FRAME}', got '{ws.frame}'")
    ids = [c.id for c in ws.cubes] + [g.id for g in ws.goals]
    if len(ids) != len(set(ids)):
        errs.append("duplicate object ids")
    colors = list(required_colors) if required_colors else (
        [col for col in COLORS if any(c.status == "pending" for c in ws.cubes_of(col))] if mode == "run" else []
    )
    gate_colors = list(required_colors) if required_colors else (list(COLORS) if mode == "run" else [])
    for c in ws.cubes:
        if c.color not in COLORS:
            errs.append(f"{c.id}: unknown colour {c.color}")
        if c.status not in CUBE_STATUSES:
            errs.append(f"{c.id}: invalid status {c.status}")
        if not np.all(np.isfinite(c.xy)):
            errs.append(f"{c.id}: non-finite pose")
        if c.status == "pending" and c.visible and not ws.table.contains(c.xy):
            errs.append(f"{c.id}: pending cube outside the table XY")
        # Visible cubes (active obstacles) and pending target/run cubes must meet max_position_std.
        # Non-pending cubes that already fell through an edge gate (visible=False, std=1.0) are exempt.
        if (c.visible or (c.status == "pending" and (mode == "run" or c.color in colors))) and c.position_std > max_std:
            errs.append(f"{c.id}: position std {c.position_std:.4f} > {max_std}")
    for g in ws.goals:
        if g.color not in COLORS:
            errs.append(f"{g.id}: unknown colour {g.color}")
        if not g.visible:
            errs.append(f"{g.id}: goal not visible")
        if not g.upright:
            errs.append(f"{g.id}: goal not upright (tilt {g.tilt_deg:.1f} deg)")
        if g.position_std > max_std:
            errs.append(f"{g.id}: position std {g.position_std:.4f} > {max_std}")
    for gt in ws.gates:
        size = 0.04
        if gt.effective_opening < size + 2 * lat_tol:
            errs.append(f"{gt.id}: effective opening {gt.effective_opening:.3f} too small")
    if mode == "run":
        settled = [c for c in ws.cubes if c.status != "pending"]
        pend_vis = [c for c in ws.cubes if c.status == "pending" and c.visible]
        if not settled:
            vis = [c for c in ws.cubes if c.visible]
            if len(vis) != 6:
                errs.append(f"run mode needs 6 visible cubes, got {len(vis)}")
        else:
            if len(ws.cubes) != 6:
                errs.append(f"run mode needs 6 visible cubes, got {len(ws.cubes)}")
            elif len(pend_vis) + len(settled) != 6:
                errs.append(f"run mode needs {6 - len(settled)} pending visible cubes, got {len(pend_vis)}")
        if len([g for g in ws.goals if g.visible]) != 6:
            errs.append(f"run mode needs 6 visible goals, got {len([g for g in ws.goals if g.visible])}")
        if len(ws.gates) != 3:
            errs.append(f"run mode needs 3 gates, got {len(ws.gates)}")
    for col in colors:
        if not [c for c in ws.cubes_of(col) if c.visible and (mode != "run" or c.status == "pending")]:
            errs.append(f"no visible {col} cube")
    for col in gate_colors:
        if ws.gate_for_color(col) is None:
            errs.append(f"{col} gate (2 goals) not identified")
    for tid in target_ids or []:
        c = ws.cube(tid)
        if c is None or not c.visible:
            errs.append(f"target {tid} not visible")
    return errs
