"""Push-segment execution module (PRD §10.0.1 item 7): one gate-pass push of a target cube on the real robot
(or the Sim adapter) with the same observation -> action -> TCP-target chain as the Isaac Lab training env
(isaaclab_push/push_env.py). Sim and Real share this code; it depends on numpy (+ torch only for mode "rl").

Modes (config ``mode``)
  * "scripted": ScriptedPusher (numpy port of isaaclab_push/scripted_push.py, residual 0).
  * "rl":       ``<policy_dir>/policy_full.pt`` (TorchScript, obs [N,22] -> executed action [N,2]; obs
                normalization, the scripted base action and the residual composition are baked in) checked
                against ``<policy_dir>/push_policy_spec.json``.
  Both return the EXECUTED action in [-1, 1]^2 (gate frame, x 1 = 0.03 m); everything downstream is shared.

Frames
  * All inputs/outputs are in the ROBOT BASE frame (real system: perception gives camera-frame points,
    T_base_camera maps them to base). The Lab world frame is base + (-0.10, -0.35, 0.81) with identity rotation
    (assets/scene_layout_1112.yaml), so base = world - base_pos.
  * Gate frame (isaaclab_push/gate_frame.py): origin = midpoint of the two poles, x horizontal and perpendicular
    to the pole segment with the sign chosen so that the cube is at x < 0 (pass direction +x), y = x rotated
    +90 deg about +z. Computed ONCE at segment start from the measured poles (as in training, where it is fixed
    per episode).

Observation (22, identical to PushEnv._get_observations)
  0:2 cube xy (gate)  2:4 sin4yaw, cos4yaw  4:6 tcp xy (gate)  6:8 tcp - cube  8:10 previous EXECUTED action
  10 gate effective half opening (0.03)  11 is_edge  12 edge distance (edge gates; else cap 0.30)
  13:22 nearest 3 obstacles (other cubes + other goals) relative to the cube: (dx, dy, mask) x 3, sorted by
  distance, missing slots 0.

Observation delay (``object_obs_delay_steps``)
  Training: the action for step t+1 is computed from the TCP after move t (fresh) but the cube/obstacle values
  measured at the end of step t-1 (one step old, camera latency model). On the real robot the scene is
  re-observed after each move completes, i.e. the measurement is fresh.
    1 = training-identical: objects from the PREVIOUS observation (the one before the last move), TCP fresh;
        at the first step the current observation is used (as after an env reset).
    0 = fresh objects (no delay).
    "auto" (default) = 1 in mode "rl" (the policy was trained on the delayed input), 0 in mode "scripted"
        (the scripted pusher has no learned delay compensation; fresh data is better).
  Sim validation 1113 (128 eps each, strict): rl stage 4 76.6% (delay 1) vs 66.4% (delay 0), stage 3 90.6/89.8%;
  scripted stage 3 40.6% (delay 1) vs 47.7% (delay 0), stage 4 28.1/34.4%; stage 1 100% in all cases.

Tool orientation / TCP target
  R_tool(base) = Rz(yaw) * Ry(-pitch) * Rx(pi), yaw = gate yaw (world yaw of gate +x) + tool_yaw_offset,
  pitch 25 deg (fingertip leads along the push direction; the vertical +-X face of link_6 faces gate +x).
  Doosan ZYZ (A, B, C) = (yaw_deg, 180 - pitch_deg, 180)   [Rx(pi) = Ry(pi) Rz(pi)], see tool_zyz().
  The pose is the TCP pose: the pendant TCP must be set to link_6 + (0, 0, 0.124831) m, no rotation (R1).
  TCP z is fixed at the contact height: table_top + clearance(5 mm) + dz cos(p) + half_thickness sin(p).

Safety (identical to the training guard, base frame) + hard checks
  table XY clamp with margin 0.01, base keep-out r 0.20 / max reach 0.80, stand footprint (+0.06) pushed to +y;
  hard: tool lowest point z >= table_top + 3 mm, step length <= 0.03 m, |current z - contact z| <= z_tol.
  Speed = step length / 0.5 s (timed linear move), capped by ``max_push_speed``.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CFG_YAML = Path(__file__).resolve().with_name("push_segment_cfg.yaml")


def _load_by_path(name: str, rel: str):
    """Import a project file without importing its package (isaaclab_push/__init__ needs gymnasium)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gf = _load_by_path("_push_segment_gate_frame", "isaaclab_push/gate_frame.py")

STATUS_SUCCESS = "success"
STATUS_TIMEOUT = "timeout"
STATUS_YAW_TRUNC = "yaw_trunc"
VIOLATIONS = ("goal_moved", "goal_tilt", "other_cube", "other_gate", "drop", "flip")


class PushSafetyError(RuntimeError):
    """A commanded pose failed a hard check; nothing was sent to the robot."""


# ---------------------------------------------------------------------------------------------- config
@dataclass
class PushSegmentConfig:
    mode: str = "scripted"  # "scripted" | "rl"
    policy_dir: str | None = None  # dir with policy_full.pt + push_policy_spec.json (mode rl; optional for scripted)
    strict_spec_check: bool = True  # rl: raise if the spec disagrees with this config
    # True when table bounds / top z come from an on-site measurement (config/real.yaml `table:`): the spec check
    # then only warns about table / contact-z differences (physical facts, not policy parameters).
    measured_scene: bool = False
    # --- scene geometry, ROBOT BASE frame (defaults: scene_layout_1112.yaml minus base (-0.10, -0.35, 0.81))
    table_xy_min: tuple = (-0.185, -0.25)
    table_xy_max: tuple = (0.385, 0.95)
    table_top_z: float = -0.03
    base_xy: tuple = (0.0, 0.0)
    stand_center_xy: tuple = (0.0, 0.0)
    stand_size_xy: tuple = (0.22, 0.18)
    # --- Safety Guard (= push_env._guard)
    table_margin: float = 0.01
    base_keepout_radius: float = 0.20
    max_reach_radius: float = 0.80
    stand_keepout_margin: float = 0.06
    # --- tool (assets/pusher_closed_measurement.json; TCP = link_6 + tcp_offset_z along the tool axis)
    tcp_offset_z: float = 0.1248313
    lowest_point_offset_z: float = 0.1448313
    pusher_half_thickness: float = 0.013
    tool_pitch_deg: float = 25.0
    tool_yaw_offset_deg: float = 0.0
    lowest_point_clearance: float = 0.005  # contact height rule (training)
    min_lowest_clearance: float = 0.003  # hard check
    contact_tcp_z: float | None = None  # override (base frame); None = rule above
    z_tol: float = 0.01  # |current TCP z - contact z| allowed while pushing
    # --- action / timing
    action_scale: float = 0.03
    max_step: float = 0.03
    step_time: float = 0.5
    max_push_speed: float = 0.06  # m/s cap (0.03 m / 0.5 s)
    approach_speed: float = 0.05
    approach_fast_speed: float = 0.0  # > 0: fast transit + descent down to contact_z + 0.035 m, then soft land
    approach_dz: float = 0.08  # pre-push approach / retreat height above the contact z
    start_back_extra: float = 0.01  # extra pre-push clearance behind cube along gate -x
    dry_run_z_offset: float = 0.0  # > 0: every commanded z is lifted by this (motion dry run, no contact)
    # --- observation
    obs_dim: Any = "auto"  # "auto" (from policy spec if present, else 22) | 22 | 26
    auto_sync_spec: bool = True  # sync untouched defaults (obs_dim, action_scale, max_step, start_back_extra) from spec
    j3_fail_deg: float = 132.0  # slot 24 normalization threshold (matches PushEnvCfg.j3_fail_deg)
    j5_fail_deg: float = 8.0    # slot 25 normalization threshold (matches PushEnvCfg.j5_fail_deg)
    object_obs_delay_steps: Any = "auto"  # "auto" (rl -> 1, scripted -> 0) | 1 = training-identical | 0 = fresh
    zero_obstacle_obs: Any = "auto"  # "auto" (from spec) | True | False
    cube_size: float = 0.04
    gate_effective_half_opening: float = 0.03
    edge_dist_cap: float = 0.30
    n_obs_points: int = 3
    tcp_push_offset_m: float = 0.0  # real fingertip taper offset along gate +x added to obs TCP only
    tcp_lat_offset_m: float = 0.0  # real taped fingertip lateral offset along gate +y added to start_pose/obs TCP
    edge_pass_extra_m: float = 0.0  # extra gate +x clearance required before non-fallen through on edge gates
    # --- episode / judging (= push_env cfg)
    max_steps: int = 40
    pass_target_x: float = 0.06
    cross_y_tol: float = 0.05
    fall_drop_z: float = 0.05
    other_cube_move_fail: float = 0.005  # real: raise to >= 3 sigma of the perception noise if needed
    goal_move_fail: float = 0.010  # no contact sensor on the real robot: pole displacement replaces it
    goal_tilt_fail_deg: float = 15.0
    cube_flip_deg: float = 30.0
    yaw_truncate_deg: float = 20.0
    # --- scripted pusher parameters (ScriptedPusher defaults; push_front derived from the tool geometry)
    scripted: dict = field(default_factory=lambda: dict(
        pass_target_x=0.06, overshoot=0.03, lateral_tol=0.008, precontact_gap=0.012, side_clear=0.035,
        lat_gain=0.5, lat_deadband=0.002, pass_x=0.026, fast_xmax=None, fast_dx=0.03, edge_pass_extra=None))
    _explicit_keys: frozenset = field(default_factory=frozenset, repr=False, compare=False)

    # derived ---------------------------------------------------------------------------------------
    @property
    def pitch_rad(self) -> float:
        return math.radians(self.tool_pitch_deg)

    @property
    def dz(self) -> float:
        return self.lowest_point_offset_z - self.tcp_offset_z

    @property
    def push_front(self) -> float:
        """Horizontal distance TCP -> push face along gate +x (push_env.push_front)."""
        p = self.pitch_rad
        return self.pusher_half_thickness * math.cos(p) + self.dz * math.sin(p)

    @property
    def lowest_drop(self) -> float:
        """TCP z - tool lowest point z (vertical)."""
        p = self.pitch_rad
        return self.dz * math.cos(p) + self.pusher_half_thickness * math.sin(p)

    @property
    def contact_z(self) -> float:
        if self.contact_tcp_z is not None:
            return float(self.contact_tcp_z)
        return self.table_top_z + self.lowest_point_clearance + self.lowest_drop

    # io ------------------------------------------------------------------------------------------
    @classmethod
    def from_dict(cls, d: dict | None) -> "PushSegmentConfig":
        d = dict(d or {})
        names = {f.name for f in fields(cls) if not f.name.startswith("_")}
        unknown = set(d) - names - {"scene_layout", "notes"}
        if unknown:
            raise KeyError(f"unknown push_segment config keys: {sorted(unknown)}")
        base = cls()
        if d.get("scene_layout"):
            base = cls.from_scene_layout(d["scene_layout"])
        kw = {f.name: getattr(base, f.name) for f in fields(cls) if not f.name.startswith("_")}
        kw["scripted"] = dict(kw["scripted"])
        for k, v in d.items():
            if k in names:
                if k == "scripted":
                    kw[k] = {**kw[k], **(v or {})}
                else:
                    kw[k] = tuple(v) if isinstance(v, list) else v
        if kw.get("policy_dir"):
            pd = Path(os.path.expanduser(str(kw["policy_dir"])))
            kw["policy_dir"] = str(pd if pd.is_absolute() else PROJECT_ROOT / pd)
        kw["_explicit_keys"] = frozenset(k for k in d.keys() if k in names)
        return cls(**kw)

    @classmethod
    def from_yaml(cls, path: str | os.PathLike | None = None, section: str | None = None) -> "PushSegmentConfig":
        import yaml

        with open(path or DEFAULT_CFG_YAML) as f:
            d = yaml.safe_load(f) or {}
        if section:
            d = d.get(section, {})
        elif "push_segment" in d:
            d = d["push_segment"]
        return cls.from_dict(d)

    @classmethod
    def from_scene_layout(cls, yaml_path: str | None = None) -> "PushSegmentConfig":
        """Base-frame geometry from the Lab scene layout (world - robot base; base rotation must be identity)."""
        lay_mod = _load_by_path("_push_segment_layout", "isaaclab_push/layout.py")
        if yaml_path not in (None, True, "default"):
            p = Path(yaml_path)
            lay = lay_mod.load_layout(str(p if p.is_absolute() else PROJECT_ROOT / p), lay_mod.PUSHER_JSON)
        else:
            lay = lay_mod.LAYOUT
        q = lay.robot_base_quat_wxyz
        if abs(abs(q[0]) - 1.0) > 1e-6:
            raise ValueError("robot base rotation is not identity; base-frame conversion not implemented")
        b = np.asarray(lay.robot_base_pos, dtype=float)
        return cls(
            table_xy_min=tuple(np.asarray(lay.table_xy_min) - b[:2]),
            table_xy_max=tuple(np.asarray(lay.table_xy_max) - b[:2]),
            table_top_z=float(lay.table_top_z - b[2]),
            base_xy=(0.0, 0.0),
            stand_center_xy=tuple(np.asarray(lay.stand_center[:2]) - b[:2]),
            stand_size_xy=tuple(lay.stand_size[:2]),
            tcp_offset_z=float(lay.tcp_offset_flange[2]),
            lowest_point_offset_z=float(lay.lowest_point_offset_flange[2]),
            pusher_half_thickness=float(lay.contact_face_half_thickness),
        )


# ---------------------------------------------------------------------------------------------- rotations
def _rz(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ry(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rx(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def tool_rotation(yaw_rad: float, pitch_rad: float) -> np.ndarray:
    """Training tool orientation (kinematics.tool_down_R): Rz(yaw) Ry(-pitch) Rx(pi)."""
    return _rz(yaw_rad) @ _ry(-pitch_rad) @ _rx(math.pi)


def _wrap_deg(a: float) -> float:
    a = (a + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def tool_zyz(yaw_rad: float, pitch_rad: float) -> tuple[float, float, float]:
    """Doosan posx ZYZ (A, B, C) in deg with Rz(A) Ry(B) Rz(C) == tool_rotation(yaw, pitch).

    Rx(pi) = Ry(pi) Rz(pi)  =>  Rz(yaw) Ry(-p) Rx(pi) = Rz(yaw) Ry(pi - p) Rz(pi)."""
    return (_wrap_deg(math.degrees(yaw_rad)), 180.0 - math.degrees(pitch_rad), 180.0)


def zyz_to_rotation(a_deg: float, b_deg: float, c_deg: float) -> np.ndarray:
    a, b, c = np.radians([a_deg, b_deg, c_deg])
    return _rz(a) @ _ry(b) @ _rz(c)


def rotation_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion (x, y, z, w), w >= 0 (Isaac Lab 3.0 convention is xyzw)."""
    m = np.asarray(R, dtype=float)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w])
    q /= np.linalg.norm(q)
    return -q if q[3] < 0 else q


def quat_xyzw_to_zyz(q_xyzw) -> tuple[float, float, float]:
    """Env tool quaternion (x, y, z, w; PushEnv.tool_quat_w) -> Doosan ZYZ (deg), non-singular branch B in (0,180)."""
    x, y, z, w = [float(v) for v in q_xyzw]
    R = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    b = math.acos(max(-1.0, min(1.0, R[2, 2])))
    if math.sin(b) < 1e-9:
        raise ValueError("ZYZ singular (B = 0/180); pitch must be non-zero for a unique (A, C)")
    a = math.atan2(R[1, 2], R[0, 2])
    c = math.atan2(R[2, 1], -R[2, 0])
    return (_wrap_deg(math.degrees(a)), math.degrees(b), _wrap_deg(math.degrees(c)))


# ---------------------------------------------------------------------------------------------- scene inputs
def _xy(v) -> np.ndarray:
    a = np.asarray(v, dtype=float).reshape(-1)
    return a[:2].copy()


def _get(d, k, default=None):
    if isinstance(d, dict):
        return d.get(k, default)
    return getattr(d, k, default)


def _yaw_rad(t) -> float:
    if _get(t, "yaw_deg") is not None:
        return math.radians(float(_get(t, "yaw_deg")))
    return float(_get(t, "yaw", 0.0))


def normalize_scene(target, gate, obstacles) -> dict:
    """Canonical scene dict (base frame).

    target:    {"xy": [x, y], "yaw": rad | "yaw_deg": deg, optional "z", "visible" (False = not found / fell),
                "tilt_deg" (cube up-axis tilt)}
    gate:      {"pole1": [x, y], "pole2": [x, y], "at_table_edge": bool, optional "tilt_deg": [t1, t2]}
    obstacles: [{"id": str, "kind": "cube"|"goal", "xy": [x, y], optional "gate_id" (pairs of other goals form
                other gates), "z", "tilt_deg"}]  (other-colour cubes and every goal that is not the target gate)
    """
    tz = _get(target, "z")
    obs = []
    for i, o in enumerate(obstacles or []):
        obs.append({
            "id": str(_get(o, "id", f"obs{i}")),
            "kind": str(_get(o, "kind", "cube")),
            "xy": _xy(_get(o, "xy")),
            "gate_id": _get(o, "gate_id"),
            "z": None if _get(o, "z") is None else float(_get(o, "z")),
            "tilt_deg": _get(o, "tilt_deg"),
            "visible": bool(_get(o, "visible", True)),
        })
    return {
        "target": {
            "xy": _xy(_get(target, "xy")), "yaw": _yaw_rad(target),
            "z": None if tz is None else float(tz), "visible": bool(_get(target, "visible", True)),
            "tilt_deg": _get(target, "tilt_deg"),
        },
        "gate": {
            "pole1": _xy(_get(gate, "pole1")), "pole2": _xy(_get(gate, "pole2")),
            "at_table_edge": bool(_get(gate, "at_table_edge", False)), "tilt_deg": _get(gate, "tilt_deg"),
        },
        "obstacles": obs,
        "_normalized": True,
    }


def _as_scene(scene) -> dict:
    if isinstance(scene, dict) and scene.get("_normalized"):
        return scene
    return normalize_scene(_get(scene, "target"), _get(scene, "gate"), _get(scene, "obstacles", []))


# ---------------------------------------------------------------------------------------------- gate frame
@dataclass
class GateFrame:
    origin: np.ndarray
    x: np.ndarray
    y: np.ndarray
    is_edge: bool
    edge_dist: float

    @property
    def yaw(self) -> float:
        return float(math.atan2(self.x[1], self.x[0]))

    def to_gate(self, p_xy) -> np.ndarray:
        return np.asarray(gf.world_to_gate_pos(np.asarray(p_xy, float), self.origin, self.x, self.y))

    def vec_to_base(self, v_g) -> np.ndarray:
        return np.asarray(gf.gate_to_world_vec(np.asarray(v_g, float), self.x, self.y))

    def to_base(self, p_g) -> np.ndarray:
        return np.asarray(gf.gate_to_world_pos(np.asarray(p_g, float), self.origin, self.x, self.y))

    def yaw_to_gate(self, yaw_base: float) -> float:
        return float(gf.world_to_gate_yaw(np.asarray(yaw_base, float), self.x))


def make_gate_frame(pole1, pole2, cube_xy, at_table_edge: bool, cfg: PushSegmentConfig) -> GateFrame:
    """Gate frame with the cube on the x < 0 side + the edge-distance feature (push_env._sample_task)."""
    o, x, y = gf.gate_frame_from_poles(_xy(pole1)[None], _xy(pole2)[None], _xy(cube_xy)[None])
    o, x, y = o[0], x[0], y[0]
    tmin, tmax = np.asarray(cfg.table_xy_min, float), np.asarray(cfg.table_xy_max, float)

    def _ed(vx):
        if vx[0] > 0.7:
            return tmax[0] - o[0]
        if vx[0] < -0.7:
            return o[0] - tmin[0]
        return (tmax[1] - o[1]) if vx[1] > 0 else (o[1] - tmin[1])

    ed = _ed(x)
    if at_table_edge and _ed(-x) < ed:
        x, y, ed = -x, -y, _ed(-x)
    ed = float(ed) if at_table_edge else float(cfg.edge_dist_cap)
    return GateFrame(o, x, y, bool(at_table_edge), ed)


# ---------------------------------------------------------------------------------------------- observation
def resolve_obs_dim(cfg: PushSegmentConfig) -> int:
    if cfg.obs_dim != "auto":
        return int(cfg.obs_dim)
    if cfg.policy_dir and (Path(cfg.policy_dir) / "push_policy_spec.json").is_file():
        return int(load_spec(cfg.policy_dir).get("observation", {}).get("dim", 22))
    return 22


def sync_spec_defaults(cfg: PushSegmentConfig) -> PushSegmentConfig:
    """When auto_sync_spec is True and policy_dir has push_policy_spec.json, sync untouched default fields
    (obs_dim, action_scale, max_step, max_push_speed, start_back_extra) from the exported spec."""
    if not getattr(cfg, "auto_sync_spec", True) or not cfg.policy_dir:
        return cfg
    spec_path = Path(cfg.policy_dir) / "push_policy_spec.json"
    if not spec_path.is_file():
        return cfg
    spec = load_spec(cfg.policy_dir)
    explicit = getattr(cfg, "_explicit_keys", frozenset())
    upd: dict[str, Any] = {}
    spec_dim = int(spec.get("observation", {}).get("dim", 22))
    if cfg.obs_dim == "auto":
        upd["obs_dim"] = spec_dim
    spec_scale = spec.get("action", {}).get("scale_m")
    if spec_scale is not None and "action_scale" not in explicit and abs(cfg.action_scale - 0.03) < 1e-9:
        s_m = float(spec_scale)
        if abs(s_m - 0.03) > 1e-9:
            upd["action_scale"] = s_m
            if "max_step" not in explicit and cfg.max_step < s_m:
                upd["max_step"] = s_m
            if "max_push_speed" not in explicit and cfg.max_push_speed < s_m / max(cfg.step_time, 1e-6):
                upd["max_push_speed"] = round(s_m / max(cfg.step_time, 1e-6), 6)
    spec_back = spec.get("tool", {}).get("start_back_extra_m")
    if spec_back is not None and "start_back_extra" not in explicit and abs(cfg.start_back_extra - 0.01) < 1e-9:
        upd["start_back_extra"] = float(spec_back)
    return replace(cfg, **upd) if upd else cfg


def build_obs(frame: GateFrame, cube_xy, cube_yaw: float, obstacles_xy, tcp_xy, prev_action,
              cfg: PushSegmentConfig, zero_obstacles: bool = False, joints_rad=None) -> np.ndarray:
    """22-dim or 26-dim policy observation (float32). obstacles_xy: (K, 2) base-frame points of ACTIVE obstacles."""
    cube_g = frame.to_gate(cube_xy)
    yaw_g = frame.yaw_to_gate(cube_yaw)
    tcp_g = frame.to_gate(tcp_xy)
    near = np.zeros((cfg.n_obs_points, 3))
    pts = np.asarray(obstacles_xy, float).reshape(-1, 2)
    if len(pts) and not zero_obstacles:
        rel = frame.to_gate(pts) - cube_g[None]
        order = np.argsort(np.linalg.norm(rel, axis=-1), kind="stable")[: cfg.n_obs_points]
        for k, j in enumerate(order):
            near[k] = (rel[j, 0], rel[j, 1], 1.0)
    obs22 = [
        cube_g, [math.sin(4 * yaw_g), math.cos(4 * yaw_g)], tcp_g, tcp_g - cube_g,
        np.asarray(prev_action, float).reshape(2),
        [cfg.gate_effective_half_opening, 1.0 if frame.is_edge else 0.0, frame.edge_dist],
        near.reshape(-1),
    ]
    dim = resolve_obs_dim(cfg)
    if dim >= 26:
        base_g = frame.to_gate(np.asarray(cfg.base_xy, float))
        base_dir_g = np.clip((base_g - tcp_g) / 0.60, -2.0, 2.0)
        if joints_rad is not None:
            q = np.asarray(joints_rad, float).reshape(-1)
            q3_abs, q5_abs = abs(float(q[2])), abs(float(q[4]))
        else:
            q3_abs, q5_abs = math.radians(95.0), math.radians(25.0)
        j3_margin = float(np.clip((math.radians(cfg.j3_fail_deg) - q3_abs) / math.radians(45.0), -1.0, 1.0))
        j5_margin = float(np.clip((q5_abs - math.radians(cfg.j5_fail_deg)) / math.radians(35.0), -1.0, 1.0))
        obs22.append([base_dir_g[0], base_dir_g[1], j3_margin, j5_margin])
    obs = np.concatenate(obs22)
    return obs[:dim].astype(np.float32)


# ---------------------------------------------------------------------------------------------- controllers
class ScriptedPusherNP:
    """numpy port of isaaclab_push/scripted_push.py ScriptedPusher (batched, same arithmetic; equivalence is
    unit-tested against the torch original). Input obs (N, 22|26) or (22|26,), output executed action."""

    def __init__(self, action_scale=0.03, cube_size=0.04, pusher_half_thickness=0.0075, pass_target_x=0.06,
                 overshoot=0.03, lateral_tol=0.008, precontact_gap=0.012, side_clear=0.035, lat_gain=0.5,
                 lat_deadband=0.002, pass_x=0.026, fast_xmax=None, fast_dx=0.03, edge_pass_extra=None):
        self.s, self.h, self.pht, self.tx = action_scale, 0.5 * cube_size, pusher_half_thickness, pass_target_x
        self.overshoot, self.lat_tol, self.gap, self.side_clear = overshoot, lateral_tol, precontact_gap, side_clear
        self.lat_gain, self.lat_deadband, self.pass_x = lat_gain, lat_deadband, pass_x
        self.fast_xmax, self.fast_dx = fast_xmax, fast_dx
        self.edge_pass_extra = edge_pass_extra
        self.fast = None

    def __call__(self, obs) -> np.ndarray:
        # line-by-line mirror of the torch version: float32 arrays, python-float scalars (cast to float32)
        o = np.asarray(obs, dtype=np.float32)
        single = o.ndim == 1
        o = o.reshape(-1, o.shape[-1])
        f32 = np.float32
        cube = o[:, 0:2].copy()
        tcp = o[:, 4:6].copy()
        back0 = self.h + self.pht
        in_line = np.abs(tcp[:, 1] - cube[:, 1]) < f32(self.h)
        cx = np.where(in_line, np.maximum(cube[:, 0], tcp[:, 0] + f32(back0)), cube[:, 0])
        cube = np.stack([cx, cube[:, 1]], -1)
        tgt = np.zeros_like(cube)
        if self.edge_pass_extra is not None:
            is_edge = o[:, 11] > f32(0.5)
            tx_eff = np.where(is_edge, o[:, 12] + f32(self.edge_pass_extra), np.full_like(o[:, 12], f32(self.tx)))
            tgt[:, 0] = tx_eff + f32(self.overshoot)
        else:
            tgt[:, 0] = self.tx + self.overshoot
        d = tgt - cube
        dist = np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), f32(1e-6))
        u = d / dist
        n = np.stack([-u[:, 1], u[:, 0]], -1)
        back = self.h + self.pht
        rel = tcp - cube
        along = (rel * u).sum(-1)
        lat = (rel * n).sum(-1)
        engaged = (along < f32(-(back - 0.006))) & (along > f32(-(back + self.gap + 0.01))) & (np.abs(lat) < f32(self.lat_tol))
        lat_c = np.sign(lat) * np.maximum(np.abs(lat) - f32(self.lat_deadband), f32(0.0)) * f32(self.lat_gain)
        push_goal = tcp + u * f32(self.s) - n * lat_c[:, None]
        pre = cube - u * f32(back + self.gap)
        reach = self.h + self.pht + self.side_clear
        blocked = (along > f32(-(back - 0.004))) & (np.abs(lat) < f32(reach - 0.005))
        side = np.where(lat >= 0, f32(1.0), f32(-1.0))
        detour = cube + n * side[:, None] * f32(reach) - u * f32(back + self.gap)
        app_goal = np.where(blocked[:, None], cube + n * side[:, None] * f32(reach), pre)
        app_goal = np.where((along > f32(-(back - 0.004)))[:, None] & ~blocked[:, None], detour, app_goal)
        goal = np.where(engaged[:, None], push_goal, app_goal)
        a = (goal - tcp) / f32(self.s)
        nrm = np.linalg.norm(a, axis=-1, keepdims=True)
        a = np.where(nrm > 1.0, a / np.maximum(nrm, f32(1e-12)), a)
        self.fast = np.zeros_like(in_line)
        if self.fast_xmax is not None:
            x_slow = self.fast_xmax - self.fast_dx
            ax = np.minimum(a[:, 0], np.maximum((f32(x_slow) - tcp[:, 0]) / f32(self.s), f32(0.0)))
            a = np.stack([ax, a[:, 1]], -1)
            at_slow = (tcp[:, 0] >= f32(x_slow - 0.002)) & (tcp[:, 0] < f32(self.fast_xmax - 0.005)) & engaged & in_line
            self.fast = at_slow
            a_fast = np.stack([np.minimum((f32(self.fast_xmax) - tcp[:, 0]) / f32(self.s), f32(1.0)), np.zeros_like(ax)], -1)
            a = np.where(at_slow[:, None], a_fast, a)
            a = np.where((tcp[:, 0] >= f32(self.fast_xmax - 0.005))[:, None], np.zeros_like(a), a)
        elif self.pass_x is not None:
            if self.edge_pass_extra is not None:
                is_edge = o[:, 11] > f32(0.5)
                pass_x_eff = np.where(is_edge, o[:, 12] + f32(self.edge_pass_extra), np.full_like(o[:, 12], f32(self.pass_x)))
                x_max = pass_x_eff - f32(back0)
                ax = np.minimum(a[:, 0], np.maximum((x_max - tcp[:, 0]) / f32(self.s), f32(0.0)))
                a = np.stack([ax, a[:, 1]], -1)
                a = np.where((tcp[:, 0] >= x_max - f32(0.001))[:, None] & in_line[:, None], np.zeros_like(a), a)
            else:
                x_max = self.pass_x - back0
                ax = np.minimum(a[:, 0], np.maximum((f32(x_max) - tcp[:, 0]) / f32(self.s), f32(0.0)))
                a = np.stack([ax, a[:, 1]], -1)
                a = np.where((tcp[:, 0] >= f32(x_max - 0.001))[:, None] & in_line[:, None], np.zeros_like(a), a)
        a = a.astype(np.float32)
        return a[0] if single else a


def load_spec(policy_dir: str | os.PathLike) -> dict:
    with open(Path(policy_dir) / "push_policy_spec.json") as f:
        return json.load(f)


def check_spec(spec: dict, cfg: PushSegmentConfig, base_world_xyz=(-0.10, -0.35, 0.81)) -> list[str]:
    """Differences between the exported policy spec (Lab world frame) and this config (base frame)."""
    issues = []

    def cmp(name, a, b, tol=1e-6):
        a, b = np.asarray(a, float), np.asarray(b, float)
        if a.shape != b.shape or np.max(np.abs(a - b)) > tol:
            issues.append(f"{name}: spec {a.tolist()} != cfg {b.tolist()}")

    bw = np.asarray(base_world_xyz, float)
    ob, ac, tl, tm = spec.get("observation", {}), spec.get("action", {}), spec.get("tool", {}), spec.get("timing", {})
    sg = ac.get("safety_guard", {})
    spec_dim = int(ob.get("dim", 22))
    if spec_dim not in (22, 26):
        issues.append(f"observation.dim: unsupported spec dim {spec_dim} (expected 22 or 26)")
    exp_dim = spec_dim if cfg.obs_dim == "auto" else int(cfg.obs_dim)
    cmp("observation.dim", spec_dim, exp_dim)
    cmp("action.scale_m", ac.get("scale_m"), cfg.action_scale)
    cmp("tool.tool_pitch_deg", tl.get("tool_pitch_deg"), cfg.tool_pitch_deg)
    cmp("tool.tool_yaw_offset", tl.get("tool_yaw_offset_rad", 0.0), math.radians(cfg.tool_yaw_offset_deg))
    cmp("tool.tcp_offset_z", tl.get("tcp_offset_m", [0, 0, cfg.tcp_offset_z])[2], cfg.tcp_offset_z, 1e-5)
    cmp("tool.push_front_m", tl.get("push_front_m", cfg.push_front), cfg.push_front, 1e-5)
    scene_issues = []
    n0 = len(issues)
    cmp("tool.contact_tcp_z (base)", tl.get("contact_tcp_z_m", cfg.contact_z + bw[2]) - bw[2], cfg.contact_z, 1e-4)
    scene_issues += issues[n0:]
    cmp("timing.step_s", tm.get("step_s", cfg.step_time), cfg.step_time)
    cmp("timing.episode_steps", tm.get("episode_steps", cfg.max_steps), cfg.max_steps)
    if sg:
        cmp("guard.table_margin", sg.get("table_margin_m"), cfg.table_margin)
        n0 = len(issues)
        cmp("guard.table_xy_min (base)", np.asarray(sg.get("table_xy_min")) - bw[:2], cfg.table_xy_min, 1e-5)
        cmp("guard.table_xy_max (base)", np.asarray(sg.get("table_xy_max")) - bw[:2], cfg.table_xy_max, 1e-5)
        scene_issues += issues[n0:]
        cmp("guard.base_keepout", sg.get("base_keepout_radius_m"), cfg.base_keepout_radius)
        cmp("guard.max_reach", sg.get("max_reach_radius_m"), cfg.max_reach_radius)
        cmp("guard.stand_center (base)", np.asarray(sg.get("stand_center_xy")) - bw[:2], cfg.stand_center_xy, 1e-5)
        cmp("guard.stand_size", sg.get("stand_size_xy"), cfg.stand_size_xy)
        cmp("guard.stand_margin", sg.get("stand_keepout_margin_m"), cfg.stand_keepout_margin)
    if getattr(cfg, "measured_scene", False) and scene_issues:
        log.warning("measured scene differs from the training scene (allowed): %s", "; ".join(scene_issues))
        issues = [i for i in issues if i not in scene_issues]
    return issues


class PolicyController:
    """mode "rl": TorchScript policy_full.pt or pure-NumPy policy_weights.npz (obs -> executed action)."""

    def __init__(self, policy_dir: str | os.PathLike, cfg: PushSegmentConfig, use_numpy: bool | None = None):
        self.policy_dir = Path(policy_dir)
        cfg = sync_spec_defaults(cfg)
        self.spec = load_spec(self.policy_dir)
        self.obs_dim = int(self.spec.get("observation", {}).get("dim", 22))
        issues = check_spec(self.spec, cfg)
        if issues:
            msg = "policy spec / push_segment config mismatch:\n  " + "\n  ".join(issues)
            if cfg.strict_spec_check:
                raise ValueError(msg)
            log.warning(msg)
        comp = self.spec.get("policy_composition", {})
        self.residual_scale = float(comp.get("residual_scale", 0.0))
        self.obstacles_seen = bool(self.spec.get("observation", {}).get("obstacle_slots_seen_in_training", True))
        self.torch = None
        self.net = None
        self._weights = None
        self._scripted = None
        if use_numpy is not True:
            try:
                import torch

                f = self.policy_dir / "policy_full.pt"
                if not f.is_file():
                    raise FileNotFoundError(f"{f} missing (export with isaaclab_push/scripts/export_policy.py)")
                self.torch = torch
                self.net = torch.jit.load(str(f), map_location="cpu").eval()
            except ImportError:
                if use_numpy is False:
                    raise
        if self.net is None:
            npz = self.policy_dir / "policy_weights.npz"
            if not npz.is_file():
                raise FileNotFoundError(f"{npz} missing (export weights or install torch for policy_full.pt)")
            w = np.load(npz)
            self._weights = {k: np.asarray(w[k], dtype=np.float32) for k in w.files}
            sp = dict(cfg.scripted)
            ca = comp.get("scripted_push", {}).get("constructor_args")
            if ca:
                sp.update({k: v for k, v in ca.items() if k in sp})
            self._scripted = ScriptedPusherNP(action_scale=cfg.action_scale, cube_size=cfg.cube_size,
                                              pusher_half_thickness=cfg.push_front, **sp)

    def _forward_np(self, o2d: np.ndarray) -> np.ndarray:
        w = self._weights
        x = (o2d - w["net.obs_normalizer._mean"]) / (w["net.obs_normalizer._std"] + np.float32(1e-2))
        for idx in (0, 2, 4, 6):
            x = x @ w[f"net.mlp.{idx}.weight"].T + w[f"net.mlp.{idx}.bias"]
            if idx < 6:
                x = np.where(x > 0, x, np.exp(np.minimum(x, np.float32(0.0))) - np.float32(1.0))
        r = np.clip(x, -1.0, 1.0)
        if self.residual_scale > 0.0:
            return np.clip(self._scripted(o2d) + np.float32(self.residual_scale) * r, -1.0, 1.0).astype(np.float32)
        return r.astype(np.float32)

    def __call__(self, obs) -> np.ndarray:
        o = np.asarray(obs, dtype=np.float32)
        single = o.ndim == 1
        o2d = o.reshape(-1, self.obs_dim).copy()
        if self.net is not None:
            with self.torch.inference_mode():
                a = self.net(self.torch.from_numpy(o2d)).cpu().numpy()
            a = np.clip(a, -1.0, 1.0).astype(np.float32)
        else:
            a = self._forward_np(o2d)
        return a[0] if single else a


def make_controller(cfg: PushSegmentConfig):
    """Returns (controller, zero_obstacle_obs flag, description)."""
    cfg = sync_spec_defaults(cfg)
    if cfg.mode == "rl":
        if not cfg.policy_dir:
            raise ValueError("mode rl needs policy_dir")
        pc = PolicyController(cfg.policy_dir, cfg)
        z = (not pc.obstacles_seen) if cfg.zero_obstacle_obs == "auto" else bool(cfg.zero_obstacle_obs)
        return pc, z, f"rl:{cfg.policy_dir} residual={pc.residual_scale}"
    if cfg.mode == "scripted":
        defaults = PushSegmentConfig().scripted
        sp = dict(cfg.scripted)
        if cfg.policy_dir and (Path(cfg.policy_dir) / "push_policy_spec.json").is_file():
            # keep the exact constructor args the exported policy was trained with, unless explicitly overridden
            ca = load_spec(cfg.policy_dir).get("policy_composition", {}).get("scripted_push", {}).get("constructor_args")
            if ca:
                sp.update({k: v for k, v in ca.items() if k in sp and cfg.scripted.get(k) == defaults.get(k)})
        ctl = ScriptedPusherNP(action_scale=cfg.action_scale, cube_size=cfg.cube_size,
                               pusher_half_thickness=cfg.push_front, **sp)
        z = False if cfg.zero_obstacle_obs == "auto" else bool(cfg.zero_obstacle_obs)
        return ctl, z, "scripted"
    raise ValueError(f"unknown mode {cfg.mode!r} (scripted | rl)")


# ---------------------------------------------------------------------------------------------- guard
def safety_guard(goal_xy, cfg: PushSegmentConfig) -> tuple[np.ndarray, list[str]]:
    """push_env._guard in the base frame. Returns the limited goal and the list of active limits."""
    g = np.asarray(goal_xy, float).copy()
    g0 = g.copy()
    hits = []
    lo = np.asarray(cfg.table_xy_min, float) + cfg.table_margin
    hi = np.asarray(cfg.table_xy_max, float) - cfg.table_margin
    g = np.maximum(np.minimum(g, hi), lo)
    if np.linalg.norm(g - g0) > 1e-6:
        hits.append("table")
    base = np.asarray(cfg.base_xy, float)
    d = g - base
    r = max(float(np.linalg.norm(d)), 1e-6)
    if r < cfg.base_keepout_radius:
        g = base + d / r * cfg.base_keepout_radius
        hits.append("base_keepout")
    elif r > cfg.max_reach_radius:
        g = base + d / r * cfg.max_reach_radius
        hits.append("max_reach")
    sc = np.asarray(cfg.stand_center_xy, float)
    sh = np.asarray(cfg.stand_size_xy, float) * 0.5 + cfg.stand_keepout_margin
    if (np.abs(g - sc) < sh).all():
        g[1] = sc[1] + sh[1]
        hits.append("stand")
    if np.linalg.norm(g - g0) <= 1e-6:
        hits = []
    return g, hits


# ---------------------------------------------------------------------------------------------- segment
class PushSegment:
    """Stateful per-segment helper: start(scene) once, then step(scene, tcp_pose) per move."""

    def __init__(self, cfg: PushSegmentConfig | None = None, controller=None, mode: str | None = None):
        """mode: optional override of cfg.mode (e.g. "scripted" for intermediate legs; cfg is copied, not changed)."""
        base_cfg = cfg or PushSegmentConfig.from_yaml()
        if mode is not None and mode != base_cfg.mode:
            base_cfg = replace(base_cfg, mode=mode)
        self.cfg = sync_spec_defaults(base_cfg)
        self.resolved_obs_dim = resolve_obs_dim(self.cfg)
        if controller is None:
            self.controller, self.zero_obstacles, self.desc = make_controller(self.cfg)
        else:
            self.controller, self.desc = controller, "custom"
            self.zero_obstacles = bool(self.cfg.zero_obstacle_obs is True)
        self.frame: GateFrame | None = None
        self.max_steps: int | None = None
        self._kin_np = None
        self._last_q_ik = None

    # --- geometry
    @property
    def contact_z(self) -> float:
        return self.cfg.contact_z + self.cfg.dry_run_z_offset

    def tool_zyz(self) -> tuple[float, float, float]:
        return tool_zyz(self.frame.yaw + math.radians(self.cfg.tool_yaw_offset_deg), self.cfg.pitch_rad)

    def lowest_point_z(self, tcp_z: float) -> float:
        return tcp_z - self.cfg.lowest_drop

    def pose_at(self, xy, z: float | None = None) -> list[float]:
        A, B, C = self.tool_zyz()
        return [float(xy[0]), float(xy[1]), float(self.contact_z if z is None else z), A, B, C]

    def check_pose(self, pose, cur_xy=None, pushing: bool = True):
        """Hard checks; raises PushSafetyError."""
        z = pose[2]
        if self.lowest_point_z(z) < self.cfg.table_top_z + self.cfg.min_lowest_clearance - 1e-9:
            raise PushSafetyError(
                f"tool lowest point z {self.lowest_point_z(z):.4f} < table {self.cfg.table_top_z:.4f} + "
                f"{self.cfg.min_lowest_clearance}")
        if pushing and cur_xy is not None:
            step = float(np.linalg.norm(np.asarray(pose[:2]) - np.asarray(cur_xy)[:2]))
            if step > self.cfg.max_step + 1e-6:
                raise PushSafetyError(f"step {step:.4f} m > max_step {self.cfg.max_step}")
        g, hits = safety_guard(pose[:2], self.cfg)
        if hits and np.linalg.norm(g - np.asarray(pose[:2])) > 1e-6:
            raise PushSafetyError(f"pose outside the Safety Guard region ({hits})")

    # --- segment
    def start(self, target, gate, obstacles) -> dict:
        s = normalize_scene(target, gate, obstacles)
        g, t = s["gate"], s["target"]
        self.frame = make_gate_frame(g["pole1"], g["pole2"], t["xy"], g["at_table_edge"], self.cfg)
        self.scene0 = s
        self.prev_scene = None
        self.prev_action = np.zeros(2, np.float32)
        self.n = 0
        cg = self.frame.to_gate(t["xy"])
        self.cube_prev_x = float(cg[0])
        self.last_cube_y = float(cg[1])
        if self.frame.is_edge and float(cg[0]) >= 0.0 and abs(float(cg[1])) < self.cfg.cross_y_tol:
            self.crossed, self.cross_y = True, float(cg[1])
        else:
            self.crossed, self.cross_y = False, 0.0
        self._prev_cube_xy = t["xy"].copy()
        self._last_tcp_xy = None
        self._last_q_ik = None
        return s

    @property
    def obs_delay_steps(self) -> int:
        d = self.cfg.object_obs_delay_steps
        if isinstance(d, str):
            if d != "auto":
                raise ValueError(f"object_obs_delay_steps must be 'auto', 0 or 1, got {d!r}")
            return 1 if self.cfg.mode == "rl" else 0
        return int(d)

    def start_pose(self) -> list[float]:
        """Pre-push TCP pose: behind the cube along gate -x at the contact height (PushEnv reset pose)."""
        t = self.scene0["target"]
        back = (
            0.5 * self.cfg.cube_size
            + self.cfg.push_front
            + max(-0.005, float(self.cfg.tcp_push_offset_m))
            + float(self.cfg.start_back_extra)
        )
        cg = self.frame.to_gate(t["xy"])
        return self.pose_at(self.frame.to_base(cg - np.array([back, float(self.cfg.tcp_lat_offset_m)])))

    def _estimate_joints_rad(self, tcp_pose) -> np.ndarray:
        """Pure-NumPy IK fallback for 26D obs when the caller/robot does not supply live joint angles."""
        if self._kin_np is None:
            kin_mod = _load_by_path("_push_segment_kin_np", "adapters/sim/kinematics.py")
            lim = np.radians([360.0, 95.0, 135.0, 360.0, 135.0, 360.0])
            self._kin_np = kin_mod.E0509Kinematics(tcp_offset=(0.0, 0.0, self.cfg.tcp_offset_z), q_lo=-lim, q_hi=lim)
        p = np.asarray(tcp_pose, float)
        p_xyz = p[:3] if len(p) >= 3 else np.array([p[0], p[1], self.contact_z])
        R = zyz_to_rotation(p[3], p[4], p[5]) if len(p) >= 6 else tool_rotation(
            self.frame.yaw + math.radians(self.cfg.tool_yaw_offset_deg), self.cfg.pitch_rad
        )
        seed = self._last_q_ik
        if seed is None:
            seed = np.array([math.atan2(p_xyz[1], p_xyz[0]), 0.2, 1.57, 0.0, 0.8, 0.0], float)
        q, pe, re = self._kin_np.ik(p_xyz, R, seed, iters=60)
        if pe <= 2e-3 and re <= 2e-2:
            self._last_q_ik = q
        return q

    def observe(self, scene: dict, tcp_xy, joints_rad=None) -> np.ndarray:
        """Build the obs for the next decision from the latest scene (and the delayed one if configured)."""
        objs = self.prev_scene if (self.obs_delay_steps >= 1 and self.prev_scene is not None) else scene
        pts = [o["xy"] for o in objs["obstacles"] if o["visible"]]
        tcp_obs = np.asarray(tcp_xy, float)[:2]
        if self.cfg.tcp_push_offset_m or self.cfg.tcp_lat_offset_m:
            tcp_obs = tcp_obs + self.frame.vec_to_base([self.cfg.tcp_push_offset_m, self.cfg.tcp_lat_offset_m])
        if self.resolved_obs_dim >= 26 and joints_rad is None:
            joints_rad = self._estimate_joints_rad(tcp_xy)
        return build_obs(self.frame, objs["target"]["xy"], objs["target"]["yaw"], np.array(pts).reshape(-1, 2),
                         tcp_obs, self.prev_action, self.cfg, self.zero_obstacles, joints_rad=joints_rad)

    def step(self, scene, tcp_pose, joints_rad=None) -> dict:
        """One decision: obs -> executed action -> guarded TCP target pose (+ speed). Does not move the robot."""
        scene = _as_scene(scene)
        tcp = np.asarray(tcp_pose, float)
        if self.resolved_obs_dim >= 26 and joints_rad is None:
            joints_rad = self._estimate_joints_rad(tcp)
        obs = self.observe(scene, tcp[:2], joints_rad=joints_rad)
        a = np.clip(np.asarray(self.controller(obs), np.float32).reshape(2), -1.0, 1.0)
        d_g = a.astype(float) * self.cfg.action_scale
        nrm = float(np.linalg.norm(d_g))
        if nrm > self.cfg.action_scale:
            d_g = d_g / nrm * self.cfg.action_scale
        goal_raw = tcp[:2] + self.frame.vec_to_base(d_g)
        goal, hits = safety_guard(goal_raw, self.cfg)
        step = float(np.linalg.norm(goal - tcp[:2]))
        if step > self.cfg.max_step + 1e-9:  # the stand push-out can lengthen a step: shorten, then re-guard
            goal = tcp[:2] + (goal - tcp[:2]) * (self.cfg.max_step / step)
            goal, h2 = safety_guard(goal, self.cfg)
            hits = sorted(set(hits + h2 + ["max_step"]))
            step = float(np.linalg.norm(goal - tcp[:2]))
        pose = self.pose_at(goal)
        if abs(tcp[2] - self.contact_z) > self.cfg.z_tol:
            raise PushSafetyError(f"current TCP z {tcp[2]:.4f} is not at the contact height {self.contact_z:.4f}")
        self.check_pose(pose, tcp[:2])
        speed = min(step / self.cfg.step_time, self.cfg.max_push_speed)
        self.prev_action = a.astype(np.float32)
        self.prev_scene = scene
        self._last_tcp_xy = goal.copy()
        self.n += 1
        return {"step": self.n, "obs": obs, "action": a, "delta_gate": d_g, "goal_raw_xy": goal_raw, "pose": pose,
                "step_len": step, "speed": speed, "guard_hits": hits}

    def judge(self, scene) -> str | None:
        """Success / violation from a (fresh) re-observation after a move; None = continue (= push_env._events)."""
        c = self.cfg
        s = _as_scene(scene)
        t = s["target"]
        z_drop = t["z"] is not None and t["z"] < c.table_top_z - c.fall_drop_z
        edge_gone = (not t["visible"]) and (
            t["z"] is None or _near_table_edge(t["xy"], c) or (self.frame.is_edge and self.cube_prev_x >= -c.cube_size)
        )
        fallen = z_drop or edge_gone
        cg = self.frame.to_gate(t["xy"]) if t["visible"] else np.array([self.cube_prev_x, self.last_cube_y])
        if (not t["visible"]) and self.frame.is_edge and abs(self.last_cube_y) < c.cross_y_tol:
            kin_cx = float(self.frame.to_gate(t["xy"])[0])
            if self._last_tcp_xy is not None:
                tcp_gx, tcp_gy = self.frame.to_gate(self._last_tcp_xy)
                if abs(float(tcp_gy) - self.last_cube_y) < 0.5 * c.cube_size + 0.025:
                    kin_cx = max(kin_cx, float(tcp_gx) + c.tcp_push_offset_m + 0.5 * c.cube_size + c.push_front)
            if kin_cx > cg[0] and self.cube_prev_x >= -c.cube_size - 0.02:
                cg = np.array([kin_cx, self.last_cube_y])
        yaw_g = self.frame.yaw_to_gate(t["yaw"])
        cx, cy = float(cg[0]), float(cg[1])
        if self.cube_prev_x < 0 <= cx and not self.crossed:
            tt = min(max(-self.cube_prev_x / max(cx - self.cube_prev_x, 1e-6), 0.0), 1.0)
            self.cross_y = self.last_cube_y + tt * (cy - self.last_cube_y)
            self.crossed = True
        self.cube_prev_x, self.last_cube_y = cx, cy
        corners = np.asarray(gf.cube_bottom_corners_gate(cg, np.asarray(yaw_g), 0.5 * c.cube_size))
        edge_clear = float(c.edge_pass_extra_m) if self.frame.is_edge else 0.0
        through = bool((corners[:, 0] > edge_clear).all()) and self.crossed and abs(self.cross_y) < c.cross_y_tol
        success = (through and not fallen) or (fallen and self.crossed and abs(self.cross_y) < c.cross_y_tol
                                               and self.frame.is_edge)
        g0, g = self.scene0["gate"], s["gate"]
        ev = {k: False for k in VIOLATIONS}
        ev["goal_moved"] = max(np.linalg.norm(g["pole1"] - g0["pole1"]), np.linalg.norm(g["pole2"] - g0["pole2"])) \
            > c.goal_move_fail
        tilts = list(np.atleast_1d(g["tilt_deg"])) if g["tilt_deg"] is not None else []
        o0 = {o["id"]: o for o in self.scene0["obstacles"]}
        for o in s["obstacles"]:
            i0 = o0.get(o["id"])
            if i0 is None:
                continue
            if o["kind"] == "cube" and o["visible"] and np.linalg.norm(o["xy"] - i0["xy"]) > c.other_cube_move_fail:
                ev["other_cube"] = True
            if o["kind"] == "goal" and o["visible"] and np.linalg.norm(o["xy"] - i0["xy"]) > c.goal_move_fail:
                ev["goal_moved"] = True  # any goal (incl. the real gate's goals on virtual-gate legs)
            if o["kind"] == "goal" and o["visible"] and o["tilt_deg"] is not None:
                tilts.append(o["tilt_deg"])
            o_drop = (o["z"] is not None and o["z"] < c.table_top_z - c.fall_drop_z) or (
                not o["visible"] and i0.get("visible", True) and o["kind"] == "cube"
                and (o["z"] is None or _near_table_edge(o["xy"], c))
            )
            if o_drop:
                ev["drop"] = True
        ev["goal_tilt"] = any(float(v) > c.goal_tilt_fail_deg for v in tilts if v is not None)
        # other-colour gate crossing (obstacle goals with the same gate_id form a gate)
        pairs = {}
        for o in self.scene0["obstacles"]:
            if o["kind"] == "goal" and o["gate_id"] is not None:
                pairs.setdefault(o["gate_id"], []).append(o["xy"])
        if t["visible"]:
            for pp in pairs.values():
                if len(pp) == 2 and _segments_intersect(self._prev_cube_xy, t["xy"], pp[0], pp[1]):
                    ev["other_gate"] = True
            self._prev_cube_xy = t["xy"].copy()
        ev["flip"] = (not fallen) and t["tilt_deg"] is not None and float(t["tilt_deg"]) > c.cube_flip_deg
        success = success and not ev["goal_moved"] and not ev["goal_tilt"]
        ev["drop"] = ev["drop"] or (fallen and not success)
        for k in VIOLATIONS:
            if ev[k]:
                return k
        if success:
            return STATUS_SUCCESS
        near_gate = (-0.05 - 0.5 * c.cube_size) < cx < 0 and abs(cy) < 0.1
        if near_gate and float(gf.yaw_err_sym4(np.asarray(yaw_g))) > math.radians(c.yaw_truncate_deg):
            return STATUS_YAW_TRUNC
        if self.n >= (self.max_steps or c.max_steps):
            return STATUS_TIMEOUT
        return None


def _near_table_edge(xy, cfg: PushSegmentConfig, margin: float = 0.06) -> bool:
    lo = np.asarray(cfg.table_xy_min, float) + margin
    hi = np.asarray(cfg.table_xy_max, float) - margin
    p = np.asarray(xy, float)[:2]
    return bool(np.any(p < lo) or np.any(p > hi))


def _segments_intersect(a0, a1, b0, b1) -> bool:
    def cross(u, v):
        return u[0] * v[1] - u[1] * v[0]

    da, db = np.asarray(a1) - np.asarray(a0), np.asarray(b1) - np.asarray(b0)
    den = cross(da, db)
    if abs(den) <= 1e-9:
        return False
    t = cross(np.asarray(b0) - a0, db) / den
    u = cross(np.asarray(b0) - a0, da) / den
    return 0 <= t <= 1 and 0 <= u <= 1


# ---------------------------------------------------------------------------------------------- episode loop
@dataclass
class PushResult:
    status: str
    n_steps: int
    guard_steps: int
    steps: list = field(default_factory=list)
    message: str = ""

    @property
    def success(self) -> bool:
        return self.status == STATUS_SUCCESS


def _move(robot, pose, speed, timed: float | None = None) -> bool:
    if timed is not None and hasattr(robot, "move_to_timed"):
        return bool(robot.move_to_timed(pose, timed))
    return bool(robot.move_to(pose, speed))


def run_push(target, gate, obstacles, robot, observe_fn: Callable[[], dict], max_steps: int = 40,
             cfg: PushSegmentConfig | None = None, segment: PushSegment | None = None, approach: bool = True,
             retreat: bool = True, log_fn: Callable[[dict], None] | None = None) -> PushResult:
    """Run one push segment.

    robot: RobotInterface (get_pose() -> [x, y, z, A, B, C] base frame, move_to(pose, speed) -> bool; an optional
           move_to_timed(pose, seconds) is used for the 0.5 s timed linear move when present).
    observe_fn(): fresh scene {"target", "gate", "obstacles"} (normalize_scene format, base frame), called after
           every move completes.
    Stops on success, violation, yaw truncation, motion failure or timeout. Returns PushResult (per-step records:
    obs, action, pose, guard hits, status).
    """
    seg = segment or PushSegment(cfg)
    c = seg.cfg
    seg.max_steps = max_steps
    seg.start(target, gate, obstacles)
    records = []
    if approach:
        sp = seg.start_pose()
        seg.check_pose(sp, pushing=False)
        cur = robot.get_pose()
        up = c.contact_z + c.dry_run_z_offset + c.approach_dz
        z_up = max(up, cur[2])
        if c.approach_fast_speed > 0.0:
            v_fast = float(c.approach_fast_speed)
            z_soft = sp[2] + min(0.035, 0.5 * c.approach_dz)
            seq = []
            if abs(cur[2] - z_up) > 0.002:
                seq.append((seg.pose_at(cur[:2], z_up), v_fast))
            if float(np.linalg.norm(np.asarray(sp[:2]) - np.asarray(cur[:2]))) > 0.001:
                seq.append((seg.pose_at(sp[:2], z_up), v_fast))
            if z_up > z_soft + 0.005:
                seq.append((seg.pose_at(sp[:2], z_soft), v_fast))
            seq.append((sp, c.approach_speed))
            for p, v in seq:
                if not _move(robot, p, v):
                    return PushResult("motion_error", 0, 0, records, f"approach move failed: {p}")
        else:
            for p in (seg.pose_at(cur[:2], z_up), seg.pose_at(sp[:2], z_up), sp):
                if not _move(robot, p, c.approach_speed):
                    return PushResult("motion_error", 0, 0, records, f"approach move failed: {p}")
    scene = observe_fn()
    guard_steps = 0
    status, msg = None, ""
    while status is None:
        tcp = robot.get_pose()
        q_rad = robot.get_joints() if (seg.resolved_obs_dim >= 26 and hasattr(robot, "get_joints")) else None
        try:
            r = seg.step(scene, tcp, joints_rad=q_rad)
        except PushSafetyError as e:
            status, msg = "safety_stop", str(e)
            break
        guard_steps += bool(r["guard_hits"])
        ok = r["step_len"] < 1e-4 or _move(robot, r["pose"], r["speed"], c.step_time)
        if not ok:
            status, msg = "motion_error", f"move_to failed at step {r['step']}"
            break
        scene = observe_fn()
        status = seg.judge(scene)
        r["status"] = status
        records.append(r)
        if log_fn:
            log_fn(r)
    if retreat:
        cur = robot.get_pose()
        v_ret = float(c.approach_fast_speed) if c.approach_fast_speed > 0.0 else c.approach_speed
        _move(robot, seg.pose_at(cur[:2], cur[2] + c.approach_dz), v_ret)
    return PushResult(status, seg.n, guard_steps, records, msg)


# ---------------------------------------------------------------------------------------------- CLI
def _main():
    import argparse

    ap = argparse.ArgumentParser(description="push_segment: print the config / reference contact poses / FK")
    ap.add_argument("--cfg", default=str(DEFAULT_CFG_YAML))
    ap.add_argument("--fk", type=float, nargs=6, metavar="Jdeg", help="joint angles (deg): print TCP posx via the "
                    "Lab kinematics (compare with the pendant posx, TCP set to link_6 + 0.124831 z)")
    a = ap.parse_args()
    cfg = PushSegmentConfig.from_yaml(a.cfg)
    print(json.dumps({k: v for k, v in asdict(cfg).items()}, indent=1, default=str))
    print(f"contact TCP z (base) = {cfg.contact_z:.5f}  lowest point = {cfg.contact_z - cfg.lowest_drop:.5f}  "
          f"push_front = {cfg.push_front:.5f}")
    lay = _load_by_path("_push_segment_layout", "isaaclab_push/layout.py").LAYOUT
    b = np.asarray(lay.robot_base_pos)
    for gt in lay.gates:
        p1, p2 = np.asarray(gt["segment_xy"][0]) - b[:2], np.asarray(gt["segment_xy"][1]) - b[:2]
        o = 0.5 * (p1 + p2)
        n = np.asarray(gt["edge_side_normal_xy"], float)
        cube = o - 0.10 * n  # cube 10 cm in front of the gate (inner side)
        seg = PushSegment(cfg, controller=lambda obs: np.zeros(2, np.float32))
        seg.start({"xy": cube, "yaw": 0.0}, {"pole1": p1, "pole2": p2, "at_table_edge": gt.get("at_table_edge")}, [])
        print(f"{gt['id']}: gate yaw {math.degrees(seg.frame.yaw):7.2f} deg  start pose {np.round(seg.start_pose(), 4).tolist()}")
    if a.fk:
        try:
            import torch

            kin = _load_by_path("_push_segment_kin", "isaaclab_push/kinematics.py")
            k = kin.E0509Kinematics(device="cpu")
            q = torch.tensor([np.radians(a.fk)], dtype=torch.float32)
            p, R, _, _ = k.fk(q, torch.tensor([[0.0, 0.0, cfg.tcp_offset_z]]))
            p_xyz = p[0].numpy()
            R = R[0].double().numpy()
        except ImportError:
            kin = _load_by_path("_push_segment_kin_np", "adapters/sim/kinematics.py")
            k = kin.E0509Kinematics(tcp_offset=(0.0, 0.0, cfg.tcp_offset_z))
            p_xyz, R = k.fk(np.radians(a.fk))
        print("FK TCP (base) xyz m:", np.round(p_xyz, 5).tolist(), " ZYZ deg (Doosan):",
              np.round(_mat_to_zyz_any(R), 3).tolist())


def _mat_to_zyz_any(R):
    b = math.acos(max(-1.0, min(1.0, R[2, 2])))
    if math.sin(b) > 1e-6:
        return [math.degrees(math.atan2(R[1, 2], R[0, 2])), math.degrees(b), math.degrees(math.atan2(R[2, 1], -R[2, 0]))]
    c = math.atan2(R[1, 0], R[0, 0] if R[2, 2] > 0 else -R[0, 0])
    return [0.0, math.degrees(b), math.degrees(c)]


if __name__ == "__main__":
    _main()
