"""SimTwin: headless Isaac Sim 6.2 digital twin core (app, stage, physics stepping, prim views).

One SimTwin per process. It owns the Kit app, the opened scene (assets/scene_e0509_table_1112_v2.usd) and the
physics tensor views; SimRobot / SimWorld / SimCamera / SimPusherTool are thin adapters on top of it.

Isaac Sim 6.2 APIs only (verified in ~/IsaacSim/source):
  isaacsim.SimulationApp, isaacsim.core.experimental.prims.{Articulation, RigidPrim},
  isaacsim.core.simulation_manager.SimulationManager (manual stepping, timeline NOT played).
No omni.isaac.* / Lula / World (they do not exist in 6.2).

Frames: everything public is in the ROBOT BASE frame (base = world - base_pose_world.xyz, identity rotation),
except helpers explicitly named *_world.
"""

from __future__ import annotations

import math
import os
import time
from typing import Callable

import numpy as np
import yaml

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
DEFAULT_CFG = os.path.join(PROJECT_ROOT, "config", "sim_twin.yaml")

COLORS = ("red", "blue", "yellow")
CUBE_IDS = [f"{c}_cube_{i}" for c in COLORS for i in (1, 2)]
GOAL_IDS = [f"{c}_goal_{i}" for c in COLORS for i in (1, 2)]
ARM_JOINTS = [f"joint_{i}" for i in range(1, 7)]
GRIPPER_JOINTS = ["rh_p12_rn", "rh_l1", "rh_r2", "rh_l2"]
ROBOT_PATH = "/World/e0509"
OTHER_ROBOT_LINKS = ["link_1", "link_2", "link_3", "link_4"]


def _abs(p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(PROJECT_ROOT, p)


def load_sim_twin_cfg(path: str | None = None, overrides: dict | None = None) -> dict:
    """config/sim_twin.yaml -> dict (the `sim_twin` block). `overrides` are deep-merged on top."""
    with open(path or DEFAULT_CFG, encoding="utf-8") as f:
        d = yaml.safe_load(f) or {}
    cfg = d.get("sim_twin", d)
    if overrides:
        _deep_merge(cfg, overrides)
    return cfg


def _deep_merge(a: dict, b: dict) -> dict:
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _deep_merge(a[k], v)
        else:
            a[k] = v
    return a


def quat_wxyz_to_mat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def yaw_quat_wxyz(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def tilt_deg_of(R: np.ndarray) -> float:
    return math.degrees(math.acos(float(np.clip(R[2, 2], -1.0, 1.0))))


def yaw_of(R: np.ndarray) -> float:
    """Yaw of the body local +X projected on the XY plane (cube_yaw convention of the layout)."""
    return math.atan2(R[1, 0], R[0, 0])


class SimTwin:
    """Headless app + scene + physics. Create BEFORE importing any omni/pxr module."""

    def __init__(self, cfg: dict | str | None = None, overrides: dict | None = None, app=None, log_fn=None):
        self.cfg = cfg if isinstance(cfg, dict) else load_sim_twin_cfg(cfg, overrides)
        self._log_fn = log_fn
        self.layout = yaml.safe_load(open(_abs(self.cfg["layout_yaml"]), encoding="utf-8"))
        self.base_xyz = np.asarray(self.layout["robot"]["base_pose_world"]["xyz"], float)
        bq = self.layout["robot"]["base_pose_world"]["quat_wxyz"]
        if abs(abs(bq[0]) - 1.0) > 1e-6:
            raise ValueError("robot base rotation is not identity")
        self.table_top_z_world = float(self.layout["table"]["top_z"])
        self.gripper_closed = {k: float(v) for k, v in self.layout["robot"]["gripper_closed_positions_rad"].items()}
        self.dt = float(self.cfg.get("physics_dt", 1.0 / 60.0))
        self.n_steps = 0
        self._step_cbs: list[Callable] = []
        self.wall_step_s = 0.0

        t0 = time.time()
        self.headless = bool(self.cfg.get("headless", True))
        if app is None:
            from isaacsim import SimulationApp

            app = SimulationApp({"headless": self.headless})
        self.app = app
        self._enable_ext("isaacsim.core.experimental.prims")
        self._enable_ext("isaacsim.core.simulation_manager")
        self.stage = self._open_stage(_abs(self.cfg["scene_usd"]))
        self.log(f"stage opened in {time.time() - t0:.1f}s: {self.cfg['scene_usd']}")
        self._build_views()
        self.log(f"SimTwin ready ({time.time() - t0:.1f}s): dt={self.dt:.5f} device={self.device} "
                 f"dofs={self.dof_names}")

    # ------------------------------------------------------------------------------------------- setup
    def log(self, msg: str):
        line = f"[sim_twin {time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        if self._log_fn:
            self._log_fn(line)

    def _enable_ext(self, name: str):
        import omni.kit.app

        mgr = omni.kit.app.get_app().get_extension_manager()
        if not mgr.is_extension_enabled(name):
            mgr.set_extension_enabled_immediate(name, True)

    def _open_stage(self, path: str, settle_updates: int = 20, max_updates: int = 3000):
        import omni.usd

        ctx = omni.usd.get_context()
        if not ctx.open_stage(path):
            raise RuntimeError(f"open_stage failed: {path}")
        for n in range(max_updates):
            self.app.update()
            if n >= settle_updates and ctx.get_stage_loading_status()[2] == 0:
                break
        return ctx.get_stage()

    def _build_views(self):
        from isaacsim.core.experimental.prims import Articulation, RigidPrim
        from isaacsim.core.simulation_manager import SimulationManager

        self.SM = SimulationManager
        rc = self.cfg.get("robot", {})
        cc = self.cfg.get("contacts", {})
        self.robot = Articulation(ROBOT_PATH)
        # contact sensors = cubes + goals (rows); filters = cubes + goals + pusher links + other arm links (cols)
        self.body_ids = CUBE_IDS + GOAL_IDS
        self.pusher_links = list(cc.get("pusher_links", ["rh_p12_rn_base", "rh_p12_rn_l1", "rh_p12_rn_l2",
                                                         "rh_p12_rn_r1", "rh_p12_rn_r2", "link_6", "link_5"]))
        self.filter_ids = self.body_ids + [f"pusher:{n}" for n in self.pusher_links] + \
            [f"robot:{n}" for n in OTHER_ROBOT_LINKS]
        filter_paths = [f"/World/{n}" for n in self.body_ids] + \
            [f"{ROBOT_PATH}/{n}" for n in self.pusher_links + OTHER_ROBOT_LINKS]
        assert len(filter_paths) != len(self.body_ids)  # equal lengths are read as one filter per prim
        self.bodies = RigidPrim([f"/World/{n}" for n in self.body_ids], contact_filter_paths=filter_paths,
                                max_contact_count=int(cc.get("max_contact_count", 512)))
        self.bodies.set_enabled_contact_tracking(True)
        self.link6 = RigidPrim([f"{ROBOT_PATH}/link_6"])
        if rc.get("disable_gravity", True):
            self.robot.set_link_enabled_gravities(False)
        self.robot.set_solver_iteration_counts(int(rc.get("solver_position_iterations", 16)),
                                               int(rc.get("solver_velocity_iterations", 1)))
        SimulationManager.set_physics_dt(self.dt)
        SimulationManager.initialize_physics()
        self.device = str(SimulationManager.get_physics_sim_device())
        self.dof_names = list(self.robot.dof_names)
        self.arm_idx = np.array([self.dof_names.index(j) for j in ARM_JOINTS])
        self.grip_idx = np.array([self.dof_names.index(j) for j in GRIPPER_JOINTS])
        self.grip_closed_vec = np.array([self.gripper_closed[j] for j in GRIPPER_JOINTS])
        lo, hi = [x.numpy().reshape(-1) for x in self.robot.get_dof_limits()]
        self.arm_lo, self.arm_hi = lo[self.arm_idx], hi[self.arm_idx]
        self._set_gains(rc)
        home = np.radians(np.asarray(rc.get("home_joints_deg", [77.5, 23.9, 100.0, 0.0, 56.1, -102.5]), float))
        self.home_q = home
        self.set_robot_joints(home)

    def _set_gains(self, rc: dict):
        k, d = [x.numpy().reshape(-1).copy() for x in self.robot.get_dof_gains()]
        changed = False
        for key_k, key_d, idx in (("arm_stiffness", "arm_damping", self.arm_idx),
                                  ("gripper_stiffness", "gripper_damping", self.grip_idx)):
            if rc.get(key_k) is not None:
                k[idx] = rc[key_k]
                changed = True
            if rc.get(key_d) is not None:
                d[idx] = rc[key_d]
                changed = True
        if changed:
            self.robot.set_dof_gains(k.reshape(1, -1), d.reshape(1, -1))
        self.gains = {"stiffness": k.tolist(), "damping": d.tolist(), "drive_types": self.robot.get_dof_drive_types()}

    # ------------------------------------------------------------------------------------------- frames
    def world_to_base(self, p) -> np.ndarray:
        return np.asarray(p, float) - self.base_xyz[: len(p)]

    def base_to_world(self, p) -> np.ndarray:
        return np.asarray(p, float) + self.base_xyz[: len(p)]

    @property
    def table_top_z(self) -> float:
        """Table top z in the base frame."""
        return self.table_top_z_world - self.base_xyz[2]

    @property
    def sim_time(self) -> float:
        return self.n_steps * self.dt

    # ------------------------------------------------------------------------------------------- robot state
    def full_q(self, arm_q) -> np.ndarray:
        q = np.zeros(len(self.dof_names))
        q[self.arm_idx] = arm_q
        q[self.grip_idx] = self.grip_closed_vec
        return q

    def set_robot_joints(self, arm_q):
        """Teleport the arm (gripper at the closed values) and hold it there."""
        q = self.full_q(arm_q).reshape(1, -1)
        self.robot.set_dof_positions(q)
        self.robot.set_dof_velocities(np.zeros_like(q))
        self.robot.set_dof_position_targets(q)
        self.robot.set_dof_velocity_targets(np.zeros_like(q))

    def set_arm_targets(self, arm_q, arm_qd=None):
        """Arm position (+ velocity feed-forward) targets; gripper targets are always re-held closed."""
        q = self.full_q(arm_q).reshape(1, -1)
        qd = np.zeros_like(q)
        if arm_qd is not None:
            qd[0, self.arm_idx] = arm_qd
        self.robot.set_dof_position_targets(q)
        self.robot.set_dof_velocity_targets(qd)

    def get_dof_positions(self) -> np.ndarray:
        return self.robot.get_dof_positions().numpy().reshape(-1)

    def get_arm_q(self) -> np.ndarray:
        return self.get_dof_positions()[self.arm_idx]

    def get_gripper_q(self) -> dict:
        q = self.get_dof_positions()
        return {j: float(q[i]) for j, i in zip(GRIPPER_JOINTS, self.grip_idx)}

    def link6_pose_base(self):
        p, q = self.link6.get_world_poses()
        return self.world_to_base(p.numpy().reshape(3)), quat_wxyz_to_mat(q.numpy().reshape(4))

    # ------------------------------------------------------------------------------------------- bodies
    def body_poses_world(self):
        p, q = self.bodies.get_world_poses()
        return p.numpy().reshape(-1, 3), q.numpy().reshape(-1, 4)

    def set_body_poses_world(self, ids, pos, quat):
        idx = np.array([self.body_ids.index(i) for i in ids])
        self.bodies.set_world_poses(np.asarray(pos, float).reshape(-1, 3), np.asarray(quat, float).reshape(-1, 4),
                                    indices=idx)
        z = np.zeros((len(idx), 3))
        self.bodies.set_velocities(z, z, indices=idx)

    def contact_force_matrix(self) -> np.ndarray:
        """(n_bodies, n_filters, 3) contact forces [N] of the last physics step."""
        return self.bodies.get_contact_force_matrix(dt=self.dt).numpy()

    def contact_force_data(self):
        f, pts, nrm, dist, cnt, start = self.bodies.get_contact_force_data(dt=self.dt)
        return (f.numpy().reshape(-1), pts.numpy().reshape(-1, 3), cnt.numpy(), start.numpy())

    # ------------------------------------------------------------------------------------------- stepping
    def add_step_callback(self, fn: Callable) -> Callable:
        """fn(twin) is called after every physics step (contact accumulation, monitors, recorders)."""
        self._step_cbs.append(fn)
        return fn

    def remove_step_callback(self, fn: Callable):
        if fn in self._step_cbs:
            self._step_cbs.remove(fn)

    def step(self, n: int = 1):
        for _ in range(int(n)):
            t0 = time.perf_counter()
            self.SM.step(steps=1)
            self.wall_step_s += time.perf_counter() - t0
            self.n_steps += 1
            if not getattr(self, "headless", True) and self.n_steps % 2 == 0:
                self.app.update()
            for cb in list(self._step_cbs):
                cb(self)

    def settle(self, seconds: float):
        self.step(int(round(seconds / self.dt)))

    def render(self, n: int = 1):
        """Kit app updates (renderer); the timeline is not played so physics does not advance."""
        for _ in range(int(n)):
            self.app.update()

    def close(self):
        try:
            self.app.close()
        except Exception as e:  # noqa: BLE001
            print(f"[sim_twin] app.close: {e}")
