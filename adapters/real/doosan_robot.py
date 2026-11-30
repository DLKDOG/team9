"""Doosan E0509 ROS 2 adapter using native dsr_msgs2 services (/{ns}/dsr_controller2/...).

Replaces the broken legacy DSR_ROBOT2 Python wrapper (which fails to import on ROS 2 Jazzy due to
missing SetSingularityHandlingForce and empty service prefix) with direct rclpy service clients.

Units:
  - dsr_controller2 services: mm, deg (Doosan intrinsic ZYZ Euler)
  - RobotInterface Pose:      m,  deg (Doosan intrinsic ZYZ Euler)
"""
from __future__ import annotations

import logging

import numpy as np

from interfaces.robot import Pose, RobotInterface

log = logging.getLogger(__name__)

DR_BASE = 0
DR_MV_MOD_ABS = 0
DR_QSTOP = 1
STOP_TYPE_QUICK = 1
ROBOT_MODE_MANUAL = 0
ROBOT_MODE_AUTONOMOUS = 1


def _to_mm(p) -> list[float]:
    return [float(p[0]) * 1000.0, float(p[1]) * 1000.0, float(p[2]) * 1000.0,
            float(p[3]), float(p[4]), float(p[5])]


def _to_m(p) -> list[float]:
    return [float(p[0]) / 1000.0, float(p[1]) / 1000.0, float(p[2]) / 1000.0,
            float(p[3]), float(p[4]), float(p[5])]


class DoosanRobot(RobotInterface):
    supports_ik = True

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.rc = cfg["robot"]
        self.node = None
        self.rclpy = None
        self._cli = {}
        self._acc_ratio = float(self.rc.get("acc_ratio", 2.0))

    # ------------------------------------------------------------ internal RPC
    def _call(self, key: str, req, timeout_sec: float = 30.0):
        cli = self._cli[key]
        if not cli.wait_for_service(timeout_sec=3.0):
            raise RuntimeError(f"Doosan ROS 2 service unavailable: {cli.srv_name}")
        fut = cli.call_async(req)
        self.rclpy.spin_until_future_complete(self.node, fut, timeout_sec=timeout_sec)
        if not fut.done():
            raise TimeoutError(f"Doosan ROS 2 service timed out ({timeout_sec}s): {cli.srv_name}")
        return fut.result()

    # ------------------------------------------------------------ connection & TCP
    def connect(self, autonomous: bool = True, ensure_tcp: bool = True):
        import rclpy
        from dsr_msgs2.srv import (
            ConfigCreateTcp,
            GetCurrentPosj,
            GetCurrentPosx,
            GetCurrentTcp,
            GetCurrentToolFlangePosx,
            GetRobotMode,
            GetRobotState,
            Ikin,
            MoveJoint,
            MoveLine,
            MoveStop,
            ServoOff,
            SetCurrentTcp,
            SetRobotMode,
        )

        self.rclpy = rclpy
        if not rclpy.ok():
            rclpy.init()
        ns = self.rc.get("namespace", "dsr01")
        self._S = {
            "ConfigCreateTcp": ConfigCreateTcp,
            "GetCurrentPosj": GetCurrentPosj,
            "GetCurrentPosx": GetCurrentPosx,
            "GetCurrentTcp": GetCurrentTcp,
            "GetCurrentToolFlangePosx": GetCurrentToolFlangePosx,
            "GetRobotMode": GetRobotMode,
            "GetRobotState": GetRobotState,
            "Ikin": Ikin,
            "MoveJoint": MoveJoint,
            "MoveLine": MoveLine,
            "MoveStop": MoveStop,
            "ServoOff": ServoOff,
            "SetCurrentTcp": SetCurrentTcp,
            "SetRobotMode": SetRobotMode,
        }
        self.node = rclpy.create_node("doosan_e0509_adapter")
        pfx = f"/{ns}/dsr_controller2"
        self._cli = {
            "posj": self.node.create_client(GetCurrentPosj, f"{pfx}/aux_control/get_current_posj"),
            "posx": self.node.create_client(GetCurrentPosx, f"{pfx}/aux_control/get_current_posx"),
            "flange": self.node.create_client(GetCurrentToolFlangePosx, f"{pfx}/aux_control/get_current_tool_flange_posx"),
            "state": self.node.create_client(GetRobotState, f"{pfx}/system/get_robot_state"),
            "get_mode": self.node.create_client(GetRobotMode, f"{pfx}/system/get_robot_mode"),
            "set_mode": self.node.create_client(SetRobotMode, f"{pfx}/system/set_robot_mode"),
            "add_tcp": self.node.create_client(ConfigCreateTcp, f"{pfx}/tcp/config_create_tcp"),
            "set_tcp": self.node.create_client(SetCurrentTcp, f"{pfx}/tcp/set_current_tcp"),
            "get_tcp": self.node.create_client(GetCurrentTcp, f"{pfx}/tcp/get_current_tcp"),
            "ikin": self.node.create_client(Ikin, f"{pfx}/motion/ikin"),
            "movel": self.node.create_client(MoveLine, f"{pfx}/motion/move_line"),
            "movej": self.node.create_client(MoveJoint, f"{pfx}/motion/move_joint"),
            "stop": self.node.create_client(MoveStop, f"{pfx}/motion/move_stop"),
            "servo_off": self.node.create_client(ServoOff, f"{pfx}/system/servo_off"),
        }
        if autonomous:
            self.set_robot_mode(ROBOT_MODE_AUTONOMOUS)
        if ensure_tcp:
            self.ensure_pusher_tcp()
        log.info(
            "Doosan connected: ns=%s model=%s state=%s mode=%s tcp='%s' pose=%s",
            ns,
            self.rc.get("model", "e0509"),
            self.get_robot_state(),
            self.get_robot_mode(),
            self.get_active_tcp(),
            np.round(self.get_pose(), 4).tolist(),
        )

    def get_robot_state(self) -> int:
        res = self._call("state", self._S["GetRobotState"].Request(), timeout_sec=3.0)
        return int(res.robot_state) if res and res.success else -1

    def get_robot_mode(self) -> int:
        res = self._call("get_mode", self._S["GetRobotMode"].Request(), timeout_sec=3.0)
        return int(res.robot_mode) if res and res.success else -1

    def set_robot_mode(self, mode: int) -> bool:
        req = self._S["SetRobotMode"].Request()
        req.robot_mode = int(mode)
        res = self._call("set_mode", req, timeout_sec=5.0)
        return bool(res and res.success)

    def get_active_tcp(self) -> str:
        res = self._call("get_tcp", self._S["GetCurrentTcp"].Request(), timeout_sec=3.0)
        return str(res.info) if res and res.success else ""

    def ensure_pusher_tcp(self) -> str:
        """Register and activate the closed-gripper pusher TCP on the controller (no teach pendant required)."""
        tcp_name = self.rc.get("tcp_name", "pusher_tcp")
        tz_m = float(self.cfg.get("pusher", {}).get("tcp_offset_z", 0.124831))
        tcp_mm = [0.0, 0.0, round(tz_m * 1000.0, 3), 0.0, 0.0, 0.0]
        cur = self.get_active_tcp()
        if cur != tcp_name:
            req_add = self._S["ConfigCreateTcp"].Request()
            req_add.name = tcp_name
            req_add.pos = tcp_mm
            self._call("add_tcp", req_add, timeout_sec=5.0)

            req_set = self._S["SetCurrentTcp"].Request()
            req_set.name = tcp_name
            self._call("set_tcp", req_set, timeout_sec=5.0)
            cur = self.get_active_tcp()
            if cur != tcp_name:
                # Doosan firmware requires MANUAL mode (0) to register/switch TCP
                prev = self.get_robot_mode()
                alt = ROBOT_MODE_MANUAL if prev == ROBOT_MODE_AUTONOMOUS else ROBOT_MODE_AUTONOMOUS
                self.set_robot_mode(alt)
                self._call("add_tcp", req_add, timeout_sec=5.0)
                self._call("set_tcp", req_set, timeout_sec=5.0)
                cur = self.get_active_tcp()
                if prev in (ROBOT_MODE_MANUAL, ROBOT_MODE_AUTONOMOUS):
                    self.set_robot_mode(prev)
            if cur != tcp_name:
                raise RuntimeError(f"Failed to activate Doosan TCP '{tcp_name}' (active='{cur}')")
        log.info("Doosan active TCP confirmed: '%s' (%s mm)", cur, tcp_mm)
        return cur

    # ------------------------------------------------------------ state
    def get_pose_with_sol(self) -> tuple[Pose, int]:
        from utils.rotations import mat_to_zyz, zyz_to_mat
        req = self._S["GetCurrentPosx"].Request()
        req.ref = DR_BASE
        res = self._call("posx", req, timeout_sec=3.0)
        if not res or not res.success or not res.task_pos_info:
            raise RuntimeError("get_current_posx failed")
        data = list(res.task_pos_info[0].data)
        sol = int(data[6]) if len(data) >= 7 else 0
        p = _to_m(data[:6])
        p[3:6] = mat_to_zyz(zyz_to_mat(*p[3:6]))
        return p, sol

    def get_pose(self) -> Pose:
        pose, _ = self.get_pose_with_sol()
        return pose

    def get_flange_pose(self) -> Pose:
        req = self._S["GetCurrentToolFlangePosx"].Request()
        req.ref = DR_BASE
        res = self._call("flange", req, timeout_sec=3.0)
        if not res or not res.success:
            raise RuntimeError("get_current_tool_flange_posx failed")
        return _to_m(list(res.pos)[:6])

    def get_joints_deg(self) -> list[float]:
        res = self._call("posj", self._S["GetCurrentPosj"].Request(), timeout_sec=3.0)
        if not res or not res.success:
            raise RuntimeError("get_current_posj failed")
        return [float(x) for x in res.pos]

    def get_joints(self):
        return np.radians(np.asarray(self.get_joints_deg(), dtype=float))

    # ------------------------------------------------------------ IK
    def solve_ik(self, pose: Pose, seed=None):
        try:
            _, sol = self.get_pose_with_sol()
            req = self._S["Ikin"].Request()
            req.pos = _to_mm(pose)
            req.sol_space = int(sol)
            req.ref = DR_BASE
            res = self._call("ikin", req, timeout_sec=3.0)
        except Exception as e:  # noqa: BLE001
            log.debug("ikin failed %s: %s", pose, e)
            return None
        if not res or not res.success:
            return None
        return np.radians(np.asarray(list(res.conv_posj)[:6], dtype=float))

    # ------------------------------------------------------------ motion
    def move_to(self, pose: Pose, speed: float) -> bool:
        v = min(float(speed), float(self.cfg["motion"]["max_tcp_speed"])) * 1000.0 * float(self.rc.get("vel_scale", 1.0))
        v = max(v, 1.0)
        a = v * self._acc_ratio
        rot_v = float(self.rc.get("rot_vel", 30.0)) * float(self.rc.get("vel_scale", 1.0))
        rot_v = max(rot_v, 5.0)
        req = self._S["MoveLine"].Request()
        req.pos = _to_mm(pose)
        req.vel = [v, rot_v]
        req.acc = [a, rot_v * 2.0]
        req.time = 0.0
        req.radius = 0.0
        req.ref = DR_BASE
        req.mode = DR_MV_MOD_ABS
        req.blend_type = 0
        req.sync_type = 0
        try:
            res = self._call("movel", req, timeout_sec=60.0)
        except Exception as e:  # noqa: BLE001
            log.error("movel exception: %s", e)
            return False
        if not res or not res.success:
            log.error("movel failed target=%s", pose)
            return False
        err = sum((x - y) ** 2 for x, y in zip(self.get_pose()[:3], pose[:3])) ** 0.5
        if err > self.rc.get("reach_tol", 0.002):
            log.warning("reach error %.1f mm", err * 1000.0)
        return True

    def move_home(self) -> bool:
        if "home_joints" in self.rc:
            req = self._S["MoveJoint"].Request()
            req.pos = [float(x) for x in self.rc["home_joints"]]
            req.vel = 20.0 * float(self.rc.get("vel_scale", 1.0))
            req.acc = 40.0 * float(self.rc.get("vel_scale", 1.0))
            req.time = 0.0
            req.radius = 0.0
            req.mode = DR_MV_MOD_ABS
            req.blend_type = 0
            req.sync_type = 0
            res = self._call("movej", req, timeout_sec=60.0)
            return bool(res and res.success)
        return self.move_to(self.cfg["home_pose"], self.cfg["motion"]["max_tcp_speed"])

    # ------------------------------------------------------------ stop
    def stop(self):
        if self.node is None:
            return
        try:
            req = self._S["MoveStop"].Request()
            req.stop_mode = DR_QSTOP
            self._call("stop", req, timeout_sec=2.0)
            log.warning("Robot Quick Stop")
        except Exception as e:  # noqa: BLE001
            log.error("stop failed: %s", e)

    def emergency_stop(self):
        self.stop()
        self.servo_off()
        log.critical("Emergency stop: servo OFF")

    def servo_off(self):
        if self.node is None:
            return
        try:
            req = self._S["ServoOff"].Request()
            req.stop_type = STOP_TYPE_QUICK
            self._call("servo_off", req, timeout_sec=2.0)
        except Exception as e:  # noqa: BLE001
            log.error("servo_off failed: %s", e)

    def close(self):
        if self.node is not None:
            self.node.destroy_node()
            self.node = None
