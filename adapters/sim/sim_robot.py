"""SimRobot: RobotInterface of the E0509 twin (Cartesian straight-line moves tracked by IK every physics step).

move_to(pose, speed): time-parameterised straight line (trapezoidal speed profile) from the current TCP pose to
`pose`, orientation by constant-axis interpolation (slerp) on the same time base. Every physics step:
  setpoint p(t), R(t) -> DLS IK seeded with the previous joint target -> joint position target
  + joint velocity feed-forward qd = J^+ [v; w]   (same scheme as isaaclab_push.push_env._ik_step)
The gripper joints are re-held at the measured closed values (pusher tool) on every command.

Pose = [x, y, z (m), A, B, C (deg, Doosan ZYZ)] in the ROBOT BASE frame; TCP = link_6 + (0, 0, 0.1248313).
"""

from __future__ import annotations

import math
import time

import numpy as np

from interfaces.robot import Pose, RobotInterface
from utils.rotations import mat_to_zyz, zyz_to_mat

from .kinematics import E0509Kinematics, rot_angle, rot_err_vec


def _exp_so3(v) -> np.ndarray:
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)


def trapezoid(T: float, f: float):
    """Normalised trapezoidal profile on [0, T] with accel fraction f (0 < f <= 0.5) -> fn(t) = (s, sdot)."""
    f = min(max(f, 1e-3), 0.5)
    ta = f * T
    vp = 1.0 / (T - ta)
    a = vp / ta

    def fn(t):
        t = min(max(t, 0.0), T)
        if t < ta:
            return 0.5 * a * t * t, a * t
        if t <= T - ta:
            return 0.5 * a * ta * ta + vp * (t - ta), vp
        r = T - t
        return 1.0 - 0.5 * a * r * r, a * r

    return fn


class SimRobot(RobotInterface):
    supports_ik = True

    def __init__(self, twin, cfg: dict | None = None):
        self.twin = twin
        self.cfg = cfg or twin.cfg
        self.mc = dict(self.cfg.get("motion", {}))
        pj = twin.layout["pusher"]
        self.tcp_offset = np.asarray(pj["tcp_link6"]["xyz"], float)
        self.lowest_link6 = np.asarray(pj["lowest_point_link6"], float)
        bb = pj["finger_bbox_link6"]
        lo, hi = np.asarray(bb["min"], float), np.asarray(bb["max"], float)
        self.finger_corners_link6 = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                                              for z in (lo[2], hi[2])])
        self.kin = E0509Kinematics(tuple(self.tcp_offset), twin.arm_lo, twin.arm_hi)
        self.home_q = twin.home_q.copy()
        self._q_cmd = twin.get_arm_q()
        self._stop_req = False
        self.connected = False
        self.moves: list[dict] = []
        self.last_move: dict = {}

    # ------------------------------------------------------------------------------------------- basics
    def connect(self) -> None:
        self._q_cmd = self.twin.get_arm_q()
        self.twin.set_arm_targets(self._q_cmd)
        self.connected = True

    def close(self) -> None:
        self.connected = False

    def get_joints(self) -> np.ndarray:
        return self.twin.get_arm_q()

    def get_pose(self) -> Pose:
        p, R = self.kin.fk(self.twin.get_arm_q())
        return [float(v) for v in p] + [float(v) for v in mat_to_zyz(R)]

    def get_tcp(self):
        """Measured TCP (p (3,), R (3,3)) base frame."""
        return self.kin.fk(self.twin.get_arm_q())

    def fk_check(self) -> dict:
        """FK(measured q) link_6 vs PhysX link_6 pose (consistency of the numpy kinematics with the scene)."""
        _, R6, p6, _, _ = self.kin.fk_all(self.twin.get_arm_q())
        R6 = R6  # fk_all returns R after joint_6 rotation
        pp, Rp = self.twin.link6_pose_base()
        return {"pos_err_m": float(np.linalg.norm(pp - p6)), "rot_err_deg": math.degrees(rot_angle(Rp, R6))}

    def tool_points(self, q=None) -> dict:
        """Tool outline (finger bbox corners), lowest point and TCP in the base frame (Safety/Rule hooks)."""
        q = self.twin.get_arm_q() if q is None else q
        tcp, R, p6, _, _ = self.kin.fk_all(q)
        corners = p6 + self.finger_corners_link6 @ R.T
        low = p6 + R @ self.lowest_link6
        return {"tcp": tcp, "R": R, "corners": corners, "lowest": low,
                "lowest_z": float(min(corners[:, 2].min(), low[2]))}

    def stop(self) -> None:
        """Request the running move to stop; the arm holds its current measured joints."""
        self._stop_req = True
        self._hold_current()

    def emergency_stop(self) -> None:
        self.stop()

    def _hold_current(self):
        q = self.twin.get_arm_q()
        self._q_cmd = q
        self.twin.set_arm_targets(q)

    # ------------------------------------------------------------------------------------------- IK
    def _seeds(self, seed):
        cur = self.twin.get_arm_q()
        seeds = [np.asarray(s, float) for s in (seed, self._q_cmd, cur, self.home_q) if s is not None]
        for base in (cur, self.home_q):
            for d6 in (math.pi, -math.pi):
                s = base.copy()
                s[5] += d6
                seeds.append(s)
        for j1 in np.radians([0.0, 45.0, 90.0, 135.0, -45.0, 180.0]):
            s = self.home_q.copy()
            s[0] = j1
            seeds.append(s)
        return seeds

    def solve_ik(self, pose: Pose, seed: np.ndarray | None = None) -> np.ndarray | None:
        p = np.asarray(pose[:3], float)
        R = zyz_to_mat(*pose[3:6])
        ref = np.asarray(seed if seed is not None else self.twin.get_arm_q(), float)
        best = None
        lam = float(self.mc.get("ik_lambda", 0.01))
        for s in self._seeds(seed):
            q, ep, er = self.kin.ik(p, R, s, iters=200, lam=lam)
            if ep < 1e-4 and er < 1e-3:
                d = float(np.max(np.abs(q - ref)))
                if best is None or d < best[0]:
                    best = (d, q)
                if d < 0.5:
                    break
        return None if best is None else best[1]

    # ------------------------------------------------------------------------------------------- motion
    def move_to_timed(self, pose: Pose, seconds: float) -> bool:
        """Straight line that lasts exactly `seconds` (push_segment 0.5 s step)."""
        return self.move_to(pose, None, duration=seconds)

    def move_to(self, pose: Pose, speed: float | None, duration: float | None = None) -> bool:
        tw, mc = self.twin, self.mc
        dt = tw.dt
        self._stop_req = False
        t_wall = time.perf_counter()
        q_start = self._q_cmd.copy()
        p0, R0 = self.kin.fk(q_start)
        p1 = np.asarray(pose[:3], float)
        R1 = zyz_to_mat(*pose[3:6])
        dp = p1 - p0
        L = float(np.linalg.norm(dp))
        rv = rot_err_vec(R0, R1)
        ang = float(np.linalg.norm(rv))
        vmax = float(mc.get("max_tcp_speed", 0.25))
        amax = float(mc.get("max_tcp_acc", 0.5))
        wmax = math.radians(float(mc.get("rot_speed_deg", 60.0)))
        rec = {"target": [float(v) for v in pose], "start_tcp": p0.tolist(), "len_m": L, "rot_deg": math.degrees(ang),
               "t_sim0": tw.sim_time}
        if self.solve_ik(pose, seed=q_start) is None:
            return self._finish(rec, False, "ik_unreachable", t_wall)
        if duration is not None and L / max(float(duration), dt) > vmax * 1.5:
            return self._finish(rec, False, f"timed move too fast ({L / float(duration):.3f} m/s)", t_wall)
        max_jstep = math.radians(float(mc.get("max_joint_step_deg", 10.0)))
        lam = float(mc.get("ik_lambda", 0.01))

        def timing(ang_c):
            if duration is not None:
                return max(float(duration), dt), 0.25
            v = max(min(float(speed) if speed else vmax, vmax), 1e-3)
            ta = v / amax
            T_lin = 2.0 * math.sqrt(L / amax) if L < v * ta else L / v + ta
            T_rot = abs(ang_c) / wmax * 1.5
            T = max(T_lin, T_rot, dt)
            return T, (min(ta / T, 0.5) if (T_lin >= T_rot and T_lin > 0) else 0.25)

        rec["mode"] = "timed" if duration is not None else "speed"
        if duration is None:
            rec["speed"] = max(min(float(speed) if speed else vmax, vmax), 1e-3)
        # kinematic pre-plan of the joint path (shortest rotation first, then the long way round if the short
        # one runs into a joint limit, e.g. joint_6 +-360 deg after several same-direction tool yaw turns)
        cands = [(rv, ang)]
        if ang > 1e-6:
            cands.append((rv / ang * (ang - 2.0 * math.pi), 2.0 * math.pi - ang))
        plan, why = None, ""
        for i, (rvc, angc) in enumerate(cands):
            T, f = timing(angc)
            n = max(1, int(math.ceil(T / dt - 1e-9)))
            T = n * dt
            plan, why = self._plan_line(q_start, p0, R0, dp, rvc, n, dt, trapezoid(T, f), lam, max_jstep)
            if plan is not None:
                rec["rot_way"], rec["T_s"] = ("short" if i == 0 else "long"), T
                break
        if plan is None:
            return self._finish(rec, False, f"ik_path_fail ({why})", t_wall)
        max_err, sq_err = 0.0, 0.0
        q_des = q_start
        for k, (q_des, qd, p) in enumerate(plan, start=1):
            if self._stop_req:
                self._hold_current()
                return self._finish(rec, False, "stopped", t_wall, max_err, sq_err, k)
            self._q_cmd = q_des
            tw.set_arm_targets(q_des, qd)
            tw.step(1)
            pm, _ = self.kin.fk(tw.get_arm_q())
            e = float(np.linalg.norm(pm - p))
            max_err = max(max_err, e)
            sq_err += e * e
            if self._stop_req:
                self._hold_current()
                return self._finish(rec, False, "stopped", t_wall, max_err, sq_err, k)
        # hold the final setpoint until within tolerance
        tw.set_arm_targets(q_des)
        pos_tol = float(mc.get("reach_pos_tol", 0.002))
        rot_tol = math.radians(float(mc.get("reach_rot_tol_deg", 1.0)))
        n_settle = int(round(float(mc.get("settle_timeout_s", 1.0)) / dt))
        ok, j = False, 0
        for j in range(n_settle + 1):
            pm, Rm = self.kin.fk(tw.get_arm_q())
            if np.linalg.norm(pm - p1) <= pos_tol and rot_angle(Rm, R1) <= rot_tol:
                ok = True
                break
            if self._stop_req:
                break
            tw.step(1)
        rec["settle_steps"] = j
        return self._finish(rec, ok, "" if ok else ("stopped" if self._stop_req else "reach_tolerance"), t_wall,
                            max_err, sq_err, n)

    def _plan_line(self, q_start, p0, R0, dp, rv, n, dt, prof, lam, max_jstep):
        """Joint targets + velocity feed-forward for every physics step of the line, or (None, reason)."""
        mc = self.mc
        it = int(mc.get("ik_iters_per_step", 3))
        ff = bool(mc.get("vel_feedforward", True))
        lo, hi = self.twin.arm_lo + 1e-4, self.twin.arm_hi - 1e-4
        q_des = q_start.copy()
        plan = []
        for k in range(1, n + 1):
            s, sd = prof(k * dt)
            p = p0 + s * dp
            R = _exp_so3(s * rv) @ R0
            q_new, ep, er = self.kin.ik(p, R, q_des, iters=it, lam=lam, max_dq=max_jstep)
            if ep > 2e-4 or er > 2e-3:
                q_new, ep, er = self.kin.ik(p, R, q_new, iters=100, lam=lam, max_dq=max_jstep)
            if ep > 1e-3 or er > 1e-2:
                return None, f"ik ep={ep:.4f} er={er:.4f} at step {k}/{n}"
            if np.any(q_new <= lo) or np.any(q_new >= hi):
                return None, f"joint limit at step {k}/{n}: {np.round(np.degrees(q_new), 1).tolist()}"
            if np.max(np.abs(q_new - q_des)) > max_jstep:
                return None, f"joint jump {math.degrees(np.max(np.abs(q_new - q_des))):.1f} deg at step {k}/{n}"
            qd = None
            if ff:
                J, _, _ = self.kin.jacobian(q_new)
                qd = self.kin.dls(J, np.concatenate([sd * dp, sd * rv]), lam)
            plan.append((q_new, qd, p))
            q_des = q_new
        return plan, ""

    def _finish(self, rec, ok, reason, t_wall, max_err=0.0, sq_err=0.0, k=0):
        pm, Rm = self.kin.fk(self.twin.get_arm_q())
        R1 = zyz_to_mat(*rec["target"][3:6])
        rec.update({"ok": bool(ok), "reason": reason, "steps": int(k), "track_max_mm": max_err * 1e3,
                    "track_rms_mm": math.sqrt(sq_err / max(k, 1)) * 1e3,
                    "final_pos_err_mm": float(np.linalg.norm(pm - np.asarray(rec["target"][:3]))) * 1e3,
                    "final_rot_err_deg": math.degrees(rot_angle(Rm, R1)), "t_sim1": self.twin.sim_time,
                    "wall_s": time.perf_counter() - t_wall})
        self.last_move = rec
        self.moves.append(rec)
        if self.mc.get("log_every_move", True) or not ok:
            self.twin.log(f"move_to {'OK ' if ok else 'FAIL'} {reason} L={rec['len_m'] * 1e3:.1f}mm "
                          f"rot={rec['rot_deg']:.1f}deg T={rec.get('T_s', 0):.2f}s track_max={rec['track_max_mm']:.3f}mm "
                          f"final={rec['final_pos_err_mm']:.3f}mm/{rec['final_rot_err_deg']:.3f}deg")
        return bool(ok)

    def move_joints(self, q_goal, duration: float | None = None, max_joint_speed_deg: float = 60.0) -> bool:
        """Joint-space move (movej semantics) with a quintic profile."""
        tw = self.twin
        q0 = self._q_cmd.copy()
        q1 = np.asarray(q_goal, float)
        dq = q1 - q0
        if duration is None:
            duration = max(0.5, 1.875 * float(np.max(np.abs(dq))) / math.radians(max_joint_speed_deg))
        n = max(1, int(math.ceil(duration / tw.dt)))
        self._stop_req = False
        for k in range(1, n + 1):
            if self._stop_req:
                return False
            s = k / n
            sp = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            sd = (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / (n * tw.dt)
            self._q_cmd = q0 + sp * dq
            tw.set_arm_targets(self._q_cmd, sd * dq)
            tw.step(1)
        tw.set_arm_targets(q1)
        for _ in range(int(1.0 / tw.dt)):
            if np.max(np.abs(tw.get_arm_q() - q1)) < 1e-3:
                break
            tw.step(1)
        err = float(np.max(np.abs(tw.get_arm_q() - q1)))
        self.twin.log(f"move_joints T={n * tw.dt:.2f}s final max joint err {math.degrees(err):.3f} deg")
        return err < math.radians(0.5)

    def move_home(self) -> bool:
        return self.move_joints(self.home_q)

    def teleport_home(self):
        """Reset helper (not a robot command): put the arm at home instantly."""
        self.twin.set_robot_joints(self.home_q)
        self._q_cmd = self.home_q.copy()
