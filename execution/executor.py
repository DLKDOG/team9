"""pick_and_place 실행 — Sim/Real 공통.

[개선 2] 이동 경로: 수직 상승 → transit_z에서 수평 이동 → 수직 하강
  pick : (현재 XY) transit_z로 수직 → pick 위 transit_z로 수평(yaw 회전 동시)
         → 열기 → 수직 하강 → 파지 → 수직 리프트(transit_z)
  place: place 위 transit_z로 수평 → 수직 하강(+release offset) → 개방 → 수직 상승
[개선 3] 실행 전 모든 경유점·보간점 IK 사전 검사(preflight)
  같은 웨이포인트 생성 함수를 실행과 사전 검사가 공유 → 검사한 경로 = 실행 경로

방향 규약: Pose = [x,y,z, A,B,C] (두산 ZYZ). 큐브 yaw는 A에 더한다.
"""
import logging
import time

import numpy as np

from interfaces.robot import RobotInterface
from interfaces.gripper import GripperInterface
from planning.clearance import normalize_grasp_yaw
from safety import guard
from utils.rotations import zyz_to_mat, mat_to_quat, quat_angle_deg

log = logging.getLogger(__name__)


class ExecutionError(Exception):
    def __init__(self, msg, phase="unknown"):
        super().__init__(msg)
        self.phase = phase


# 웨이포인트 항목: ("move", pose, speed, phase) | ("open",) | ("close",) | ("check", phase)
class Executor:
    """LEGACY pick-and-place executor — DISABLED in the v3.3 push stack (constructing it raises)."""

    def __init__(self, robot: RobotInterface, gripper: GripperInterface, cfg: dict):
        from safety.guard import ForbiddenActionError
        raise ForbiddenActionError("legacy pick-and-place path disabled (PRD v3.3 §9.1-9.2, §14 items 1-2); use push_main.py")
        self.robot, self.gripper, self.cfg = robot, gripper, cfg
        m = cfg["motion"]
        self.fast = guard.clamp_speed(m["max_tcp_speed"], cfg)
        self.slow = guard.clamp_speed(m.get("slow_speed", 0.05), cfg)
        self.rel = m["place_release_offset"]
        self.grasp_dz = m.get("grasp_z_offset", 0.0)
        self.max_retry = m.get("grasp_retry", 1)
        self._ori = cfg["home_pose"][3:]
        self.transit_z = m["min_transit_z"]

    # ------------------------------------------------------------ 웨이포인트 생성
    def _pose(self, xyz, yaw=0.0):
        a, b, c = self._ori
        return [float(xyz[0]), float(xyz[1]), float(xyz[2]), a + normalize_grasp_yaw(yaw), b, c]

    def pick_seq(self, cur: list, pos, yaw) -> list:
        T, g = self.transit_z, [pos[0], pos[1], pos[2] + self.grasp_dz]
        return [
            ("move", [cur[0], cur[1], T, *cur[3:]], self.fast, "rise"),
            ("move", self._pose([g[0], g[1], T], yaw), self.fast, "transit_pick"),
            ("open",),
            ("move", self._pose(g, yaw), self.slow, "descend_pick"),
            ("close",),
            ("check", "grasp"),
            ("move", self._pose([g[0], g[1], T], yaw), self.slow, "lift"),
            ("check", "lift"),
        ]

    def place_seq(self, pos, yaw) -> list:
        T, g = self.transit_z, [pos[0], pos[1], pos[2] + self.grasp_dz + self.rel]
        return [
            ("move", self._pose([g[0], g[1], T], yaw), self.fast, "transit_place"),
            ("move", self._pose(g, yaw), self.slow, "descend_place"),
            ("open",),
            ("move", self._pose([g[0], g[1], T], yaw), self.slow, "retreat"),
        ]

    @staticmethod
    def _end_pose(seq, start):
        moves = [it[1] for it in seq if it[0] == "move"]
        return moves[-1] if moves else start

    # ------------------------------------------------------------ [개선 3] preflight
    def preflight(self, seq, start_pose, seed=None):
        """seq의 모든 이동을 preflight_step 간격으로 IK 검사 + 관절 점프 검사.
        반환: 마지막 관절 해 (다음 구간 seed). 실패 시 ExecutionError(phase='preflight')."""
        if not getattr(self.robot, "supports_ik", False):
            return None
        step = self.cfg["ik"]["preflight_step"]
        q = seed if seed is not None else self.robot.get_joints()
        cur = list(start_pose)
        for it in seq:
            if it[0] != "move":
                continue
            tgt, phase = it[1], it[3]
            guard.check_segment(cur, tgt, self.cfg, phase)
            a, b = np.asarray(cur[:3]), np.asarray(tgt[:3])
            q0 = mat_to_quat(zyz_to_mat(*cur[3:])); q1 = mat_to_quat(zyz_to_mat(*tgt[3:]))
            rot = quat_angle_deg(q0, q1)
            n = max(int(np.ceil(max(np.linalg.norm(b - a) / step, rot / 5.0))), 1)
            prev_p, prev_t = a, 0.0
            for t in np.linspace(0, 1, n + 1)[1:]:
                p = a + (b - a) * t
                # 방향은 ZYZ 각을 선형보간 (A만 바뀌는 경우가 대부분)
                ori = [cur[3 + k] + (tgt[3 + k] - cur[3 + k]) * t for k in range(3)]
                qn = self.robot.solve_ik([*p, *ori], seed=q)
                if qn is None:
                    raise ExecutionError(f"도달 불가 [{phase}] @ {np.round(p, 4).tolist()}", "preflight")
                if q is not None:
                    ok, d, lim = guard.joint_jump_ok(q, qn, float(np.linalg.norm(p - prev_p)),
                                                     rot * (t - prev_t), self.cfg)
                    if not ok:
                        raise ExecutionError(f"IK 해 점프 [{phase}] {d:.1f}° > {lim:.1f}° "
                                             f"@ {np.round(p, 4).tolist()}", "preflight")
                q, prev_p, prev_t = qn, p, t
            cur = list(tgt)
        return q

    def preflight_plan(self, plan: dict) -> None:
        """계획 전체를 실행 순서대로 사전 검사 (실행 전 1회)."""
        self.transit_z = plan.get("transit_z", self.transit_z)
        cur, q = self.robot.get_pose(), None
        for s in plan["plan"]:
            seq = self.pick_seq(cur, s["pick_pos"], s.get("pick_yaw_deg", 0.0)) + \
                  self.place_seq(s["place_pos"], s.get("place_yaw_deg", 0.0))
            q = self.preflight(seq, cur, q)
            cur = self._end_pose(seq, cur)

    # ------------------------------------------------------------ 실행
    def _execute(self, seq):
        for it in seq:
            kind = it[0]
            if kind == "move":
                _, tgt, speed, phase = it
                cur = self.robot.get_pose()
                guard.check_segment(cur, tgt, self.cfg, phase)
                if not self.robot.move_to(tgt, guard.clamp_speed(speed, self.cfg)):
                    raise ExecutionError(f"이동 실패: {[round(v, 4) for v in tgt[:3]]}", phase)
            elif kind == "open":
                self.gripper.open()
            elif kind == "close":
                self.gripper.close()
            elif kind == "check":
                if not self.gripper.is_grasped():
                    msg = "파지 실패" if it[1] == "grasp" else "리프트 중 낙하"
                    raise ExecutionError(msg, it[1])

    def pick(self, pos, yaw):
        cur = self.robot.get_pose()
        seq = self.pick_seq(cur, pos, yaw)
        self.preflight(seq, cur)
        try:
            self._execute(seq)
        except ExecutionError as e:
            if e.phase == "grasp":                        # 빈손 복귀 후 재시도 가능 상태로
                self.gripper.open()
                p = self.robot.get_pose()
                self.robot.move_to([p[0], p[1], self.transit_z, *p[3:]], self.slow)
            raise

    def place(self, pos, yaw=0.0):
        cur = self.robot.get_pose()
        seq = self.place_seq(pos, yaw)
        self.preflight(seq, cur)
        self._execute(seq)

    def pick_and_place(self, step: dict) -> None:
        self.pick(step["pick_pos"], step.get("pick_yaw_deg", 0.0))
        self.place(step["place_pos"], step.get("place_yaw_deg", 0.0))

    def run(self, plan: dict, on_before_step=None, on_after_step=None) -> list[dict]:
        """on_before_step(step, attempt) -> step : 재인식으로 pick 좌표/yaw 갱신
        on_after_step(step) -> (ok, info)      : 놓은 뒤 결과 확인
        파지 실패(phase=grasp)만 max_retry 회 재시도, 나머지 실패는 즉시 중단.
        """
        self.transit_z = plan.get("transit_z", self.transit_z)
        results = []
        for step in plan["plan"]:
            t0 = time.time()
            rec = {"step": step["step"], "color": step["color"]}
            try:
                attempts = self._pick_with_retry(step, on_before_step, rec)
                step = rec.pop("_step")
                self.place(step["place_pos"], step.get("place_yaw_deg", 0.0))
                ok, info = on_after_step(step) if on_after_step else (True, {})
                rec.update(info)
                if not ok:
                    raise ExecutionError("적재 확인 실패", "verify")
                rec.update(ok=True, attempts=attempts)
            except (ExecutionError, guard.SafetyViolation) as e:
                phase = getattr(e, "phase", "safety")
                log.error("step %d 실패 [%s]: %s", step["step"], phase, e)
                rec.pop("_step", None)
                rec.update(ok=False, phase=phase, error=str(e))
            rec["sec"] = round(time.time() - t0, 2)
            results.append(rec)
            if not rec["ok"]:
                self.robot.stop()
                break
        try:
            self.robot.move_home()
        except Exception as e:                       # noqa: BLE001
            log.error("home 복귀 실패: %s", e)
        return results

    def _pick_with_retry(self, step, on_before_step, rec):
        for attempt in range(self.max_retry + 1):
            if on_before_step:
                step = on_before_step(step, attempt) or step
            log.info("step %d (%s) attempt %d", step["step"], step["color"], attempt)
            try:
                self.pick(step["pick_pos"], step.get("pick_yaw_deg", 0.0))
                rec["_step"] = step
                return attempt + 1
            except ExecutionError as e:
                if e.phase != "grasp" or attempt == self.max_retry:
                    raise
                log.warning("파지 실패 → 재인식 후 재시도")
        raise ExecutionError("unreachable", "grasp")
