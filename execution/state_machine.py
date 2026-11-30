"""Push state machine (PRD §5): Command mode (confirmation per command) and Run mode (one confirmation per run).

Cube-level loop (shared): Plan -> transit at z_safe -> push leg via execution.push_segment.run_push (approach =
vertical descent, retreat=False) -> back-off + rise to z_safe -> re-observe -> Rule Monitor verdict -> status
update -> replan (after every leg). Retry only for `pending` cubes; R1/R2/R3/O1 results are final; R2-1 or a
safety violation terminates the run.
"""
from __future__ import annotations

import copy
import dataclasses
import itertools
import math
import time

import numpy as np

from interfaces.world_state import WorldState, validate_world_state
from language.gateway import InputGateway
from language.task_intent import resolve_intent
from monitor.rule_monitor import RuleMonitor, SegmentAbort, SegmentVerdict
from planning.push_planner import PushPlanner, push_scene
from safety.guard import PushGuard, SafetyViolation, ForbiddenActionError
from execution.guarded_robot import GuardedRobot
from execution.run_log import RunLogger, env_info

try:
    from execution.push_segment import PushSegment, PushSegmentConfig, run_push as _run_push, sync_spec_defaults
except Exception:  # pragma: no cover - module owned by lab-push-env
    PushSegment = PushSegmentConfig = _run_push = sync_spec_defaults = None

FINAL_STATUSES = ("passed", "failed", "fallen")
_ids = itertools.count(1)


def _now_id(prefix):
    return f"{prefix}-{time.strftime('%H%M%S')}-{next(_ids):03d}"


@dataclasses.dataclass
class CubeOutcome:
    cube_id: str
    status: str
    reason: str = ""
    legs: int = 0
    attempts: int = 0
    t_done_s: float | None = None

    def to_json(self):
        return dataclasses.asdict(self)


class PushStateMachine:
    def __init__(self, cfg: dict, robot, world_provider, *, mode: str = "sim", gt_hooks=None, pusher_tool=None,
                 confirm_fn=None, push_fn=None, seg_cfg=None, dry_run_offset: float = 0.0, controller: str | None = None,
                 log_root: str | None = "logs/push_runs", echo=None, cosmos=None, world_source: str = "gt"):
        self.cfg = cfg or {}
        self.mode = mode
        self.world = world_provider
        self.gt_hooks = gt_hooks
        self.pusher_tool = pusher_tool
        self.confirm_fn = confirm_fn or (lambda text, plan: False)
        self.push_fn = push_fn or _run_push
        self.echo = echo
        self.world_source = world_source
        self.log_root = log_root
        self.guard = PushGuard(self.cfg)
        if seg_cfg is None and PushSegmentConfig is not None:
            seg_cfg = PushSegmentConfig.from_yaml()
        if seg_cfg is not None:
            kw = {"dry_run_z_offset": float(dry_run_offset)}
            ps_over = dict(self.cfg.get("push_segment") or {})
            if "scripted" in ps_over:
                kw["scripted"] = {**dict(seg_cfg.scripted), **(ps_over.pop("scripted") or {})}
            for k, v in ps_over.items():
                if hasattr(seg_cfg, k):
                    kw[k] = tuple(v) if isinstance(v, list) else v
            # table bounds / top z: the stack config (config/<mode>.yaml `table:`) is the single source; on the real
            # robot these are measured on site (R1), so push_segment's guard, edge feature and contact z follow it.
            t = self.cfg.get("table") or {}
            if t.get("xy_min") is not None and t.get("xy_max") is not None and t.get("top_z") is not None:
                new = (tuple(float(v) for v in t["xy_min"]), tuple(float(v) for v in t["xy_max"]), float(t["top_z"]))
                old = (tuple(seg_cfg.table_xy_min), tuple(seg_cfg.table_xy_max), float(seg_cfg.table_top_z))
                if max(abs(a - b) for a, b in zip(new[0] + new[1] + (new[2],), old[0] + old[1] + (old[2],))) > 1e-6:
                    kw.update(table_xy_min=new[0], table_xy_max=new[1], table_top_z=new[2], measured_scene=True)
            if controller:
                kw["mode"] = controller
            explicit_over = frozenset(k for k in (self.cfg.get("push_segment") or {}).keys() if hasattr(seg_cfg, k))
            if explicit_over and hasattr(seg_cfg, "_explicit_keys"):
                kw["_explicit_keys"] = seg_cfg._explicit_keys | explicit_over
            seg_cfg = dataclasses.replace(seg_cfg, **kw)
            if sync_spec_defaults is not None:
                seg_cfg = sync_spec_defaults(seg_cfg)
        self.seg_cfg = seg_cfg
        self.dry_run_offset = float(dry_run_offset)
        self.planner = PushPlanner(self.cfg, guard=self.guard, seg_cfg=seg_cfg)
        self.raw_robot = robot
        self.robot = GuardedRobot(robot, self.guard, log_fn=self._robot_log, on_pose=self._on_pose,
                                  dry_run_z_offset=self.dry_run_offset)
        self.gateway = InputGateway(self.cfg, cosmos=cosmos, log_fn=None)
        pc = self.cfg.get("push_planner", {})
        self.max_replans = int(pc.get("max_replans_per_cube", self.planner.c.max_replans_per_cube))
        self.max_legs = int(pc.get("max_legs_per_cube", 8))
        self.status: dict = {}          # cube_id -> (status, reason)  (persists across commands of a session)
        self.failed_colors: set = set()
        self.terminated = None          # reason once R2-1 / safety stop happened (session must be reset)
        self.last_targets: list = []
        self.monitor: RuleMonitor | None = None
        self.log: RunLogger | None = None
        self.run_t0 = None
        self._attempts: dict = {}
        self._legs: dict = {}
        self.controller_fallback = None

    # ------------------------------------------------------------------ logging helpers
    def _say(self, msg):
        if self.echo:
            self.echo("info", {"msg": msg})

    def _event(self, kind, data=None):
        if self.log is not None:
            self.log.event(kind, data or {})
        elif self.echo:
            self.echo(kind, data or {})

    def _robot_log(self, kind, data):
        self._event(kind, data)

    def _on_pose(self, pose):
        if self.monitor is not None and self.monitor._seg is not None:
            self.monitor.check_tool(pose)

    # ------------------------------------------------------------------ observation
    def observe(self, fast: bool = False) -> WorldState:
        if fast and getattr(self.world, "supports_fast_observe", False):
            ws = self.world.get_world_state(fast=True)
        else:
            ws = self.world.get_world_state()
        for c in ws.cubes:
            if c.id in self.status:
                c.status = self.status[c.id][0]
        return ws

    def _set_status(self, cid, status, reason):
        prev = self.status.get(cid, ("pending", ""))[0]
        if prev in FINAL_STATUSES:
            return
        self.status[cid] = (status, reason)
        self._event("cube_status", {"cube_id": cid, "status": status, "reason": reason})

    def pending_ids(self, ws, ids=None):
        ids = ids if ids is not None else [c.id for c in ws.cubes]
        return [cid for cid in ids if self.status.get(cid, ("pending",))[0] == "pending"]

    # ------------------------------------------------------------------ entry point
    def handle_text(self, raw: str) -> dict:
        res = self.gateway.submit(raw)
        req_id = (res.intent or {}).get("request_id") or _now_id("req")
        if not res.ok:
            return {"result": "rejected", "reason": res.reason, "message": res.message, "request_id": req_id}
        if self.terminated:
            return {"result": "rejected", "reason": "run_terminated",
                    "message": f"run terminated earlier ({self.terminated}); reset the scene and restart"}
        if res.kind == "retry":
            return self._handle_retry(res)
        intent = res.intent
        if intent["mode"] == "run":
            return self._handle_run(res)
        return self._handle_command(res)

    # ------------------------------------------------------------------ common pre-checks
    def _check_pusher(self):
        t = self.pusher_tool
        if t is None:
            return []
        try:
            ok = t.is_fixed_closed() if hasattr(t, "is_fixed_closed") else bool(t.get_status().get("closed"))
        except Exception as e:
            return [f"pusher status unavailable: {e}"]
        return [] if ok else ["gripper is not fixed closed (fixed_closed_pusher check failed)"]

    def _start_log(self, kind, res, run_id):
        self.log = RunLogger(self.log_root, run_id, echo=self.echo)
        extra_env = {"mode": self.mode, "world_source": self.world_source,
                     "dry_run_z_offset": self.dry_run_offset,
                     "controller": getattr(self.seg_cfg, "mode", None),
                     "policy_dir": getattr(self.seg_cfg, "policy_dir", None)}
        cosmos_tag = getattr(self.gateway.cosmos, "env_tag", None)
        if cosmos_tag:
            extra_env["cosmos_env"] = cosmos_tag
        self.log.write_json("env.json", env_info(extra_env))
        self.log.write_json("input.json", {"request_id": (res.intent or {}).get("request_id"), "kind": kind,
                                           "interpreter": (res.intent or {}).get("interpreter", "rule_parser"),
                                           "raw_text": res.intent["input"]["raw_text"] if res.intent else None,
                                           "normalized_text": res.normalized_text, "parse": {
                                               "reason": res.reason, "notes": res.notes}})

    def _prepare(self, res, run_id):
        """Observe, validate, resolve. Returns (ws, intent, problems)."""
        self._clear_camera_view()
        ws = self.observe()
        intent, problems = resolve_intent(res.intent, ws, self.cfg,
                                          float(self.cfg.get("language", {}).get("min_confidence", 0.8)))
        if problems and self.world_source == "camera":
            ws = self.observe()
            intent, problems = resolve_intent(res.intent, ws, self.cfg,
                                              float(self.cfg.get("language", {}).get("min_confidence", 0.8)))
        self.log.write_json("world_before.json", ws.to_json())
        intent["run_id"] = run_id
        problems = problems + self._check_pusher()
        self.log.write_json("task_intent.json", intent)
        return ws, intent, problems

    # ------------------------------------------------------------------ Command mode
    def _handle_command(self, res) -> dict:
        run_id = _now_id("cmd")
        self._start_log("command", res, run_id)
        ws, intent, problems = self._prepare(res, run_id)
        if problems:
            return self._finish({"result": "rejected", "reason": "validation", "problems": problems,
                                 "request_id": intent["request_id"], "run_id": run_id})
        targets = intent["object"]["ids"]
        order, plans, blocked = self.planner.plan_order(ws, targets, self._tcp_xy())
        if blocked and not order:
            return self._finish({"result": "rejected", "reason": "no_feasible_route", "blocked": blocked,
                                 "message": "no legal push path (contact / gate / EE bound rules)",
                                 "request_id": intent["request_id"], "run_id": run_id})
        order = order + [c for c in targets if c not in order]
        plan_docs = {cid: self.planner.plan_json(p, ws, run_id, "command") for cid, p in plans.items()}
        for cid, d in plan_docs.items():
            self.log.write_json(f"plans/{cid}_initial.json", d)
        text = self._summary_text("Command", order, plans, blocked)
        if not self.confirm_fn(text, {"order": order, "plans": plan_docs, "blocked": blocked}):
            return self._finish({"result": "cancelled", "run_id": run_id, "request_id": intent["request_id"]})
        self.last_targets = list(targets)
        return self._execute(run_id, intent, ws, order, run_mode=False)

    # ------------------------------------------------------------------ Run mode
    def _handle_run(self, res) -> dict:
        run_id = _now_id("run")
        self._start_log("run", res, run_id)
        ws, intent, problems = self._prepare(res, run_id)
        if problems:
            return self._finish({"result": "invalid", "reason": "validation", "problems": problems,
                                 "request_id": intent["request_id"], "run_id": run_id})
        ids = intent["object"]["ids"]
        order, plans, blocked = self.planner.plan_order(ws, ids, self._tcp_xy())
        if not order:
            return self._finish({"result": "rejected", "reason": "no_feasible_route", "blocked": blocked,
                                 "request_id": intent["request_id"], "run_id": run_id})
        run_plan = {
            "run_id": run_id, "request_id": intent["request_id"], "order": order + sorted(blocked),
            "order_reason": "blocking_dependency_then_travel_time",
            "per_cube_plan_ids": [plans[c].plan_id for c in order],
            "estimated_run_time_s": round(sum(plans[c].est_time_s for c in order), 1),
            "replan_policy": {"reobserve_after_each_push": True, "max_replans_per_cube": self.max_replans},
            "requires_confirmation": True,
            "blocked_at_start": blocked,
        }
        self.log.write_json("run_plan.json", run_plan)
        for cid, p in plans.items():
            self.log.write_json(f"plans/{cid}_initial.json", self.planner.plan_json(p, ws, run_id, "run"))
        text = self._summary_text("Run", order, plans, blocked)
        if not self.confirm_fn(text, run_plan):
            return self._finish({"result": "cancelled", "run_id": run_id, "request_id": intent["request_id"]})
        self.last_targets = list(ids)
        return self._execute(run_id, intent, ws, run_plan["order"], run_mode=True)

    # ------------------------------------------------------------------ Retry
    def _handle_retry(self, res) -> dict:
        run_id = _now_id("retry")
        self._start_log("retry", res, run_id)
        ws = self.observe()
        self.log.write_json("world_before.json", ws.to_json())
        report = {cid: self.status.get(cid, ("pending", ""))[0] for cid in self.last_targets}
        pend = self.pending_ids(ws, self.last_targets)
        if res.intent.get("task") == "verify_only" or not pend:
            return self._finish({"result": "verified", "statuses": report, "pending": pend, "run_id": run_id})
        order, plans, blocked = self.planner.plan_order(ws, pend, self._tcp_xy())
        if not order:
            return self._finish({"result": "rejected", "reason": "no_feasible_route", "blocked": blocked,
                                 "run_id": run_id})
        order = order + [c for c in pend if c not in order]
        text = self._summary_text("Retry", order, plans, blocked)
        if not self.confirm_fn(text, {"order": order, "blocked": blocked}):
            return self._finish({"result": "cancelled", "run_id": run_id})
        for cid in pend:
            self._attempts[cid] = 0
        intent = {"request_id": res.intent.get("request_id"), "mode": "command"}
        return self._execute(run_id, intent, ws, order, run_mode=False)

    # ------------------------------------------------------------------ execution
    def _tcp_xy(self):
        try:
            return np.asarray(self.robot.get_pose()[:2], float)
        except Exception:
            return None

    def _summary_text(self, kind, order, plans, blocked):
        lines = [f"[{kind}] order: {', '.join(order) if order else '-'}"]
        tot = 0.0
        for cid in order:
            p = plans.get(cid)
            if p is None:
                continue
            tot += p.est_time_s
            lines.append(f"  {cid}: {p.n_legs} leg(s) -> {p.gate_id}, est {p.est_time_s:.0f} s")
        for cid, why in blocked.items():
            lines.append(f"  {cid}: currently blocked ({why}) - replanned after the others")
        lines.append(f"  estimated time {tot:.0f} s, vel_scale/caps: transit {self.guard.max_speed} m/s, "
                     f"push {self.guard.max_push_speed} m/s, dry_run_z_offset {self.dry_run_offset} m")
        return "\n".join(lines)

    def _execute(self, run_id, intent, ws, order, run_mode: bool) -> dict:
        self.run_t0 = time.monotonic()
        self._event("approved", {"run_id": run_id, "order": order, "run_mode": run_mode})
        self.monitor = RuleMonitor(self.cfg, mode=self.mode, gt_hooks=self.gt_hooks, guard=self.guard,
                                   log_fn=lambda k, ev: self.log.append("rule_events.jsonl", ev))
        self.monitor.start_run(ws)
        targets = list(order)
        outcomes = {}
        stop_reason = None
        skip = set()           # run mode: cubes without a plan since the last status change
        try:
            while True:
                ws = self.observe()
                pend = self.pending_ids(ws, targets)
                if not pend:
                    break
                if run_mode:
                    cands = [c for c in pend if c not in skip]
                    nxt, plans, blocked = self.planner.plan_order(ws, cands, self._tcp_xy()) if cands else ([], {}, {})
                    cid = nxt[0] if nxt else None
                else:
                    cid = next((c for c in pend if c not in outcomes), None)
                if cid is None:
                    for c in pend:  # nothing plannable is left
                        if run_mode:
                            self._set_status(c, "failed", "no_feasible_route")
                        outcomes.setdefault(c, CubeOutcome(c, self.status.get(c, ("pending",))[0],
                                                           "no_feasible_route"))
                    break
                before = dict(self.status)
                out = self._run_cube(cid, ws)
                outcomes[cid] = out
                if self.status != before:
                    skip.clear()
                elif out.status == "pending":
                    skip.add(cid)
                if out.status == "terminated":
                    stop_reason = out.reason
                    break
                if not run_mode and out.status == "pending":
                    continue  # command mode: leave undecided cubes for an explicit retry
        except KeyboardInterrupt:
            self.robot.stop()
            stop_reason = "operator_stop"
        t_run = time.monotonic() - self.run_t0
        ws_end = None
        try:
            ws_end = self.observe()
            self.log.write_json("world_after.json", ws_end.to_json())
        except Exception as e:
            self._event("observe_error", {"msg": str(e)})
        def _reason(cid):
            st = self.status.get(cid, ("pending", ""))
            if st[0] == "pending" and not st[1] and cid in outcomes:
                return outcomes[cid].reason   # e.g. "no_feasible_route (...)": retry possible after a scene change
            return st[1]

        cubes = {cid: {"status": self.status.get(cid, ("pending", ""))[0], "reason": _reason(cid),
                       "legs": self._legs.get(cid, 0), "attempts": self._attempts.get(cid, 0)} for cid in targets}
        if stop_reason:
            self.terminated = stop_reason
            result = "terminated"
        elif all(v["status"] == "passed" for v in cubes.values()):
            result = "success"
        elif any(v["status"] in ("failed", "fallen") for v in cubes.values()) or run_mode:
            result = "failed"
        else:
            result = "undecided"
        colors = {}
        for col in ("red", "blue", "yellow"):
            mine = {k: v for k, v in cubes.items() if k.startswith(col)}
            if not mine:
                continue
            if col in self.failed_colors or any(v["status"] in ("failed", "fallen") for v in mine.values()):
                colors[col] = "failed"
            elif all(v["status"] == "passed" for v in mine.values()):
                colors[col] = "success"
            else:
                colors[col] = "undecided"
        summary = {"run_id": run_id, "request_id": intent.get("request_id"), "mode": "run" if run_mode else "command",
                   "result": result, "stop_reason": stop_reason, "run_time_s": round(t_run, 2), "cubes": cubes,
                   "colors": colors, "monitor": self.monitor.summary(), "guard_clamps": self.robot.n_clamps,
                   "world_source": self.world_source, "dry_run_z_offset": self.dry_run_offset,
                   "controller": getattr(self.seg_cfg, "mode", None), "controller_fallback": self.controller_fallback}
        return self._finish(summary)

    def _finish(self, summary: dict) -> dict:
        if self.log is not None:
            summary.setdefault("log_dir", str(self.log.dir) if self.log.dir else None)
            self.log.write_json("summary.json", summary)
        return summary

    # ------------------------------------------------------------------ cube level
    def _run_cube(self, cid, ws) -> CubeOutcome:
        self._attempts.setdefault(cid, 0)
        self._legs.setdefault(cid, 0)
        while True:
            st = self.status.get(cid, ("pending", ""))
            if st[0] != "pending":
                return CubeOutcome(cid, st[0], st[1], self._legs[cid], self._attempts[cid],
                                   round(time.monotonic() - self.run_t0, 2))
            if self._legs[cid] >= self.max_legs:
                self._set_status(cid, "failed", "max_legs")
                continue
            plan = self.planner.plan_cube(ws, cid, self._tcp_xy())
            self.log.write_json(f"plans/{cid}_{self._legs[cid]:02d}.json",
                                self.planner.plan_json(plan, ws, self.log.run_id, "run"))
            if not plan.feasible:
                self._event("no_plan", {"cube_id": cid, "reason": plan.reason})
                return CubeOutcome(cid, "pending", plan.reason, self._legs[cid], self._attempts[cid])
            leg = plan.legs[0]
            verdict, res_status = self._run_leg(cid, leg, ws)
            self._legs[cid] += 1
            if verdict.run_terminated:
                for k, (s, why) in verdict.status_updates.items():
                    self._set_status(k, s, why)
                return CubeOutcome(cid, "terminated", verdict.reason, self._legs[cid], self._attempts[cid])
            for k, (s, why) in verdict.status_updates.items():
                self._set_status(k, s, why)
            self.failed_colors |= set(verdict.failed_colors)
            if leg.kind == "final" and self.status.get(cid, ("pending",))[0] == "pending":
                self._attempts[cid] += 1
                self._event("attempt_failed", {"cube_id": cid, "attempt": self._attempts[cid],
                                               "segment_status": res_status})
                if self.dry_run_offset > 0 or self._attempts[cid] > self.max_replans:
                    self._set_status(cid, "failed", "dry_run_complete" if self.dry_run_offset > 0 else "max_attempts")
            elif self.dry_run_offset > 0 and self.status.get(cid, ("pending",))[0] == "pending":
                self._set_status(cid, "failed", "dry_run_complete")
            ws = self.observe()

    def _segment(self, kind):
        if PushSegment is None:
            return None
        if kind == "intermediate":
            return PushSegment(self.seg_cfg, mode="scripted")
        try:
            return PushSegment(self.seg_cfg)
        except Exception as e:  # e.g. mode rl without torch / policy files
            self._event("controller_fallback", {"wanted": getattr(self.seg_cfg, "mode", None), "used": "scripted",
                                                "error": f"{type(e).__name__}: {e}"})
            self.controller_fallback = f"{type(e).__name__}: {e}"
            return PushSegment(self.seg_cfg, mode="scripted")

    def _run_leg(self, cid, leg, ws):
        z_safe = self.planner.z_safe() + self.dry_run_offset
        target, gate, obstacles = push_scene(ws, cid, leg)
        seg = self._segment(leg.kind)
        if seg is not None:
            seg.start(target, gate, obstacles)
            sp = list(seg.start_pose())
        else:
            sp = self.planner.tool_pose(leg.tcp_start, self.planner.c.contact_z + self.dry_run_offset, leg.tool_yaw)
        self._event("leg_start", {"cube_id": cid, "leg": leg.to_json(), "start_pose": [round(v, 5) for v in sp]})
        terminated = None
        res_status = None
        self.monitor.begin_segment(ws, cid, leg.kind)
        try:
            self._transit(sp, z_safe)

            clean_xy = np.asarray(target["xy"], float).copy()
            clean_yaw = float(target["yaw"])
            clean_z = target.get("z")
            u_leg = np.asarray(leg.u, float)
            n_leg = np.array([-u_leg[1], u_leg[0]])
            back_kin = max(
                0.0255,
                0.5 * self.planner.c.cube_size + self.planner.c.push_front
                + float(getattr(self.seg_cfg, "tcp_push_offset_m", 0.0)),
            )
            goal_pts = [np.asarray(leg.gate["pole1"], float), np.asarray(leg.gate["pole2"], float)] + [
                np.asarray(o["xy"], float) for o in obstacles if o.get("kind") == "goal"
            ]

            def observe_fn():
                nonlocal clean_xy, clean_yaw, clean_z
                w = self.observe(fast=True)
                evs = self.monitor.update(w)
                if RuleMonitor.should_abort(evs):
                    raise SegmentAbort(evs)
                t_obs, g_obs, obs_list = push_scene(w, cid, leg)
                if w.source == "camera":
                    c_obs = w.cube(cid)
                    tcp_now = np.asarray(self.robot.get_pose()[:2], float)
                    obs_valid = c_obs is not None and c_obs.visible
                    if obs_valid:
                        obs_xy = np.asarray(t_obs["xy"], float)
                        if float(np.linalg.norm(obs_xy - clean_xy)) > 0.050 or any(
                            float(np.linalg.norm(obs_xy - gp)) < 0.025 for gp in goal_pts
                        ):
                            obs_valid = False
                    if obs_valid:
                        obs_xy = np.asarray(t_obs["xy"], float)
                        near_gripper = float(np.linalg.norm(obs_xy - tcp_now)) < 0.070 \
                            or float(np.linalg.norm(clean_xy - tcp_now)) < 0.070
                        if not near_gripper and c_obs.position_std <= 0.0035:
                            clean_xy = obs_xy.copy()
                            clean_yaw = float(t_obs["yaw"])
                            clean_z = t_obs.get("z", clean_z)
                        else:
                            d_lat = float(np.clip(float((obs_xy - clean_xy) @ n_leg), -0.003, 0.003)) \
                                if c_obs.position_std <= 0.0018 else 0.0
                            d_along = float(np.clip(float((obs_xy - clean_xy) @ u_leg), -0.015, 0.040))
                            clean_xy = clean_xy + u_leg * d_along + n_leg * d_lat
                            t_obs = {**t_obs, "xy": clean_xy.copy(), "yaw": clean_yaw}
                    else:
                        tcp_tip = tcp_now + n_leg * float(getattr(self.seg_cfg, "tcp_lat_offset_m", 0.0))
                        lat_tcp = abs(float((tcp_tip - clean_xy) @ n_leg))
                        if lat_tcp < 0.018:
                            kin_along = float(tcp_now @ u_leg) + back_kin
                            cur_along = float(clean_xy @ u_leg)
                            if kin_along > cur_along:
                                clean_xy = clean_xy + u_leg * (kin_along - cur_along)
                        is_edge_final = leg.kind == "final" and bool(leg.gate.get("at_table_edge"))
                        gate_c = 0.5 * (np.asarray(leg.gate["pole1"], float) + np.asarray(leg.gate["pole2"], float))
                        kin_past_gate = float((clean_xy - gate_c) @ u_leg) >= 0.029 \
                            and float((tcp_now - gate_c) @ u_leg) >= 0.0045
                        if is_edge_final and kin_past_gate:
                            t_obs = {**t_obs, "xy": clean_xy.copy(), "yaw": clean_yaw, "z": None, "visible": False}
                        else:
                            t_obs = {**t_obs, "xy": clean_xy.copy(), "yaw": clean_yaw, "z": clean_z, "visible": True}
                    return {"target": t_obs, "gate": gate, "obstacles": obstacles}
                return {"target": t_obs, "gate": g_obs, "obstacles": obs_list}

            def step_log(r):
                rec = {"cube_id": cid, "leg_kind": leg.kind}
                for k in ("step", "pose", "action", "status", "guard_hits", "step_len", "speed"):
                    if k in r:
                        rec[k] = r[k]
                self.log.step(rec)

            res = self.push_fn(target, gate, obstacles, self.robot, observe_fn, max_steps=leg.max_steps,
                               segment=seg, approach=True, retreat=False, log_fn=step_log)
            res_status = getattr(res, "status", None)
            self._event("segment_end", {"cube_id": cid, "status": res_status, "n_steps": getattr(res, "n_steps", None),
                                        "message": getattr(res, "message", "")})
        except SegmentAbort as e:
            res_status = "rule_abort"
            self._event("segment_abort", {"cube_id": cid, "events": e.events})
        except SafetyViolation as e:
            terminated = f"safety_violation: {e}"
            self.robot.stop()
            self._event("safety_stop", {"cube_id": cid, "msg": str(e)})
        except ForbiddenActionError as e:
            terminated = f"forbidden_action: {e}"
            self.robot.stop()
        end_pose = self.robot.get_pose()
        if terminated is None:
            try:
                end_pose = self._retreat(leg, ws)
            except SafetyViolation as e:
                terminated = f"safety_violation_on_retreat: {e}"
                self.robot.stop()
            if terminated is None and res_status == "motion_error":
                z_safe = self.planner.z_safe() + self.dry_run_offset
                if end_pose[2] < z_safe - 0.02:
                    terminated = "motion_error_unrecovered: robot failed to retreat to z_safe (protective stop)"
                    self.robot.stop()
        w = self.observe()
        verdict = self.monitor.end_segment(w, end_pose)
        if terminated:
            verdict.run_terminated = True
            verdict.outcome = "terminated"
            verdict.reason = terminated
        self.log.append("verdicts.jsonl", {"cube_id": cid, "leg_kind": leg.kind, "segment_status": res_status,
                                           **verdict.to_json()})
        return verdict, res_status

    def park(self, pose=None):
        """Rise to z_safe at the current XY, then move to the park pose (guarded)."""
        z_safe = self.planner.z_safe() + self.dry_run_offset
        cur = self.robot.get_pose()
        v_up = max(float(self.planner.c.approach_speed), float(getattr(self.seg_cfg, "approach_fast_speed", 0.0) or 0.0))
        if cur[2] < z_safe - 1e-4:
            self.robot.move_to([cur[0], cur[1], z_safe] + list(cur[3:]), v_up)
        if pose is not None:
            p = list(pose)
            p[2] = max(p[2], z_safe)
            self.robot.move_to(p, self.guard.max_speed)
        return self.robot.get_pose()

    def _transit(self, sp, z_safe):
        cur = self.robot.get_pose()
        if cur[2] < z_safe - 1e-4:
            self.robot.move_to([cur[0], cur[1], z_safe] + list(cur[3:]), self.guard.max_speed)
        self.robot.move_to([sp[0], sp[1], z_safe] + list(sp[3:]), self.guard.max_speed)

    def _clear_camera_view(self):
        """Move the arm to observe_pose when using the overhead camera so it never occludes cubes."""
        if self.world_source != "camera":
            return
        try:
            z_safe = self.planner.z_safe() + self.dry_run_offset
            obs_pose = list(
                self.cfg.get("perception", {}).get("observe_pose")
                or self.cfg.get("push_home_pose")
                or [0.28, 0.15, z_safe, 0.0, 155.0, 180.0]
            )
            cur = self.robot.get_pose()
            if float(np.linalg.norm(np.asarray(cur[:2], float) - np.asarray(obs_pose[:2], float))) <= 0.05 \
                    and cur[2] >= z_safe - 1e-3:
                return
            self.park(obs_pose)
        except Exception:
            pass

    def _retreat(self, leg, ws):
        cur = self.robot.get_pose()
        z_safe = self.planner.z_safe() + self.dry_run_offset
        if cur[2] < z_safe - 1e-4:
            back = self.planner.final_retreat_back(leg, ws) if leg.kind == "final" else self.planner.c.retreat_back
            u = np.asarray(leg.u, float)
            p = [cur[0] - u[0] * back, cur[1] - u[1] * back, cur[2]] + list(cur[3:])
            self.robot.move_to(p, self.guard.max_push_speed)
            cur = self.robot.get_pose()
            v_up = max(float(self.planner.c.approach_speed), float(getattr(self.seg_cfg, "approach_fast_speed", 0.0) or 0.0))
            self.robot.move_to([cur[0], cur[1], z_safe] + list(cur[3:]), v_up)
        end_pose = self.robot.get_pose()
        self._clear_camera_view()
        return end_pose
