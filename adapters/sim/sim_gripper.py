"""SimPusherTool: the RH-P12-RN gripper used as a fixed-closed pusher (PRD §9.1: no gripper actions).

The joints are held at robot.gripper_closed_positions_rad by SimTwin (every arm command re-sends the closed
targets); this object only reports the status. open()/close()/grasp raise ForbiddenActionError.
"""

from __future__ import annotations

try:  # core may define it in interfaces/gripper.py (PusherToolInterface contract)
    from interfaces.gripper import ForbiddenActionError  # type: ignore
except Exception:  # noqa: BLE001
    class ForbiddenActionError(RuntimeError):
        pass


class SimPusherTool:
    MODE = "fixed_closed_pusher"

    def __init__(self, twin, tol_rad: float = 0.02):
        self.twin = twin
        self.tol = float(tol_rad)

    def connect(self) -> None:
        pass

    def disconnect(self) -> None:
        pass

    def get_status(self) -> dict:
        q = self.twin.get_gripper_q()
        err = {j: q[j] - self.twin.gripper_closed[j] for j in q}
        closed = all(abs(e) <= self.tol for e in err.values())
        return {"mode": self.MODE, "closed": closed, "joints_rad": q, "err_rad": err, "tol_rad": self.tol}

    def is_fixed_closed(self) -> bool:
        return bool(self.get_status()["closed"])

    def is_grasped(self) -> bool:
        return False

    def open(self) -> None:
        raise ForbiddenActionError("gripper open is forbidden: the gripper is a fixed-closed pusher (PRD §9.1)")

    def close(self) -> None:
        raise ForbiddenActionError("gripper commands are forbidden after scene start (fixed-closed pusher)")

    grasp = close
    release = open
