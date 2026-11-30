"""Gripper interface reduced to a fixed-closed pusher status check (PRD v3.3 §9.1, §14 items 1-2).

The RH-P12-RN(A) stays closed for the whole scene and is used as a pusher. Adapters only report the status;
any open/close/grasp request raises ForbiddenActionError.
"""
from abc import ABC, abstractmethod

from safety.guard import ForbiddenActionError

__all__ = ["PusherToolInterface", "GripperInterface", "ForbiddenActionError", "FIXED_CLOSED_PUSHER"]

FIXED_CLOSED_PUSHER = "fixed_closed_pusher"


class PusherToolInterface(ABC):
    MODE = FIXED_CLOSED_PUSHER

    def connect(self) -> None:
        pass

    def disconnect(self) -> None:
        pass

    @abstractmethod
    def get_status(self) -> dict:
        """{"mode": "fixed_closed_pusher", "closed": bool, ...adapter details}."""

    def is_fixed_closed(self) -> bool:
        st = self.get_status()
        return bool(st.get("closed")) and st.get("mode", self.MODE) == FIXED_CLOSED_PUSHER

    # --- forbidden active-gripper API (kept so that legacy callers fail loudly)
    def open(self) -> None:
        raise ForbiddenActionError("gripper open is forbidden: fixed-closed pusher (PRD v3.3 §9.1)")

    def close(self) -> None:
        raise ForbiddenActionError("gripper close/grasp commands are forbidden: fixed-closed pusher (PRD v3.3 §9.1)")

    def is_grasped(self) -> bool:
        return False

    grasp = close
    release = open


class GripperInterface(PusherToolInterface):
    """Legacy name. open/close/grasp raise ForbiddenActionError unless a (test) subclass overrides them."""

    def get_status(self) -> dict:
        return {"mode": "legacy_active_gripper", "closed": False}
