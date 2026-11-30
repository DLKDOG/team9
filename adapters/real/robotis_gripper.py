"""ROBOTIS RH-P12-RN(A) as a fixed-closed pusher — STATUS READ ONLY (PRD v3.3 §9.1, §14 items 1-2).

No goal position / current / torque writes are sent: the fingers are closed before the scene starts (pendant or
ROBOTIS tool) and stay closed. This adapter reads present_position over DYNAMIXEL Protocol 2.0 and reports whether
it is inside gripper_hw.closed_position_range. open()/close()/grasp raise ForbiddenActionError.

transport: usb (U2D2, dynamixel_sdk) | flange (Doosan flange serial: not implemented -> status "unknown").
!! Control-table addresses must be re-checked against the RH-P12-RN(A) e-Manual !!
"""
import logging

from interfaces.gripper import PusherToolInterface

log = logging.getLogger(__name__)

ADDR = {"torque_enable": 512, "present_current": 574, "present_position": 580}


class RobotisPusherStatus(PusherToolInterface):
    def __init__(self, cfg):
        self.cfg = cfg
        self.g = cfg.get("gripper_hw", {})
        self.id = int(self.g.get("dxl_id", 1))
        self.port = self.ph = None
        self.manual_confirmed = False   # set by push_main when the operator confirms "closed" without a bus link

    def _r(self, name, size, signed=False):
        fn = {1: self.ph.read1ByteTxRx, 2: self.ph.read2ByteTxRx, 4: self.ph.read4ByteTxRx}[size]
        val, res, err = fn(self.port, self.id, ADDR[name])
        if res != 0:
            raise IOError(f"DXL read {name} failed res={res}")
        if signed and val >= 1 << (8 * size - 1):
            val -= 1 << (8 * size)
        return val

    def connect(self):
        if self.g.get("transport", "usb") != "usb":
            log.warning("gripper status: flange transport not implemented -> operator confirmation required")
            return
        try:
            from dynamixel_sdk import PacketHandler, PortHandler
            self.port = PortHandler(self.g["port"])
            self.ph = PacketHandler(2.0)
            if not self.port.openPort() or not self.port.setBaudRate(self.g["baudrate"]):
                raise IOError(f"cannot open {self.g['port']}")
        except Exception as e:  # noqa: BLE001
            log.warning("gripper status link unavailable (%s) -> operator confirmation required", e)
            self.port = self.ph = None

    def get_status(self) -> dict:
        if self.ph is None:
            return {"mode": self.MODE, "closed": bool(self.manual_confirmed), "source": "operator" if
                    self.manual_confirmed else "unknown"}
        pos = self._r("present_position", 4, signed=True)
        lo, hi = self.g.get("closed_position_range", [1050, 1250])
        return {"mode": self.MODE, "closed": lo <= pos <= hi, "position": pos, "range": [lo, hi], "source": "dxl"}

    def disconnect(self):
        try:
            if self.port is not None:
                self.port.closePort()
        except Exception:  # noqa: BLE001
            pass


RobotisGripper = RobotisPusherStatus   # legacy import name
