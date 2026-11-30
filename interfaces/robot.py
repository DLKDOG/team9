from abc import ABC, abstractmethod

import numpy as np

Pose = list[float]  # [x, y, z (m), A, B, C (deg, 두산 ZYZ)] — 로봇 베이스 기준


class RobotInterface(ABC):
    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def move_to(self, pose: Pose, speed: float) -> bool:
        """직선(Cartesian) 이동. speed [m/s]. 성공 여부 반환."""

    @abstractmethod
    def move_home(self) -> bool: ...

    @abstractmethod
    def get_pose(self) -> Pose: ...

    @abstractmethod
    def stop(self) -> None:
        """감속 정지 (동작 실패 시). 서보는 유지."""

    def emergency_stop(self) -> None:
        """비상 정지 (Ctrl+C 등). 기본은 stop(), Real은 Quick Stop + servo_off."""
        self.stop()

    # ---- [개선 3] 사전 도달성 검사 ----
    supports_ik: bool = False

    def solve_ik(self, pose: Pose, seed: np.ndarray | None = None) -> np.ndarray | None:
        """pose의 관절 해 [rad] (seed 근처 해 우선). 해 없으면 None.
        supports_ik=False 인 어댑터는 사전 검사를 건너뜀."""
        return None

    def get_joints(self) -> np.ndarray | None:
        """현재 관절 [rad]. 사전 검사의 시작 seed."""
        return None

    def close(self) -> None:
        pass
