from abc import ABC, abstractmethod
import numpy as np


class CameraSource(ABC):
    """Sim/Real 공통 카메라 계약.
    get_frame() -> (rgb uint8 HxWx3, depth float32 HxW [m], K 3x3)
    depth는 rgb에 정렬(align)된 상태여야 함.
    """

    @abstractmethod
    def get_frame(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...

    def close(self) -> None:
        pass
