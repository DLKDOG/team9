import logging
import time
import warnings
import numpy as np
from interfaces.camera import CameraSource

log = logging.getLogger(__name__)


class RealSenseCamera(CameraSource):
    """D435: color 기준 정렬된 depth[m] + K 반환. 공간/시간 필터 + 다중 프레임 평균."""

    def __init__(self, cfg):
        import pyrealsense2 as rs
        self.rs = rs
        c = cfg["camera"]
        self.n_avg = c.get("avg_frames", 3)
        self.depth_offset_m = float(c.get("depth_offset_m", 0.0))
        self.pipe, conf = rs.pipeline(), rs.config()
        if c.get("serial"):
            conf.enable_device(c["serial"])
        conf.enable_stream(rs.stream.color, c["width"], c["height"], rs.format.rgb8, c["fps"])
        conf.enable_stream(rs.stream.depth, c["width"], c["height"], rs.format.z16, c["fps"])
        prof = self.pipe.start(conf)
        dev = prof.get_device()
        self.depth_scale = dev.first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)
        self.filters = [rs.spatial_filter(), rs.temporal_filter(), rs.hole_filling_filter(1)]
        intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1.0]])
        self.dist = np.array(intr.coeffs)
        for _ in range(30):                    # 자동노출 안정화
            self.pipe.wait_for_frames()
        self._last_t = time.monotonic()
        log.info("RealSense ready K=\n%s", np.round(self.K, 2))

    def get_frame(self):
        now = time.monotonic()
        if now - getattr(self, "_last_t", 0.0) > 0.25:
            # Flush librealsense queued frames & reset temporal_filter after robot motion so arm ghosts never persist
            while self.pipe.poll_for_frames():
                pass
            self.filters = [self.rs.spatial_filter(), self.rs.temporal_filter(), self.rs.hole_filling_filter(1)]
            for _ in range(4):
                wf = self.align.process(self.pipe.wait_for_frames())
                wd = wf.get_depth_frame()
                for flt in self.filters:
                    wd = flt.process(wd)
        depths, rgb = [], None
        for _ in range(self.n_avg):
            f = self.align.process(self.pipe.wait_for_frames())
            d = f.get_depth_frame()
            for flt in self.filters:
                d = flt.process(d)
            depths.append(np.asanyarray(d.get_data()).astype(np.float32) * self.depth_scale)
            rgb = np.asanyarray(f.get_color_frame().get_data()).copy()
        self._last_t = time.monotonic()
        D = np.stack(depths)
        D[D == 0] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # 전부 무효인 픽셀
            med = np.nanmedian(D, axis=0)
            if self.depth_offset_m:
                med = med + self.depth_offset_m
            depth = np.nan_to_num(med, nan=0.0).astype(np.float32)
            depth[depth < 0.0] = 0.0
        return rgb, depth, self.K

    def close(self):
        self.pipe.stop()
