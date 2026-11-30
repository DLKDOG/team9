"""SimCamera: D455 colour camera of the twin (RGB + aligned depth + K + T_base_camera).

Source (config sim_twin.camera.source):
  scene      : the D455 colour camera prim of the scene (remote S3 rsd455.usd reference)
  equivalent : a USD camera created at /World/SimTwin/D455_Color with the same world pose (polar-decomposed, the
               D455 sits under the non-uniformly scaled /World/Table) and the same focal length / aperture
  auto       : scene prim if it loaded and its world matrix is rigid (orthonormal), else equivalent
Intrinsics (OpenCV, square pixels): fx = fy = focal / h_aperture * W, cx = W/2, cy = H/2 (renderer derives the
vertical aperture from the aspect ratio). T_base_camera maps OpenCV optical-frame points (+Z forward, +Y down) to
the robot base frame (perception.detector convention).
Rendering: omni.replicator.core annotators "rgb" + "distance_to_image_plane"; rep.orchestrator.step(delta_time=0)
does not advance the (stopped) timeline, physics is advanced only by SimTwin.step().
"""

from __future__ import annotations

import os

import numpy as np

from interfaces.camera import CameraSource


def _polar(m3: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(m3)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r


class SimCamera(CameraSource):
    def __init__(self, twin, cfg: dict | None = None):
        self.twin = twin
        self.cc = dict((cfg or twin.cfg).get("camera", {}))
        self.W = int(self.cc.get("width", 1280))
        self.H = int(self.cc.get("height", 720))
        self._setup()

    def _world_matrix(self, prim) -> np.ndarray:
        from pxr import Usd, UsdGeom

        m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        return np.array([[m[i][j] for j in range(4)] for i in range(4)], float)  # row-vector convention

    def _setup(self):
        import omni.replicator.core as rep
        from pxr import Gf, UsdGeom

        stage = self.twin.stage
        lay_cam = self.twin.layout.get("camera", {})
        scene_path = self.cc.get("scene_prim", lay_cam.get("prim"))
        prim = stage.GetPrimAtPath(scene_path) if scene_path else None
        src = self.cc.get("source", "auto")
        scene_ok = bool(prim and prim.IsValid() and prim.IsA(UsdGeom.Camera))
        rigid = False
        if scene_ok:
            M = self._world_matrix(prim)
            m3 = M[:3, :3]
            rigid = bool(np.allclose(m3 @ m3.T, np.eye(3), atol=1e-4))
        self.scene_prim_loaded, self.scene_prim_rigid = scene_ok, rigid
        if src == "scene" and not scene_ok:
            self.twin.log("camera: scene D455 prim not loaded -> equivalent camera")
        use_scene = scene_ok and (src == "scene" or (src == "auto" and rigid))
        if use_scene:
            self.path, self.source = scene_path, "scene_d455"
            attrs_prim = prim
        else:
            if scene_ok:
                M = self._world_matrix(prim)
                pos = M[3, :3]
                R = _polar(M[:3, :3].T)  # column-vector rotation
                attrs = {k: prim.GetAttribute(k).Get() for k in ("focalLength", "horizontalAperture")}
                why = "scene prim world matrix not rigid (under scaled /World/Table)" if not rigid else "forced"
            else:
                pw = lay_cam["pose_world"]
                pos = np.asarray(pw["xyz"], float)
                w, x, y, z = pw["quat_wxyz"]
                R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                              [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                              [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
                attrs = dict(lay_cam["usd_camera_attrs"])
                why = "scene D455 asset (remote S3) not loaded"
            self.path = self.cc.get("equivalent_prim", "/World/SimTwin/D455_Color")
            cam = UsdGeom.Camera.Define(stage, self.path)
            cam.GetFocalLengthAttr().Set(float(attrs["focalLength"]))
            cam.GetHorizontalApertureAttr().Set(float(attrs["horizontalAperture"]))
            cam.GetVerticalApertureAttr().Set(float(attrs["horizontalAperture"]) * self.H / self.W)
            cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 100.0))
            xf = UsdGeom.Xformable(cam.GetPrim())
            xf.ClearXformOpOrder()
            Mr = np.eye(4)
            Mr[:3, :3] = R.T  # USD row-vector convention
            Mr[3, :3] = pos
            xf.AddTransformOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Matrix4d(*[float(v) for v in Mr.reshape(-1)]))
            self.source = f"equivalent ({why})"
            attrs_prim = cam.GetPrim()
        self.twin.render(4)
        M = self._world_matrix(stage.GetPrimAtPath(self.path))
        R_col = _polar(M[:3, :3].T)
        T_wc = np.eye(4)
        T_wc[:3, :3] = R_col @ np.diag([1.0, -1.0, -1.0])  # USD camera (-Z fwd, +Y up) -> OpenCV optical
        T_wc[:3, 3] = M[3, :3]
        self.T_world_camera = T_wc
        T_bw = np.eye(4)
        T_bw[:3, 3] = -self.twin.base_xyz
        self.T_base_camera = T_bw @ T_wc
        fl = float(attrs_prim.GetAttribute("focalLength").Get())
        ha = float(attrs_prim.GetAttribute("horizontalAperture").Get())
        hoff = float(attrs_prim.GetAttribute("horizontalApertureOffset").Get() or 0.0)
        voff = float(attrs_prim.GetAttribute("verticalApertureOffset").Get() or 0.0)
        fx = fl / ha * self.W
        self.K = np.array([[fx, 0.0, self.W / 2.0 + hoff / ha * self.W],
                           [0.0, fx, self.H / 2.0 + voff / ha * self.W], [0.0, 0.0, 1.0]])
        self.rep = rep
        self.rp = rep.create.render_product(self.path, (self.W, self.H))
        self.a_rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        self.a_dep = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
        self.a_rgb.attach([self.rp])
        self.a_dep.attach([self.rp])
        self._warm = False
        self.twin.log(f"camera: {self.path} [{self.source}] fx={fx:.3f} {self.W}x{self.H} "
                      f"cam_world={np.round(T_wc[:3, 3], 4).tolist()}")

    def intrinsics(self) -> np.ndarray:
        return self.K.copy()

    def get_frame(self):
        n = int(self.cc.get("render_updates", 3))
        if not self._warm:
            n += int(self.cc.get("warmup_updates", 6))
            self._warm = True
        for _ in range(n):
            self.rep.orchestrator.step(rt_subframes=int(self.cc.get("rt_subframes", 1)), delta_time=0.0)
        rgb = np.asarray(self.a_rgb.get_data())[:, :, :3].astype(np.uint8)
        dep = np.asarray(self.a_dep.get_data(), dtype=np.float32)
        dep = np.where(np.isfinite(dep), dep, 0.0).astype(np.float32)
        return rgb, dep, self.K.copy()

    def project_base(self, pts_base) -> np.ndarray:
        """Base-frame points -> pixel (u, v) with the OpenCV model (verification helper)."""
        P = np.asarray(pts_base, float).reshape(-1, 3)
        Tcb = np.linalg.inv(self.T_base_camera)
        pc = P @ Tcb[:3, :3].T + Tcb[:3, 3]
        uv = pc[:, :2] / pc[:, 2:3]
        return uv * [self.K[0, 0], self.K[1, 1]] + [self.K[0, 2], self.K[1, 2]]

    def save_frame(self, path: str, rgb=None):
        import cv2

        if rgb is None:
            rgb, _, _ = self.get_frame()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        cv2.imwrite(path, rgb[:, :, ::-1])
        return path

    def info(self) -> dict:
        return {"prim": self.path, "source": self.source, "resolution": [self.W, self.H], "K": self.K.tolist(),
                "T_base_camera": self.T_base_camera.tolist(), "T_world_camera": self.T_world_camera.tolist(),
                "scene_prim_loaded": self.scene_prim_loaded, "scene_prim_rigid": self.scene_prim_rigid}

    def close(self) -> None:
        try:
            self.a_rgb.detach()
            self.a_dep.detach()
        except Exception:  # noqa: BLE001
            pass
