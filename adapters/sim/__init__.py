"""Isaac Sim 6.2 headless digital twin adapters (owner: sim-twin).

Usage (Isaac Sim python only; SimTwin must be created before any omni/pxr import):

    from adapters.sim import build_sim
    sim = build_sim()                 # or build_sim(overrides={"physics_dt": 1/120})
    sim.robot.move_to(pose, 0.05)     # RobotInterface (base frame, Doosan ZYZ deg)
    ws = sim.world.get_world_state()  # WorldStateProvider (ground truth)
    hooks = sim.world                 # Rule Monitor GT hooks (get_contact_events / get_current_contacts / get_object_poses)
    rgb, depth, K = sim.camera.get_frame(); sim.camera.T_base_camera
    sim.close()

Imports are lazy so that `import adapters.sim` works outside Isaac Sim (e.g. unit tests).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["SimStack", "build_sim", "load_sim_twin_cfg", "SimTwin", "SimRobot", "SimWorld", "SimCamera",
           "SimPusherTool"]


def __getattr__(name):
    if name in ("SimTwin", "load_sim_twin_cfg"):
        from . import twin
        return getattr(twin, name)
    if name == "SimRobot":
        from .sim_robot import SimRobot
        return SimRobot
    if name == "SimWorld":
        from .sim_world import SimWorld
        return SimWorld
    if name == "SimCamera":
        from .sim_camera import SimCamera
        return SimCamera
    if name in ("SimPusherTool", "SimGripper"):
        from .sim_gripper import SimPusherTool
        return SimPusherTool
    raise AttributeError(name)


@dataclass
class SimStack:
    twin: Any
    robot: Any
    world: Any
    tool: Any
    camera: Any = None

    @property
    def gt_hooks(self):
        return self.world

    def close(self):
        if self.camera is not None:
            self.camera.close()
        self.twin.close()


def build_sim(cfg: dict | str | None = None, overrides: dict | None = None, camera: bool = True, app=None,
              log_fn=None) -> SimStack:
    """Start the headless app, open the v2 scene and build robot / world / pusher tool / camera adapters."""
    from .sim_camera import SimCamera
    from .sim_gripper import SimPusherTool
    from .sim_robot import SimRobot
    from .sim_world import SimWorld
    from .twin import SimTwin

    tw = SimTwin(cfg, overrides, app=app, log_fn=log_fn)
    robot = SimRobot(tw)
    tool = SimPusherTool(tw)
    world = SimWorld(tw, robot, tool)
    cam = None
    if camera:
        try:
            cam = SimCamera(tw)
        except Exception as e:  # noqa: BLE001
            tw.log(f"camera setup failed ({type(e).__name__}: {e}); continuing without camera")
    world.apply_layout(world.reference_layout())
    robot.connect()
    tool.connect()
    return SimStack(tw, robot, world, tool, cam)
