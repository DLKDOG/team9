"""NumPy forward / inverse kinematics of the E0509 arm (robot base frame -> link_6 -> TCP).

Port of ``isaaclab_push/kinematics.py`` (same joint table, copied from the robot USD joint frames:
UsdPhysics localPos0/localRot0, every arm joint rotates about its local +Z). Pure numpy so that it runs
in any interpreter (no torch / Isaac import). Verified against the PhysX link_6 pose in
``scripts/sim_twin_smoke.py``.
"""

from __future__ import annotations

import math

import numpy as np

# (lp0 xyz, lr0 wxyz) of joint_1..joint_6 in the parent link frame
_JOINTS = [
    ((0.0, 0.0, 0.2045), (1.0, 0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (0.49999821186065674, -0.500001847743988, -0.5, -0.5)),
    ((0.373, 0.0, 0.0), (0.7071055173873901, 0.0, 0.0, 0.7071080803871155)),
    ((0.0, -0.373, 0.0), (0.7071055173873901, 0.7071080803871155, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (0.7071055173873901, -0.7071080803871155, 0.0, 0.0)),
    ((0.0, -0.1725, 0.0), (0.7071055173873901, 0.7071080803871155, 0.0, 0.0)),
]


def _q2m(q):
    w, x, y, z = q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


_P0 = np.array([j[0] for j in _JOINTS], dtype=float)
_R0 = np.array([_q2m(j[1]) for j in _JOINTS], dtype=float)


def _rz(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_err_vec(R, R_des):
    """Orientation error vector (axis * angle, base frame) that rotates R onto R_des."""
    Re = R_des @ R.T
    c = np.clip((np.trace(Re) - 1.0) * 0.5, -1.0, 1.0)
    ang = math.acos(c)
    v = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    s = math.sin(ang)
    if s < 1e-9:
        if ang < 1e-6:
            return 0.5 * v
        # 180 deg: axis from the symmetric part
        M = (Re + np.eye(3)) * 0.5
        axis = np.sqrt(np.clip(np.diag(M), 0.0, None))
        i = int(np.argmax(axis))
        axis[i] = max(axis[i], 1e-9)
        for j in range(3):
            if j != i:
                axis[j] = M[i, j] / axis[i]
        return axis / np.linalg.norm(axis) * ang
    return v * (ang / (2.0 * s))


def rot_angle(R, R_des):
    return math.acos(np.clip((np.trace(R_des @ R.T) - 1.0) * 0.5, -1.0, 1.0))


class E0509Kinematics:
    def __init__(self, tcp_offset=(0.0, 0.0, 0.1248313), q_lo=None, q_hi=None):
        self.tcp_offset = np.asarray(tcp_offset, dtype=float)
        self.q_lo = None if q_lo is None else np.asarray(q_lo, float)
        self.q_hi = None if q_hi is None else np.asarray(q_hi, float)

    def fk_all(self, q):
        """-> tcp (3,), R6 (3,3), link6 origin (3,), joint origins (6,3), joint axes (6,3)."""
        R = np.eye(3)
        p = np.zeros(3)
        origins, axes = np.zeros((6, 3)), np.zeros((6, 3))
        for i in range(6):
            p = p + R @ _P0[i]
            R = R @ _R0[i]
            origins[i], axes[i] = p, R[:, 2]
            R = R @ _rz(float(q[i]))
        tcp = p + R @ self.tcp_offset
        return tcp, R, p, origins, axes

    def fk(self, q):
        tcp, R, _, _, _ = self.fk_all(q)
        return tcp, R

    def jacobian(self, q):
        tcp, R, _, o, a = self.fk_all(q)
        Jv = np.cross(a, tcp[None, :] - o)  # (6,3)
        return np.vstack([Jv.T, a.T]), tcp, R  # (6,6)

    def dls(self, J, v, lam=0.01):
        return J.T @ np.linalg.solve(J @ J.T + (lam ** 2) * np.eye(6), v)

    def ik(self, p_des, R_des, q_seed, iters=100, lam=0.01, pos_tol=1e-5, rot_tol=1e-4, max_dq=0.3):
        """Damped-least-squares pose IK from q_seed. Returns (q, pos_err [m], rot_err [rad])."""
        q = np.array(q_seed, dtype=float)
        for _ in range(iters):
            J, tcp, R = self.jacobian(q)
            e = np.concatenate([p_des - tcp, rot_err_vec(R, R_des)])
            if np.linalg.norm(e[:3]) < pos_tol and np.linalg.norm(e[3:]) < rot_tol:
                break
            dq = self.dls(J, e, lam)
            m = np.max(np.abs(dq))
            if m > max_dq:
                dq *= max_dq / m
            q = q + dq
            if self.q_lo is not None:
                q = np.clip(q, self.q_lo, self.q_hi)
        tcp, R = self.fk(q)
        return q, float(np.linalg.norm(p_des - tcp)), float(rot_angle(R, R_des))


def tool_push_R(yaw, pitch):
    """Pushing tool orientation (same as isaaclab_push.kinematics.tool_down_R).

    R = Rz(yaw) @ Ry(-pitch) @ Rx(pi): link_6 +z points down (tilted by `pitch` so the fingertip leads
    along +x(yaw)), link_6 +x -> (cos yaw, sin yaw) horizontal = push direction (wide face normal).
    """
    c, s = math.cos(yaw), math.sin(yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    cp, sp = math.cos(pitch), math.sin(pitch)
    Ry = np.array([[cp, 0, -sp], [0, 1.0, 0], [sp, 0, cp]])
    Rx = np.diag([1.0, -1.0, -1.0])
    return Rz @ Ry @ Rx
