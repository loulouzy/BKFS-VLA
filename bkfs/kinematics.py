"""Generic 6-DoF Dual-Arm URDF Kinematics & Damped Gauss-Newton (NumPy + PyTorch).

Supports arbitrary dual-arm 6-DoF kinematic chains parsed directly from standard URDF files
(including non-zero static link rotations, arbitrary unit joint rotation axes, world base
transforms, 3D TCP offsets, and per-joint limits with safety insets).

Also provides the ``AlohaAgileXKinematics`` preset for RoboTwin 2.0's ``aloha-agilex``
(AgileX ARX5) embodiment.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Sequence
import xml.etree.ElementTree as ET

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover - optional torch dependency
    torch = None


# RoboTwin 2.0 default `aloha-agilex` world placement and joint limits
ALOHA_TCP_OFFSET = np.array([0.12, 0.0, 0.0], dtype=np.float64)
ALOHA_WORLD_POS = np.array([0.0, -0.65, 0.0], dtype=np.float64)
ALOHA_WORLD_QUAT_WXYZ = np.array([np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)], dtype=np.float64)
ALOHA_JOINT_LOWER = np.array([-3.10, -0.15, -0.15, -2.20, -1.80, -3.14], dtype=np.float64)
ALOHA_JOINT_UPPER = np.array([3.10, 3.20, 3.10, 2.20, 1.80, 3.14], dtype=np.float64)


def rpy_to_matrix(rpy: Sequence[float]) -> np.ndarray:
    """Convert URDF intrinsic ZYX / extrinsic XYZ roll-pitch-yaw angles (rad) to a 3x3 matrix."""
    r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    return rz @ ry @ rx


def quat_wxyz_to_matrix(q: Sequence[float]) -> np.ndarray:
    """Convert scalar-first quaternion ``[w, x, y, z]`` to a 3x3 rotation matrix."""
    arr = np.asarray(q, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = arr / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rodrigues_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation matrix for a unit axis ``[3]`` and scalar angle (rad)."""
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    omc = 1.0 - c
    ax, ay, az = float(axis[0]), float(axis[1]), float(axis[2])
    return np.array(
        [
            [c + ax * ax * omc, ax * ay * omc - az * s, ax * az * omc + ay * s],
            [ay * ax * omc + az * s, c + ay * ay * omc, ay * az * omc - ax * s],
            [az * ax * omc - ay * s, az * ay * omc + ax * s, c + az * az * omc],
        ],
        dtype=np.float64,
    )


def rodrigues_matrix_batch(axis: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Vectorized Rodrigues rotation matrix for fixed unit axis ``[3]`` and ``angles [N]``."""
    c = np.cos(angles)
    s = np.sin(angles)
    omc = 1.0 - c
    ax, ay, az = float(axis[0]), float(axis[1]), float(axis[2])
    out = np.empty((len(angles), 3, 3), dtype=np.float64)
    out[:, 0, 0] = c + ax * ax * omc
    out[:, 0, 1] = ax * ay * omc - az * s
    out[:, 0, 2] = ax * az * omc + ay * s
    out[:, 1, 0] = ay * ax * omc + az * s
    out[:, 1, 1] = c + ay * ay * omc
    out[:, 1, 2] = ay * az * omc - ax * s
    out[:, 2, 0] = az * ax * omc - ay * s
    out[:, 2, 1] = az * ay * omc + ax * s
    out[:, 2, 2] = c + az * az * omc
    return out


@dataclass(frozen=True)
class ArmChainData:
    """Kinematic parameters for a single 6-DoF revolute arm in world coordinates."""

    base_pos_w: np.ndarray        # [3]
    base_rot_w: np.ndarray        # [3, 3]
    link_xyz: np.ndarray          # [6, 3]
    link_rot: np.ndarray          # [6, 3, 3]
    joint_axes: np.ndarray        # [6, 3] unit vectors in each joint's local frame
    tcp_offset: np.ndarray        # [3] in link-6 frame
    q_min: np.ndarray             # [6]
    q_max: np.ndarray             # [6]

    def __post_init__(self) -> None:
        if self.link_xyz.shape != (6, 3):
            raise ValueError(f"Expected link_xyz shape (6, 3), got {self.link_xyz.shape}")
        if self.link_rot.shape != (6, 3, 3):
            raise ValueError(f"Expected link_rot shape (6, 3, 3), got {self.link_rot.shape}")
        if self.joint_axes.shape != (6, 3):
            raise ValueError(f"Expected joint_axes shape (6, 3), got {self.joint_axes.shape}")

    def pack_constants_f32(self) -> np.ndarray:
        """Pack all arm constants into a flat ``float32[117]`` buffer for Triton / C++ solvers.

        Layout:
          [0:3]     base_pos_w
          [3:12]    base_rot_w (row-major)
          [12:30]   link_xyz (6 x 3)
          [30:84]   link_rot (6 x 9, row-major)
          [84:102]  joint_axes (6 x 3)
          [102:105] tcp_offset
          [105:111] q_min
          [111:117] q_max
        """
        return np.concatenate(
            [
                self.base_pos_w.reshape(3),
                self.base_rot_w.reshape(9),
                self.link_xyz.reshape(18),
                self.link_rot.reshape(54),
                self.joint_axes.reshape(18),
                self.tcp_offset.reshape(3),
                self.q_min.reshape(6),
                self.q_max.reshape(6),
            ]
        ).astype(np.float32)


def _parse_origin(j_elem: ET.Element) -> tuple[np.ndarray, np.ndarray]:
    org = j_elem.find("origin")
    if org is None:
        return np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64)
    xyz = np.fromstring(org.get("xyz", "0 0 0"), sep=" ", dtype=np.float64)
    rpy = [float(v) for v in org.get("rpy", "0 0 0").split()]
    return xyz, rpy_to_matrix(rpy)


def _parse_axis(j_elem: ET.Element) -> np.ndarray:
    ax = j_elem.find("axis")
    vec = (
        np.fromstring(ax.get("xyz", "0 0 1"), sep=" ", dtype=np.float64)
        if ax is not None
        else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    )
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-12)


def _parse_limits(j_elem: ET.Element, default_lo: float = -3.14, default_hi: float = 3.14) -> tuple[float, float]:
    lim = j_elem.find("limit")
    if lim is None:
        return default_lo, default_hi
    lo = float(lim.get("lower", str(default_lo)))
    hi = float(lim.get("upper", str(default_hi)))
    if hi <= lo:
        return default_lo, default_hi
    return lo, hi


class DualArmURDFKinematics:
    """Exact world-frame dual-arm analytical FK, positional Jacobian, and DGN solver (NumPy)."""

    def __init__(self, left_chain: ArmChainData, right_chain: ArmChainData):
        self.chains: dict[str, ArmChainData] = {
            "left": left_chain,
            "right": right_chain,
        }

    @classmethod
    def from_urdf(
        cls,
        urdf_path: str | Path,
        *,
        left_joint_names: Sequence[str],
        right_joint_names: Sequence[str],
        left_base_joints: Sequence[str] = (),
        right_base_joints: Sequence[str] = (),
        world_pos: Sequence[float] = (0.0, 0.0, 0.0),
        world_quat_wxyz: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        tcp_offset: Sequence[float] = (0.0, 0.0, 0.0),
        q_min_override: Sequence[float] | None = None,
        q_max_override: Sequence[float] | None = None,
    ) -> "DualArmURDFKinematics":
        """Parse a dual-arm 6-DoF kinematic model from an arbitrary URDF file."""
        if len(left_joint_names) != 6 or len(right_joint_names) != 6:
            raise ValueError("BKFS currently expects 6 revolute joints per arm.")

        root = ET.parse(Path(urdf_path)).getroot()
        joints = {j.get("name"): j for j in root.findall("joint")}
        r_w = quat_wxyz_to_matrix(world_quat_wxyz)
        p_w = np.asarray(world_pos, dtype=np.float64)
        tcp = np.asarray(tcp_offset, dtype=np.float64)

        def _build_arm(base_jnames: Sequence[str], jnames: Sequence[str]) -> ArmChainData:
            bp = p_w.copy()
            br = r_w.copy()
            for bj in base_jnames:
                if bj not in joints:
                    raise KeyError(f"Base joint '{bj}' not found in {urdf_path}")
                b_xyz, b_rot = _parse_origin(joints[bj])
                bp = bp + br @ b_xyz
                br = br @ b_rot

            l_xyz = np.zeros((6, 3), dtype=np.float64)
            l_rot = np.zeros((6, 3, 3), dtype=np.float64)
            axes = np.zeros((6, 3), dtype=np.float64)
            q_lo = np.zeros(6, dtype=np.float64)
            q_hi = np.zeros(6, dtype=np.float64)

            for k, jn in enumerate(jnames):
                if jn not in joints:
                    raise KeyError(f"Joint '{jn}' not found in {urdf_path}")
                je = joints[jn]
                xyz_k, rot_k = _parse_origin(je)
                l_xyz[k] = xyz_k
                l_rot[k] = rot_k
                axes[k] = _parse_axis(je)
                q_lo[k], q_hi[k] = _parse_limits(je)

            if q_min_override is not None:
                q_lo = np.asarray(q_min_override, dtype=np.float64).copy()
            if q_max_override is not None:
                q_hi = np.asarray(q_max_override, dtype=np.float64).copy()

            return ArmChainData(
                base_pos_w=bp,
                base_rot_w=br,
                link_xyz=l_xyz,
                link_rot=l_rot,
                joint_axes=axes,
                tcp_offset=tcp.copy(),
                q_min=q_lo,
                q_max=q_hi,
            )

        return cls(
            _build_arm(left_base_joints, left_joint_names),
            _build_arm(right_base_joints, right_joint_names),
        )

    def limits(self, side: str, *, inset: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(q_min + inset, q_max - inset)`` for ``side`` in ``{'left', 'right'}``."""
        ch = self.chains[side]
        return ch.q_min + inset, ch.q_max - inset

    def fk_and_pos_jacobian(self, side: str, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(p_tcp_world [3], R_ee_world [3, 3], J_pos [3, 6])``."""
        ch = self.chains[side]
        p = ch.base_pos_w.copy()
        r = ch.base_rot_w.copy()
        j_pos = np.empty((6, 3), dtype=np.float64)
        j_ax = np.empty((6, 3), dtype=np.float64)
        for k in range(6):
            p = p + r @ ch.link_xyz[k]
            r = r @ ch.link_rot[k]
            j_pos[k] = p
            j_ax[k] = r @ ch.joint_axes[k]
            r = r @ rodrigues_matrix(ch.joint_axes[k], float(q[k]))
        p_tcp = p + r @ ch.tcp_offset
        jac = np.empty((3, 6), dtype=np.float64)
        for k in range(6):
            jac[:, k] = np.cross(j_ax[k], p_tcp - j_pos[k])
        return p_tcp, r, jac

    def fk_and_pos_jacobian_batch(self, side: str, q_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized batch FK & positional Jacobian: ``q_batch [N, 6]`` -> ``(p [N, 3], J [N, 3, 6])``."""
        ch = self.chains[side]
        q_arr = np.asarray(q_batch, dtype=np.float64)
        n = q_arr.shape[0]
        p = np.broadcast_to(ch.base_pos_w, (n, 3)).copy()
        r = np.broadcast_to(ch.base_rot_w, (n, 3, 3)).copy()
        j_pos = np.empty((n, 6, 3), dtype=np.float64)
        j_ax = np.empty((n, 6, 3), dtype=np.float64)
        for k in range(6):
            p = p + np.einsum("nij,j->ni", r, ch.link_xyz[k])
            r = r @ ch.link_rot[k]
            j_pos[:, k] = p
            j_ax[:, k] = np.einsum("nij,j->ni", r, ch.joint_axes[k])
            r = r @ rodrigues_matrix_batch(ch.joint_axes[k], q_arr[:, k])
        p_tcp = p + np.einsum("nij,j->ni", r, ch.tcp_offset)
        diff = p_tcp[:, None, :] - j_pos
        jac = np.cross(j_ax, diff).transpose(0, 2, 1)  # [N, 3, 6]
        return p_tcp, jac

    def single_arm_dgn_batch(
        self,
        side: str,
        q_batch: np.ndarray,
        p_des_batch: np.ndarray,
        *,
        damping: float = 1.5e-2,
        max_dq: float = 0.25,
        joint_inset: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """One vectorized Damped Gauss-Newton step for a single arm: ``(dq [N, 6], err_m [N])``."""
        p, j = self.fk_and_pos_jacobian_batch(side, q_batch)
        err = p_des_batch - p
        a = np.einsum("nik,njk->nij", j, j)
        a[:, 0, 0] += damping
        a[:, 1, 1] += damping
        a[:, 2, 2] += damping
        y = np.linalg.solve(a, err[..., None])[..., 0]
        dq = np.einsum("nik,ni->nk", j, y)
        dq = np.clip(dq, -max_dq, max_dq)
        lo, hi = self.limits(side, inset=joint_inset)
        q_next = np.clip(q_batch + dq, lo[None, :], hi[None, :])
        return q_next - q_batch, np.linalg.norm(err, axis=-1)

    def bimanual_relative_dgn_batch(
        self,
        ql_batch: np.ndarray,
        qr_batch: np.ndarray,
        rel_des_batch: np.ndarray,
        *,
        left_mobility: float = 0.5,
        right_mobility: float = 0.5,
        damping: float = 1.5e-2,
        max_dq: float = 0.25,
        joint_inset: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One 12-DoF mobility-weighted DGN step enforcing ``p_L - p_R = rel_des``."""
        pl, jl = self.fk_and_pos_jacobian_batch("left", ql_batch)
        pr, jr = self.fk_and_pos_jacobian_batch("right", qr_batch)
        err = rel_des_batch - (pl - pr)
        a = (
            left_mobility * np.einsum("nik,njk->nij", jl, jl)
            + right_mobility * np.einsum("nik,njk->nij", jr, jr)
        )
        a[:, 0, 0] += damping
        a[:, 1, 1] += damping
        a[:, 2, 2] += damping
        y = np.linalg.solve(a, err[..., None])[..., 0]
        dql = np.clip(left_mobility * np.einsum("nik,ni->nk", jl, y), -max_dq, max_dq)
        dqr = np.clip(-right_mobility * np.einsum("nik,ni->nk", jr, y), -max_dq, max_dq)
        lo_l, hi_l = self.limits("left", inset=joint_inset)
        lo_r, hi_r = self.limits("right", inset=joint_inset)
        ql_next = np.clip(ql_batch + dql, lo_l[None, :], hi_l[None, :])
        qr_next = np.clip(qr_batch + dqr, lo_r[None, :], hi_r[None, :])
        return ql_next - ql_batch, qr_next - qr_batch, np.linalg.norm(err, axis=-1)


def resolve_aloha_urdf(urdf_path: str | Path | None = None, robotwin_root: str | Path | None = None) -> Path:
    """Resolve RoboTwin 2.0's ``aloha-agilex`` URDF from explicit argument or ``ROBOTWIN_ROOT``."""
    if urdf_path is not None:
        path = Path(urdf_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Aloha-AgileX URDF not found: {path}")
        return path
    root = robotwin_root or os.environ.get("ROBOTWIN_ROOT")
    if root:
        cand = Path(root).expanduser().resolve() / "assets/embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf"
        if cand.is_file():
            return cand
        raise FileNotFoundError(f"Aloha-AgileX URDF not found under ROBOTWIN_ROOT: {cand}")
    raise FileNotFoundError(
        "Provide `urdf_path`, `robotwin_root`, or set the `ROBOTWIN_ROOT` environment variable "
        "pointing to your RoboTwin 2.0 checkout."
    )


class AlohaAgileXKinematics(DualArmURDFKinematics):
    """Exact world-frame dual-arm kinematics for RoboTwin 2.0's ``aloha-agilex`` (ARX5) robot."""

    def __init__(
        self,
        urdf_path: str | Path | None = None,
        *,
        robotwin_root: str | Path | None = None,
        world_pos: np.ndarray = ALOHA_WORLD_POS,
        world_quat_wxyz: np.ndarray = ALOHA_WORLD_QUAT_WXYZ,
        tcp_offset: np.ndarray = ALOHA_TCP_OFFSET,
    ):
        resolved = resolve_aloha_urdf(urdf_path=urdf_path, robotwin_root=robotwin_root)
        self.urdf_path = resolved
        parsed = DualArmURDFKinematics.from_urdf(
            resolved,
            left_base_joints=("fl_base_joint",),
            right_base_joints=("fr_base_joint",),
            left_joint_names=tuple(f"fl_joint{k + 1}" for k in range(6)),
            right_joint_names=tuple(f"fr_joint{k + 1}" for k in range(6)),
            world_pos=world_pos,
            world_quat_wxyz=world_quat_wxyz,
            tcp_offset=tcp_offset,
            q_min_override=ALOHA_JOINT_LOWER,
            q_max_override=ALOHA_JOINT_UPPER,
        )
        super().__init__(parsed.chains["left"], parsed.chains["right"])


class TorchDualArmKinematics:
    """Vectorized PyTorch FK, positional Jacobian, and DGN solver (CPU & CUDA fallback/reference)."""

    def __init__(self, kin: DualArmURDFKinematics, device: "torch.device | str"):
        if torch is None:
            raise RuntimeError("PyTorch is required for TorchDualArmKinematics.")
        self.kin = kin
        self.device = torch.device(device)
        self._buf: dict[str, dict[str, "torch.Tensor"]] = {}
        for side in ("left", "right"):
            ch = kin.chains[side]
            self._buf[side] = {
                "base_pos": torch.tensor(ch.base_pos_w, dtype=torch.float32, device=self.device),
                "base_rot": torch.tensor(ch.base_rot_w, dtype=torch.float32, device=self.device),
                "link_xyz": torch.tensor(ch.link_xyz, dtype=torch.float32, device=self.device),
                "link_rot": torch.tensor(ch.link_rot, dtype=torch.float32, device=self.device),
                "axes": torch.tensor(ch.joint_axes, dtype=torch.float32, device=self.device),
                "tcp": torch.tensor(ch.tcp_offset, dtype=torch.float32, device=self.device),
                "q_min": torch.tensor(ch.q_min, dtype=torch.float32, device=self.device),
                "q_max": torch.tensor(ch.q_max, dtype=torch.float32, device=self.device),
            }

    @staticmethod
    def _rodrigues_torch(axis: "torch.Tensor", angles: "torch.Tensor") -> "torch.Tensor":
        c = torch.cos(angles)
        s = torch.sin(angles)
        omc = 1.0 - c
        ax, ay, az = axis[0], axis[1], axis[2]
        r0 = torch.stack([c + ax * ax * omc, ax * ay * omc - az * s, ax * az * omc + ay * s], dim=-1)
        r1 = torch.stack([ay * ax * omc + az * s, c + ay * ay * omc, ay * az * omc - ax * s], dim=-1)
        r2 = torch.stack([az * ax * omc - ay * s, az * ay * omc + ax * s, c + az * az * omc], dim=-1)
        return torch.stack([r0, r1, r2], dim=-2)

    @staticmethod
    def _solve_spd3(a: "torch.Tensor", err: "torch.Tensor") -> "torch.Tensor":
        a00, a01, a02 = a[..., 0, 0], a[..., 0, 1], a[..., 0, 2]
        a11, a12, a22 = a[..., 1, 1], a[..., 1, 2], a[..., 2, 2]
        c00 = a11 * a22 - a12 * a12
        c01 = a02 * a12 - a01 * a22
        c02 = a01 * a12 - a02 * a11
        c11 = a00 * a22 - a02 * a02
        c12 = a01 * a02 - a00 * a12
        c22 = a00 * a11 - a01 * a01
        inv_det = 1.0 / (a00 * c00 + a01 * c01 + a02 * c02 + 1e-12)
        ex, ey, ez = err[..., 0], err[..., 1], err[..., 2]
        yx = (c00 * ex + c01 * ey + c02 * ez) * inv_det
        yy = (c01 * ex + c11 * ey + c12 * ez) * inv_det
        yz = (c02 * ex + c12 * ey + c22 * ez) * inv_det
        return torch.stack([yx, yy, yz], dim=-1)

    def fk_and_pos_jacobian(self, side: str, q: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
        """Return ``(p_tcp [..., 3], J_pos [..., 3, 6])`` for arbitrary batch shape ``[..., 6]``."""
        b = self._buf[side]
        lead = q.shape[:-1]
        p = b["base_pos"].expand(*lead, 3).clone()
        r = b["base_rot"].expand(*lead, 3, 3).clone()
        j_pos_list = []
        j_ax_list = []
        for k in range(6):
            p = p + torch.matmul(r, b["link_xyz"][k])
            r = torch.matmul(r, b["link_rot"][k])
            j_pos_list.append(p)
            j_ax_list.append(torch.matmul(r, b["axes"][k]))
            r = torch.matmul(r, self._rodrigues_torch(b["axes"][k], q[..., k]))
        p_tcp = p + torch.matmul(r, b["tcp"])
        j_pos = torch.stack(j_pos_list, dim=-2)  # [..., 6, 3]
        j_ax = torch.stack(j_ax_list, dim=-2)    # [..., 6, 3]
        jac = torch.cross(j_ax, p_tcp.unsqueeze(-2) - j_pos, dim=-1).transpose(-1, -2)  # [..., 3, 6]
        return p_tcp, jac

    def project_single_arm(
        self,
        side: str,
        q_in: "torch.Tensor",
        ref_3d: "torch.Tensor",
        w_ramp: "torch.Tensor",
        *,
        gain_alpha: float = 1.0,
        damping: float = 1.5e-2,
        max_dq: float = 0.25,
        n_inner: int = 4,
        joint_inset: float = 0.0,
    ) -> "torch.Tensor":
        b = self._buf[side]
        lo = b["q_min"] + joint_inset
        hi = b["q_max"] - joint_inset
        q_orig = q_in.float()
        q = q_orig.clone()
        ref = ref_3d.float()
        eye3 = torch.eye(3, dtype=torch.float32, device=q.device) * damping
        for _ in range(int(n_inner)):
            p, j = self.fk_and_pos_jacobian(side, q)
            err = ref - p
            a = torch.matmul(j, j.transpose(-1, -2)) + eye3
            y = self._solve_spd3(a, err)
            dq = torch.matmul(j.transpose(-1, -2), y.unsqueeze(-1)).squeeze(-1)
            dq = torch.clamp(dq, -max_dq, max_dq)
            q = torch.clamp(q + dq, lo, hi)
        blend = float(gain_alpha) * w_ramp.float()
        return torch.clamp(q_orig + blend * (q - q_orig), lo, hi)

    def project_bimanual_relative(
        self,
        ql_in: "torch.Tensor",
        qr_in: "torch.Tensor",
        ref_3d: "torch.Tensor",
        w_ramp: "torch.Tensor",
        *,
        gain: float = 1.0,
        left_mobility: float = 0.5,
        right_mobility: float = 0.5,
        damping: float = 1.5e-2,
        max_dq: float = 0.25,
        n_inner: int = 4,
        joint_inset: float = 0.0,
    ) -> tuple["torch.Tensor", "torch.Tensor"]:
        lo_l = self._buf["left"]["q_min"] + joint_inset
        hi_l = self._buf["left"]["q_max"] - joint_inset
        lo_r = self._buf["right"]["q_min"] + joint_inset
        hi_r = self._buf["right"]["q_max"] - joint_inset
        ql_o = ql_in.float()
        qr_o = qr_in.float()
        ql = ql_o.clone()
        qr = qr_o.clone()
        ref = ref_3d.float()
        eye3 = torch.eye(3, dtype=torch.float32, device=ql.device) * damping
        for _ in range(int(n_inner)):
            pl, jl = self.fk_and_pos_jacobian("left", ql)
            pr, jr = self.fk_and_pos_jacobian("right", qr)
            err = ref - (pl - pr)
            a = (
                float(left_mobility) * torch.matmul(jl, jl.transpose(-1, -2))
                + float(right_mobility) * torch.matmul(jr, jr.transpose(-1, -2))
                + eye3
            )
            y = self._solve_spd3(a, err)
            dql = torch.clamp(
                float(left_mobility) * torch.matmul(jl.transpose(-1, -2), y.unsqueeze(-1)).squeeze(-1),
                -max_dq,
                max_dq,
            )
            dqr = torch.clamp(
                -float(right_mobility) * torch.matmul(jr.transpose(-1, -2), y.unsqueeze(-1)).squeeze(-1),
                -max_dq,
                max_dq,
            )
            ql = torch.clamp(ql + dql, lo_l, hi_l)
            qr = torch.clamp(qr + dqr, lo_r, hi_r)
        blend = float(gain) * w_ramp.float()
        return (
            torch.clamp(ql_o + blend * (ql - ql_o), lo_l, hi_l),
            torch.clamp(qr_o + blend * (qr - qr_o), lo_r, hi_r),
        )
