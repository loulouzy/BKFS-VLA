"""Register-Resident Single-Kernel Triton GPU Solvers for BKFS.

Fuses 6-DoF / 12-DoF analytical URDF forward kinematics, world-frame geometric Jacobians,
closed-form 3x3 SPD cofactor Damped Gauss-Newton solves, trust-region clamping, joint-limit
projection, and multi-iteration inner loops into ONE GPU kernel launch per flow step
(zero mid-loop CPU-GPU synchronization).

Provides:
  - ``TritonGenericDualArmDGN``: works on ANY 6-DoF dual-arm URDF parsed into
    ``DualArmURDFKinematics`` (arbitrary static link rotations, unit joint axes, TCP offsets).
  - ``TritonAlohaDGN``: specialized scalar-pinned kernel for RoboTwin 2.0's ``aloha-agilex``
    (AgileX ARX5) robot, matching our 600-rollout RoboTwin 2.0 benchmark bit-for-bit.

Both solvers gracefully fall back to ``TorchDualArmKinematics`` when running on CPU or when
Triton is not installed.
"""
from __future__ import annotations

import torch

from .kinematics import AlohaAgileXKinematics, DualArmURDFKinematics, TorchDualArmKinematics

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - optional GPU dependency
    triton = None
    tl = None
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:

    @triton.jit
    def _mat3_mul_vec(r00, r01, r02, r10, r11, r12, r20, r21, r22, vx, vy, vz):
        ox = r00 * vx + r01 * vy + r02 * vz
        oy = r10 * vx + r11 * vy + r12 * vz
        oz = r20 * vx + r21 * vy + r22 * vz
        return ox, oy, oz

    @triton.jit
    def _mat3_mul_mat3(
        a00, a01, a02, a10, a11, a12, a20, a21, a22,
        b00, b01, b02, b10, b11, b12, b20, b21, b22,
    ):
        c00 = a00 * b00 + a01 * b10 + a02 * b20
        c01 = a00 * b01 + a01 * b11 + a02 * b21
        c02 = a00 * b02 + a01 * b12 + a02 * b22
        c10 = a10 * b00 + a11 * b10 + a12 * b20
        c11 = a10 * b01 + a11 * b11 + a12 * b21
        c12 = a10 * b02 + a11 * b12 + a12 * b22
        c20 = a20 * b00 + a21 * b10 + a22 * b20
        c21 = a20 * b01 + a21 * b11 + a22 * b21
        c22 = a20 * b02 + a21 * b12 + a22 * b22
        return c00, c01, c02, c10, c11, c12, c20, c21, c22

    @triton.jit
    def _rodrigues_step(
        r00, r01, r02, r10, r11, r12, r20, r21, r22,
        px, py, pz,
        q,
        ox, oy, oz,
        s00, s01, s02, s10, s11, s12, s20, s21, s22,
        ax, ay, az,
    ):
        dx, dy, dz = _mat3_mul_vec(r00, r01, r02, r10, r11, r12, r20, r21, r22, ox, oy, oz)
        px = px + dx
        py = py + dy
        pz = pz + dz
        r00, r01, r02, r10, r11, r12, r20, r21, r22 = _mat3_mul_mat3(
            r00, r01, r02, r10, r11, r12, r20, r21, r22,
            s00, s01, s02, s10, s11, s12, s20, s21, s22,
        )
        jax, jay, jaz = _mat3_mul_vec(r00, r01, r02, r10, r11, r12, r20, r21, r22, ax, ay, az)
        c = tl.cos(q)
        s = tl.sin(q)
        omc = 1.0 - c
        m00 = c + ax * ax * omc
        m01 = ax * ay * omc - az * s
        m02 = ax * az * omc + ay * s
        m10 = ay * ax * omc + az * s
        m11 = c + ay * ay * omc
        m12 = ay * az * omc - ax * s
        m20 = az * ax * omc - ay * s
        m21 = az * ay * omc + ax * s
        m22 = c + az * az * omc
        r00, r01, r02, r10, r11, r12, r20, r21, r22 = _mat3_mul_mat3(
            r00, r01, r02, r10, r11, r12, r20, r21, r22,
            m00, m01, m02, m10, m11, m12, m20, m21, m22,
        )
        return r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, jax, jay, jaz

    @triton.jit
    def _solve_spd3(a00, a01, a02, a11, a12, a22, ex, ey, ez):
        c00 = a11 * a22 - a12 * a12
        c01 = a02 * a12 - a01 * a22
        c02 = a01 * a12 - a02 * a11
        c11 = a00 * a22 - a02 * a02
        c12 = a01 * a02 - a00 * a12
        c22 = a00 * a11 - a01 * a01
        inv_det = 1.0 / (a00 * c00 + a01 * c01 + a02 * c02 + 1e-12)
        yx = (c00 * ex + c01 * ey + c02 * ez) * inv_det
        yy = (c01 * ex + c11 * ey + c12 * ez) * inv_det
        yz = (c02 * ex + c12 * ey + c22 * ez) * inv_det
        return yx, yy, yz

    @triton.jit
    def _fk_jac_generic_arm(q0, q1, q2, q3, q4, q5, c_ptr):
        """Exact register-resident FK + 3x6 positional Jacobian from packed float32[117] arm constants."""
        px = tl.load(c_ptr + 0)
        py = tl.load(c_ptr + 1)
        pz = tl.load(c_ptr + 2)
        r00 = tl.load(c_ptr + 3);  r01 = tl.load(c_ptr + 4);  r02 = tl.load(c_ptr + 5)
        r10 = tl.load(c_ptr + 6);  r11 = tl.load(c_ptr + 7);  r12 = tl.load(c_ptr + 8)
        r20 = tl.load(c_ptr + 9);  r21 = tl.load(c_ptr + 10); r22 = tl.load(c_ptr + 11)

        # Joint 0
        r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, a0x, a0y, a0z = _rodrigues_step(
            r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, q0,
            tl.load(c_ptr + 12), tl.load(c_ptr + 13), tl.load(c_ptr + 14),
            tl.load(c_ptr + 30), tl.load(c_ptr + 31), tl.load(c_ptr + 32),
            tl.load(c_ptr + 33), tl.load(c_ptr + 34), tl.load(c_ptr + 35),
            tl.load(c_ptr + 36), tl.load(c_ptr + 37), tl.load(c_ptr + 38),
            tl.load(c_ptr + 84), tl.load(c_ptr + 85), tl.load(c_ptr + 86),
        )
        p0x, p0y, p0z = px, py, pz

        # Joint 1
        r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, a1x, a1y, a1z = _rodrigues_step(
            r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, q1,
            tl.load(c_ptr + 15), tl.load(c_ptr + 16), tl.load(c_ptr + 17),
            tl.load(c_ptr + 39), tl.load(c_ptr + 40), tl.load(c_ptr + 41),
            tl.load(c_ptr + 42), tl.load(c_ptr + 43), tl.load(c_ptr + 44),
            tl.load(c_ptr + 45), tl.load(c_ptr + 46), tl.load(c_ptr + 47),
            tl.load(c_ptr + 87), tl.load(c_ptr + 88), tl.load(c_ptr + 89),
        )
        p1x, p1y, p1z = px, py, pz

        # Joint 2
        r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, a2x, a2y, a2z = _rodrigues_step(
            r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, q2,
            tl.load(c_ptr + 18), tl.load(c_ptr + 19), tl.load(c_ptr + 20),
            tl.load(c_ptr + 48), tl.load(c_ptr + 49), tl.load(c_ptr + 50),
            tl.load(c_ptr + 51), tl.load(c_ptr + 52), tl.load(c_ptr + 53),
            tl.load(c_ptr + 54), tl.load(c_ptr + 55), tl.load(c_ptr + 56),
            tl.load(c_ptr + 90), tl.load(c_ptr + 91), tl.load(c_ptr + 92),
        )
        p2x, p2y, p2z = px, py, pz

        # Joint 3
        r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, a3x, a3y, a3z = _rodrigues_step(
            r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, q3,
            tl.load(c_ptr + 21), tl.load(c_ptr + 22), tl.load(c_ptr + 23),
            tl.load(c_ptr + 57), tl.load(c_ptr + 58), tl.load(c_ptr + 59),
            tl.load(c_ptr + 60), tl.load(c_ptr + 61), tl.load(c_ptr + 62),
            tl.load(c_ptr + 63), tl.load(c_ptr + 64), tl.load(c_ptr + 65),
            tl.load(c_ptr + 93), tl.load(c_ptr + 94), tl.load(c_ptr + 95),
        )
        p3x, p3y, p3z = px, py, pz

        # Joint 4
        r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, a4x, a4y, a4z = _rodrigues_step(
            r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, q4,
            tl.load(c_ptr + 24), tl.load(c_ptr + 25), tl.load(c_ptr + 26),
            tl.load(c_ptr + 66), tl.load(c_ptr + 67), tl.load(c_ptr + 68),
            tl.load(c_ptr + 69), tl.load(c_ptr + 70), tl.load(c_ptr + 71),
            tl.load(c_ptr + 72), tl.load(c_ptr + 73), tl.load(c_ptr + 74),
            tl.load(c_ptr + 96), tl.load(c_ptr + 97), tl.load(c_ptr + 98),
        )
        p4x, p4y, p4z = px, py, pz

        # Joint 5
        r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, a5x, a5y, a5z = _rodrigues_step(
            r00, r01, r02, r10, r11, r12, r20, r21, r22, px, py, pz, q5,
            tl.load(c_ptr + 27), tl.load(c_ptr + 28), tl.load(c_ptr + 29),
            tl.load(c_ptr + 75), tl.load(c_ptr + 76), tl.load(c_ptr + 77),
            tl.load(c_ptr + 78), tl.load(c_ptr + 79), tl.load(c_ptr + 80),
            tl.load(c_ptr + 81), tl.load(c_ptr + 82), tl.load(c_ptr + 83),
            tl.load(c_ptr + 99), tl.load(c_ptr + 100), tl.load(c_ptr + 101),
        )
        p5x, p5y, p5z = px, py, pz

        # TCP = p_ee + R_ee @ tcp_offset
        dtx, dty, dtz = _mat3_mul_vec(
            r00, r01, r02, r10, r11, r12, r20, r21, r22,
            tl.load(c_ptr + 102), tl.load(c_ptr + 103), tl.load(c_ptr + 104),
        )
        tx = px + dtx
        ty = py + dty
        tz = pz + dtz

        j0x = a0y * (tz - p0z) - a0z * (ty - p0y)
        j0y = a0z * (tx - p0x) - a0x * (tz - p0z)
        j0z = a0x * (ty - p0y) - a0y * (tx - p0x)

        j1x = a1y * (tz - p1z) - a1z * (ty - p1y)
        j1y = a1z * (tx - p1x) - a1x * (tz - p1z)
        j1z = a1x * (ty - p1y) - a1y * (tx - p1x)

        j2x = a2y * (tz - p2z) - a2z * (ty - p2y)
        j2y = a2z * (tx - p2x) - a2x * (tz - p2z)
        j2z = a2x * (ty - p2y) - a2y * (tx - p2x)

        j3x = a3y * (tz - p3z) - a3z * (ty - p3y)
        j3y = a3z * (tx - p3x) - a3x * (tz - p3z)
        j3z = a3x * (ty - p3y) - a3y * (tx - p3x)

        j4x = a4y * (tz - p4z) - a4z * (ty - p4y)
        j4y = a4z * (tx - p4x) - a4x * (tz - p4z)
        j4z = a4x * (ty - p4y) - a4y * (tx - p4x)

        j5x = a5y * (tz - p5z) - a5z * (ty - p5y)
        j5y = a5z * (tx - p5x) - a5x * (tz - p5z)
        j5z = a5x * (ty - p5y) - a5y * (tx - p5x)

        return (
            tx, ty, tz,
            j0x, j0y, j0z, j1x, j1y, j1z, j2x, j2y, j2z,
            j3x, j3y, j3z, j4x, j4y, j4z, j5x, j5y, j5z,
        )

    @triton.jit
    def _generic_single_arm_dgn_kernel(
        q_in_ptr, ref_ptr, w_ptr, c_ptr, q_out_ptr,
        n_total, n_free,
        gain_alpha, damping, max_dq, joint_inset,
        N_INNER: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        idx = pid * BLOCK + tl.arange(0, BLOCK)
        mask = idx < n_total
        step_idx = idx % n_free
        q_base = idx * 6
        r_base = step_idx * 3

        lo0 = tl.load(c_ptr + 105) + joint_inset; hi0 = tl.load(c_ptr + 111) - joint_inset
        lo1 = tl.load(c_ptr + 106) + joint_inset; hi1 = tl.load(c_ptr + 112) - joint_inset
        lo2 = tl.load(c_ptr + 107) + joint_inset; hi2 = tl.load(c_ptr + 113) - joint_inset
        lo3 = tl.load(c_ptr + 108) + joint_inset; hi3 = tl.load(c_ptr + 114) - joint_inset
        lo4 = tl.load(c_ptr + 109) + joint_inset; hi4 = tl.load(c_ptr + 115) - joint_inset
        lo5 = tl.load(c_ptr + 110) + joint_inset; hi5 = tl.load(c_ptr + 116) - joint_inset

        q0_o = tl.load(q_in_ptr + q_base + 0, mask=mask, other=0.0)
        q1_o = tl.load(q_in_ptr + q_base + 1, mask=mask, other=0.0)
        q2_o = tl.load(q_in_ptr + q_base + 2, mask=mask, other=0.0)
        q3_o = tl.load(q_in_ptr + q_base + 3, mask=mask, other=0.0)
        q4_o = tl.load(q_in_ptr + q_base + 4, mask=mask, other=0.0)
        q5_o = tl.load(q_in_ptr + q_base + 5, mask=mask, other=0.0)

        rx = tl.load(ref_ptr + r_base + 0, mask=mask, other=0.0)
        ry = tl.load(ref_ptr + r_base + 1, mask=mask, other=0.0)
        rz = tl.load(ref_ptr + r_base + 2, mask=mask, other=0.0)
        w = tl.load(w_ptr + step_idx, mask=mask, other=0.0)

        q0, q1, q2, q3, q4, q5 = q0_o, q1_o, q2_o, q3_o, q4_o, q5_o
        for _ in tl.static_range(N_INNER):
            (
                tx, ty, tz,
                j0x, j0y, j0z, j1x, j1y, j1z, j2x, j2y, j2z,
                j3x, j3y, j3z, j4x, j4y, j4z, j5x, j5y, j5z,
            ) = _fk_jac_generic_arm(q0, q1, q2, q3, q4, q5, c_ptr)
            ex, ey, ez = rx - tx, ry - ty, rz - tz
            a00 = j0x * j0x + j1x * j1x + j2x * j2x + j3x * j3x + j4x * j4x + j5x * j5x + damping
            a01 = j0x * j0y + j1x * j1y + j2x * j2y + j3x * j3y + j4x * j4y + j5x * j5y
            a02 = j0x * j0z + j1x * j1z + j2x * j2z + j3x * j3z + j4x * j4z + j5x * j5z
            a11 = j0y * j0y + j1y * j1y + j2y * j2y + j3y * j3y + j4y * j4y + j5y * j5y + damping
            a12 = j0y * j0z + j1y * j1z + j2y * j2z + j3y * j3z + j4y * j4z + j5y * j5z
            a22 = j0z * j0z + j1z * j1z + j2z * j2z + j3z * j3z + j4z * j4z + j5z * j5z + damping
            yx, yy, yz = _solve_spd3(a00, a01, a02, a11, a12, a22, ex, ey, ez)
            q0 = tl.minimum(tl.maximum(q0 + tl.minimum(tl.maximum(j0x * yx + j0y * yy + j0z * yz, -max_dq), max_dq), lo0), hi0)
            q1 = tl.minimum(tl.maximum(q1 + tl.minimum(tl.maximum(j1x * yx + j1y * yy + j1z * yz, -max_dq), max_dq), lo1), hi1)
            q2 = tl.minimum(tl.maximum(q2 + tl.minimum(tl.maximum(j2x * yx + j2y * yy + j2z * yz, -max_dq), max_dq), lo2), hi2)
            q3 = tl.minimum(tl.maximum(q3 + tl.minimum(tl.maximum(j3x * yx + j3y * yy + j3z * yz, -max_dq), max_dq), lo3), hi3)
            q4 = tl.minimum(tl.maximum(q4 + tl.minimum(tl.maximum(j4x * yx + j4y * yy + j4z * yz, -max_dq), max_dq), lo4), hi4)
            q5 = tl.minimum(tl.maximum(q5 + tl.minimum(tl.maximum(j5x * yx + j5y * yy + j5z * yz, -max_dq), max_dq), lo5), hi5)

        b = gain_alpha * w
        tl.store(q_out_ptr + q_base + 0, tl.minimum(tl.maximum(q0_o + b * (q0 - q0_o), lo0), hi0), mask=mask)
        tl.store(q_out_ptr + q_base + 1, tl.minimum(tl.maximum(q1_o + b * (q1 - q1_o), lo1), hi1), mask=mask)
        tl.store(q_out_ptr + q_base + 2, tl.minimum(tl.maximum(q2_o + b * (q2 - q2_o), lo2), hi2), mask=mask)
        tl.store(q_out_ptr + q_base + 3, tl.minimum(tl.maximum(q3_o + b * (q3 - q3_o), lo3), hi3), mask=mask)
        tl.store(q_out_ptr + q_base + 4, tl.minimum(tl.maximum(q4_o + b * (q4 - q4_o), lo4), hi4), mask=mask)
        tl.store(q_out_ptr + q_base + 5, tl.minimum(tl.maximum(q5_o + b * (q5 - q5_o), lo5), hi5), mask=mask)

    @triton.jit
    def _generic_bimanual_rel_dgn_kernel(
        ql_in_ptr, qr_in_ptr, ref_ptr, w_ptr, cl_ptr, cr_ptr, ql_out_ptr, qr_out_ptr,
        n_total, n_free,
        gain, left_mob, right_mob, damping, max_dq, joint_inset,
        N_INNER: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        idx = pid * BLOCK + tl.arange(0, BLOCK)
        mask = idx < n_total
        step_idx = idx % n_free
        q_base = idx * 6
        r_base = step_idx * 3

        lol0 = tl.load(cl_ptr + 105) + joint_inset; hil0 = tl.load(cl_ptr + 111) - joint_inset
        lol1 = tl.load(cl_ptr + 106) + joint_inset; hil1 = tl.load(cl_ptr + 112) - joint_inset
        lol2 = tl.load(cl_ptr + 107) + joint_inset; hil2 = tl.load(cl_ptr + 113) - joint_inset
        lol3 = tl.load(cl_ptr + 108) + joint_inset; hil3 = tl.load(cl_ptr + 114) - joint_inset
        lol4 = tl.load(cl_ptr + 109) + joint_inset; hil4 = tl.load(cl_ptr + 115) - joint_inset
        lol5 = tl.load(cl_ptr + 110) + joint_inset; hil5 = tl.load(cl_ptr + 116) - joint_inset

        lor0 = tl.load(cr_ptr + 105) + joint_inset; hir0 = tl.load(cr_ptr + 111) - joint_inset
        lor1 = tl.load(cr_ptr + 106) + joint_inset; hir1 = tl.load(cr_ptr + 112) - joint_inset
        lor2 = tl.load(cr_ptr + 107) + joint_inset; hir2 = tl.load(cr_ptr + 113) - joint_inset
        lor3 = tl.load(cr_ptr + 108) + joint_inset; hir3 = tl.load(cr_ptr + 114) - joint_inset
        lor4 = tl.load(cr_ptr + 109) + joint_inset; hir4 = tl.load(cr_ptr + 115) - joint_inset
        lor5 = tl.load(cr_ptr + 110) + joint_inset; hir5 = tl.load(cr_ptr + 116) - joint_inset

        ql0_o = tl.load(ql_in_ptr + q_base + 0, mask=mask, other=0.0)
        ql1_o = tl.load(ql_in_ptr + q_base + 1, mask=mask, other=0.0)
        ql2_o = tl.load(ql_in_ptr + q_base + 2, mask=mask, other=0.0)
        ql3_o = tl.load(ql_in_ptr + q_base + 3, mask=mask, other=0.0)
        ql4_o = tl.load(ql_in_ptr + q_base + 4, mask=mask, other=0.0)
        ql5_o = tl.load(ql_in_ptr + q_base + 5, mask=mask, other=0.0)

        qr0_o = tl.load(qr_in_ptr + q_base + 0, mask=mask, other=0.0)
        qr1_o = tl.load(qr_in_ptr + q_base + 1, mask=mask, other=0.0)
        qr2_o = tl.load(qr_in_ptr + q_base + 2, mask=mask, other=0.0)
        qr3_o = tl.load(qr_in_ptr + q_base + 3, mask=mask, other=0.0)
        qr4_o = tl.load(qr_in_ptr + q_base + 4, mask=mask, other=0.0)
        qr5_o = tl.load(qr_in_ptr + q_base + 5, mask=mask, other=0.0)

        rx = tl.load(ref_ptr + r_base + 0, mask=mask, other=0.0)
        ry = tl.load(ref_ptr + r_base + 1, mask=mask, other=0.0)
        rz = tl.load(ref_ptr + r_base + 2, mask=mask, other=0.0)
        w = tl.load(w_ptr + step_idx, mask=mask, other=0.0)

        ql0, ql1, ql2, ql3, ql4, ql5 = ql0_o, ql1_o, ql2_o, ql3_o, ql4_o, ql5_o
        qr0, qr1, qr2, qr3, qr4, qr5 = qr0_o, qr1_o, qr2_o, qr3_o, qr4_o, qr5_o

        for _ in tl.static_range(N_INNER):
            (
                tlx, tly, tlz,
                jl0x, jl0y, jl0z, jl1x, jl1y, jl1z, jl2x, jl2y, jl2z,
                jl3x, jl3y, jl3z, jl4x, jl4y, jl4z, jl5x, jl5y, jl5z,
            ) = _fk_jac_generic_arm(ql0, ql1, ql2, ql3, ql4, ql5, cl_ptr)
            (
                trx, try_, trz,
                jr0x, jr0y, jr0z, jr1x, jr1y, jr1z, jr2x, jr2y, jr2z,
                jr3x, jr3y, jr3z, jr4x, jr4y, jr4z, jr5x, jr5y, jr5z,
            ) = _fk_jac_generic_arm(qr0, qr1, qr2, qr3, qr4, qr5, cr_ptr)

            ex = rx - (tlx - trx)
            ey = ry - (tly - try_)
            ez = rz - (tlz - trz)
            a00 = left_mob * (jl0x * jl0x + jl1x * jl1x + jl2x * jl2x + jl3x * jl3x + jl4x * jl4x + jl5x * jl5x) + right_mob * (jr0x * jr0x + jr1x * jr1x + jr2x * jr2x + jr3x * jr3x + jr4x * jr4x + jr5x * jr5x) + damping
            a01 = left_mob * (jl0x * jl0y + jl1x * jl1y + jl2x * jl2y + jl3x * jl3y + jl4x * jl4y + jl5x * jl5y) + right_mob * (jr0x * jr0y + jr1x * jr1y + jr2x * jr2y + jr3x * jr3y + jr4x * jr4y + jr5x * jr5y)
            a02 = left_mob * (jl0x * jl0z + jl1x * jl1z + jl2x * jl2z + jl3x * jl3z + jl4x * jl4z + jl5x * jl5z) + right_mob * (jr0x * jr0z + jr1x * jr1z + jr2x * jr2z + jr3x * jr3z + jr4x * jr4z + jr5x * jr5z)
            a11 = left_mob * (jl0y * jl0y + jl1y * jl1y + jl2y * jl2y + jl3y * jl3y + jl4y * jl4y + jl5y * jl5y) + right_mob * (jr0y * jr0y + jr1y * jr1y + jr2y * jr2y + jr3y * jr3y + jr4y * jr4y + jr5y * jr5y) + damping
            a12 = left_mob * (jl0y * jl0z + jl1y * jl1z + jl2y * jl2z + jl3y * jl3z + jl4y * jl4z + jl5y * jl5z) + right_mob * (jr0y * jr0z + jr1y * jr1z + jr2y * jr2z + jr3y * jr3z + jr4y * jr4z + jr5y * jr5z)
            a22 = left_mob * (jl0z * jl0z + jl1z * jl1z + jl2z * jl2z + jl3z * jl3z + jl4z * jl4z + jl5z * jl5z) + right_mob * (jr0z * jr0z + jr1z * jr1z + jr2z * jr2z + jr3z * jr3z + jr4z * jr4z + jr5z * jr5z) + damping
            yx, yy, yz = _solve_spd3(a00, a01, a02, a11, a12, a22, ex, ey, ez)

            ql0 = tl.minimum(tl.maximum(ql0 + tl.minimum(tl.maximum(left_mob * (jl0x * yx + jl0y * yy + jl0z * yz), -max_dq), max_dq), lol0), hil0)
            ql1 = tl.minimum(tl.maximum(ql1 + tl.minimum(tl.maximum(left_mob * (jl1x * yx + jl1y * yy + jl1z * yz), -max_dq), max_dq), lol1), hil1)
            ql2 = tl.minimum(tl.maximum(ql2 + tl.minimum(tl.maximum(left_mob * (jl2x * yx + jl2y * yy + jl2z * yz), -max_dq), max_dq), lol2), hil2)
            ql3 = tl.minimum(tl.maximum(ql3 + tl.minimum(tl.maximum(left_mob * (jl3x * yx + jl3y * yy + jl3z * yz), -max_dq), max_dq), lol3), hil3)
            ql4 = tl.minimum(tl.maximum(ql4 + tl.minimum(tl.maximum(left_mob * (jl4x * yx + jl4y * yy + jl4z * yz), -max_dq), max_dq), lol4), hil4)
            ql5 = tl.minimum(tl.maximum(ql5 + tl.minimum(tl.maximum(left_mob * (jl5x * yx + jl5y * yy + jl5z * yz), -max_dq), max_dq), lol5), hil5)

            qr0 = tl.minimum(tl.maximum(qr0 + tl.minimum(tl.maximum(-right_mob * (jr0x * yx + jr0y * yy + jr0z * yz), -max_dq), max_dq), lor0), hir0)
            qr1 = tl.minimum(tl.maximum(qr1 + tl.minimum(tl.maximum(-right_mob * (jr1x * yx + jr1y * yy + jr1z * yz), -max_dq), max_dq), lor1), hir1)
            qr2 = tl.minimum(tl.maximum(qr2 + tl.minimum(tl.maximum(-right_mob * (jr2x * yx + jr2y * yy + jr2z * yz), -max_dq), max_dq), lor2), hir2)
            qr3 = tl.minimum(tl.maximum(qr3 + tl.minimum(tl.maximum(-right_mob * (jr3x * yx + jr3y * yy + jr3z * yz), -max_dq), max_dq), lor3), hir3)
            qr4 = tl.minimum(tl.maximum(qr4 + tl.minimum(tl.maximum(-right_mob * (jr4x * yx + jr4y * yy + jr4z * yz), -max_dq), max_dq), lor4), hir4)
            qr5 = tl.minimum(tl.maximum(qr5 + tl.minimum(tl.maximum(-right_mob * (jr5x * yx + jr5y * yy + jr5z * yz), -max_dq), max_dq), lor5), hir5)

        b = gain * w
        tl.store(ql_out_ptr + q_base + 0, tl.minimum(tl.maximum(ql0_o + b * (ql0 - ql0_o), lol0), hil0), mask=mask)
        tl.store(ql_out_ptr + q_base + 1, tl.minimum(tl.maximum(ql1_o + b * (ql1 - ql1_o), lol1), hil1), mask=mask)
        tl.store(ql_out_ptr + q_base + 2, tl.minimum(tl.maximum(ql2_o + b * (ql2 - ql2_o), lol2), hil2), mask=mask)
        tl.store(ql_out_ptr + q_base + 3, tl.minimum(tl.maximum(ql3_o + b * (ql3 - ql3_o), lol3), hil3), mask=mask)
        tl.store(ql_out_ptr + q_base + 4, tl.minimum(tl.maximum(ql4_o + b * (ql4 - ql4_o), lol4), hil4), mask=mask)
        tl.store(ql_out_ptr + q_base + 5, tl.minimum(tl.maximum(ql5_o + b * (ql5 - ql5_o), lol5), hil5), mask=mask)

        tl.store(qr_out_ptr + q_base + 0, tl.minimum(tl.maximum(qr0_o + b * (qr0 - qr0_o), lor0), hir0), mask=mask)
        tl.store(qr_out_ptr + q_base + 1, tl.minimum(tl.maximum(qr1_o + b * (qr1 - qr1_o), lor1), hir1), mask=mask)
        tl.store(qr_out_ptr + q_base + 2, tl.minimum(tl.maximum(qr2_o + b * (qr2 - qr2_o), lor2), hir2), mask=mask)
        tl.store(qr_out_ptr + q_base + 3, tl.minimum(tl.maximum(qr3_o + b * (qr3 - qr3_o), lor3), hir3), mask=mask)
        tl.store(qr_out_ptr + q_base + 4, tl.minimum(tl.maximum(qr4_o + b * (qr4 - qr4_o), lor4), hir4), mask=mask)
        tl.store(qr_out_ptr + q_base + 5, tl.minimum(tl.maximum(qr5_o + b * (qr5 - qr5_o), lor5), hir5), mask=mask)

    # ---- Specialized scalar-pinned ARX5/Aloha-AgileX kernels (exact RoboTwin 2.0 benchmark parity) ----

    @triton.jit
    def _rot_right_x(r00, r01, r02, r10, r11, r12, r20, r21, r22, q):
        c = tl.cos(q)
        s = tl.sin(q)
        return (
            r00, r01 * c + r02 * s, -r01 * s + r02 * c,
            r10, r11 * c + r12 * s, -r11 * s + r12 * c,
            r20, r21 * c + r22 * s, -r21 * s + r22 * c,
        )

    @triton.jit
    def _rot_right_y(r00, r01, r02, r10, r11, r12, r20, r21, r22, q):
        c = tl.cos(q)
        s = tl.sin(q)
        return (
            r00 * c - r02 * s, r01, r00 * s + r02 * c,
            r10 * c - r12 * s, r11, r10 * s + r12 * c,
            r20 * c - r22 * s, r21, r20 * s + r22 * c,
        )

    @triton.jit
    def _rot_right_z(r00, r01, r02, r10, r11, r12, r20, r21, r22, q):
        c = tl.cos(q)
        s = tl.sin(q)
        return (
            r00 * c + r01 * s, -r00 * s + r01 * c, r02,
            r10 * c + r11 * s, -r10 * s + r11 * c, r12,
            r20 * c + r21 * s, -r20 * s + r21 * c, r22,
        )

    @triton.jit
    def _fk_jac_arx5_arm(
        q0, q1, q2, q3, q4, q5,
        bx, by, bz,
        br00, br01, br02, br10, br11, br12, br20, br21, br22,
        l0x, l0y, l0z, l1x, l1y, l1z, l2x, l2y, l2z,
        l3x, l3y, l3z, l4x, l4y, l4z, l5x, l5y, l5z,
        c2_00, c2_01, c2_02, c2_10, c2_11, c2_12, c2_20, c2_21, c2_22,
        c4_00, c4_01, c4_02, c4_10, c4_11, c4_12, c4_20, c4_21, c4_22,
        c5_00, c5_01, c5_02, c5_10, c5_11, c5_12, c5_20, c5_21, c5_22,
        tcp_x,
    ):
        """Specialized register-resident FK + 3x6 Jacobian for AgileX ARX5 (axes Z, Y, Y, Y, Z, X)."""
        px, py, pz = bx, by, bz
        r00, r01, r02, r10, r11, r12, r20, r21, r22 = br00, br01, br02, br10, br11, br12, br20, br21, br22

        dx, dy, dz = _mat3_mul_vec(r00, r01, r02, r10, r11, r12, r20, r21, r22, l0x, l0y, l0z)
        px += dx; py += dy; pz += dz
        p0x, p0y, p0z = px, py, pz
        a0x, a0y, a0z = r02, r12, r22
        r00, r01, r02, r10, r11, r12, r20, r21, r22 = _rot_right_z(r00, r01, r02, r10, r11, r12, r20, r21, r22, q0)

        dx, dy, dz = _mat3_mul_vec(r00, r01, r02, r10, r11, r12, r20, r21, r22, l1x, l1y, l1z)
        px += dx; py += dy; pz += dz
        p1x, p1y, p1z = px, py, pz
        a1x, a1y, a1z = r01, r11, r21
        r00, r01, r02, r10, r11, r12, r20, r21, r22 = _rot_right_y(r00, r01, r02, r10, r11, r12, r20, r21, r22, q1)

        dx, dy, dz = _mat3_mul_vec(r00, r01, r02, r10, r11, r12, r20, r21, r22, l2x, l2y, l2z)
        px += dx; py += dy; pz += dz
        r00, r01, r02, r10, r11, r12, r20, r21, r22 = _mat3_mul_mat3(
            r00, r01, r02, r10, r11, r12, r20, r21, r22,
            c2_00, c2_01, c2_02, c2_10, c2_11, c2_12, c2_20, c2_21, c2_22,
        )
        p2x, p2y, p2z = px, py, pz
        a2x, a2y, a2z = r01, r11, r21
        r00, r01, r02, r10, r11, r12, r20, r21, r22 = _rot_right_y(r00, r01, r02, r10, r11, r12, r20, r21, r22, q2)

        dx, dy, dz = _mat3_mul_vec(r00, r01, r02, r10, r11, r12, r20, r21, r22, l3x, l3y, l3z)
        px += dx; py += dy; pz += dz
        p3x, p3y, p3z = px, py, pz
        a3x, a3y, a3z = r01, r11, r21
        r00, r01, r02, r10, r11, r12, r20, r21, r22 = _rot_right_y(r00, r01, r02, r10, r11, r12, r20, r21, r22, q3)

        dx, dy, dz = _mat3_mul_vec(r00, r01, r02, r10, r11, r12, r20, r21, r22, l4x, l4y, l4z)
        px += dx; py += dy; pz += dz
        r00, r01, r02, r10, r11, r12, r20, r21, r22 = _mat3_mul_mat3(
            r00, r01, r02, r10, r11, r12, r20, r21, r22,
            c4_00, c4_01, c4_02, c4_10, c4_11, c4_12, c4_20, c4_21, c4_22,
        )
        p4x, p4y, p4z = px, py, pz
        a4x, a4y, a4z = r02, r12, r22
        r00, r01, r02, r10, r11, r12, r20, r21, r22 = _rot_right_z(r00, r01, r02, r10, r11, r12, r20, r21, r22, q4)

        dx, dy, dz = _mat3_mul_vec(r00, r01, r02, r10, r11, r12, r20, r21, r22, l5x, l5y, l5z)
        px += dx; py += dy; pz += dz
        r00, r01, r02, r10, r11, r12, r20, r21, r22 = _mat3_mul_mat3(
            r00, r01, r02, r10, r11, r12, r20, r21, r22,
            c5_00, c5_01, c5_02, c5_10, c5_11, c5_12, c5_20, c5_21, c5_22,
        )
        p5x, p5y, p5z = px, py, pz
        a5x, a5y, a5z = r00, r10, r20
        r00, r01, r02, r10, r11, r12, r20, r21, r22 = _rot_right_x(r00, r01, r02, r10, r11, r12, r20, r21, r22, q5)

        tx = px + r00 * tcp_x
        ty = py + r10 * tcp_x
        tz = pz + r20 * tcp_x

        j0x = a0y * (tz - p0z) - a0z * (ty - p0y)
        j0y = a0z * (tx - p0x) - a0x * (tz - p0z)
        j0z = a0x * (ty - p0y) - a0y * (tx - p0x)

        j1x = a1y * (tz - p1z) - a1z * (ty - p1y)
        j1y = a1z * (tx - p1x) - a1x * (tz - p1z)
        j1z = a1x * (ty - p1y) - a1y * (tx - p1x)

        j2x = a2y * (tz - p2z) - a2z * (ty - p2y)
        j2y = a2z * (tx - p2x) - a2x * (tz - p2z)
        j2z = a2x * (ty - p2y) - a2y * (tx - p2x)

        j3x = a3y * (tz - p3z) - a3z * (ty - p3y)
        j3y = a3z * (tx - p3x) - a3x * (tz - p3z)
        j3z = a3x * (ty - p3y) - a3y * (tx - p3x)

        j4x = a4y * (tz - p4z) - a4z * (ty - p4y)
        j4y = a4z * (tx - p4x) - a4x * (tz - p4z)
        j4z = a4x * (ty - p4y) - a4y * (tx - p4x)

        j5x = a5y * (tz - p5z) - a5z * (ty - p5y)
        j5y = a5z * (tx - p5x) - a5x * (tz - p5z)
        j5z = a5x * (ty - p5y) - a5y * (tx - p5x)

        return (
            tx, ty, tz,
            j0x, j0y, j0z, j1x, j1y, j1z, j2x, j2y, j2z,
            j3x, j3y, j3z, j4x, j4y, j4z, j5x, j5y, j5z,
        )

    @triton.jit
    def _arx5_single_arm_dgn_kernel(
        q_in_ptr, ref_ptr, w_ptr, q_out_ptr,
        n_total, n_free,
        gain_alpha, damping, max_dq,
        bx, by, bz,
        br00, br01, br02, br10, br11, br12, br20, br21, br22,
        l0x, l0y, l0z, l1x, l1y, l1z, l2x, l2y, l2z,
        l3x, l3y, l3z, l4x, l4y, l4z, l5x, l5y, l5z,
        c2_00, c2_01, c2_02, c2_10, c2_11, c2_12, c2_20, c2_21, c2_22,
        c4_00, c4_01, c4_02, c4_10, c4_11, c4_12, c4_20, c4_21, c4_22,
        c5_00, c5_01, c5_02, c5_10, c5_11, c5_12, c5_20, c5_21, c5_22,
        tcp_x,
        lo0, lo1, lo2, lo3, lo4, lo5,
        hi0, hi1, hi2, hi3, hi4, hi5,
        N_INNER: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        idx = pid * BLOCK + tl.arange(0, BLOCK)
        mask = idx < n_total
        step_idx = idx % n_free
        q_base = idx * 6
        r_base = step_idx * 3

        q0_orig = tl.load(q_in_ptr + q_base + 0, mask=mask, other=0.0)
        q1_orig = tl.load(q_in_ptr + q_base + 1, mask=mask, other=0.0)
        q2_orig = tl.load(q_in_ptr + q_base + 2, mask=mask, other=0.0)
        q3_orig = tl.load(q_in_ptr + q_base + 3, mask=mask, other=0.0)
        q4_orig = tl.load(q_in_ptr + q_base + 4, mask=mask, other=0.0)
        q5_orig = tl.load(q_in_ptr + q_base + 5, mask=mask, other=0.0)

        rx = tl.load(ref_ptr + r_base + 0, mask=mask, other=0.0)
        ry = tl.load(ref_ptr + r_base + 1, mask=mask, other=0.0)
        rz = tl.load(ref_ptr + r_base + 2, mask=mask, other=0.0)
        w = tl.load(w_ptr + step_idx, mask=mask, other=0.0)

        q0, q1, q2, q3, q4, q5 = q0_orig, q1_orig, q2_orig, q3_orig, q4_orig, q5_orig
        for _ in tl.static_range(N_INNER):
            (
                tx, ty, tz,
                j0x, j0y, j0z, j1x, j1y, j1z, j2x, j2y, j2z,
                j3x, j3y, j3z, j4x, j4y, j4z, j5x, j5y, j5z,
            ) = _fk_jac_arx5_arm(
                q0, q1, q2, q3, q4, q5,
                bx, by, bz, br00, br01, br02, br10, br11, br12, br20, br21, br22,
                l0x, l0y, l0z, l1x, l1y, l1z, l2x, l2y, l2z,
                l3x, l3y, l3z, l4x, l4y, l4z, l5x, l5y, l5z,
                c2_00, c2_01, c2_02, c2_10, c2_11, c2_12, c2_20, c2_21, c2_22,
                c4_00, c4_01, c4_02, c4_10, c4_11, c4_12, c4_20, c4_21, c4_22,
                c5_00, c5_01, c5_02, c5_10, c5_11, c5_12, c5_20, c5_21, c5_22,
                tcp_x,
            )
            ex, ey, ez = rx - tx, ry - ty, rz - tz
            a00 = j0x * j0x + j1x * j1x + j2x * j2x + j3x * j3x + j4x * j4x + j5x * j5x + damping
            a01 = j0x * j0y + j1x * j1y + j2x * j2y + j3x * j3y + j4x * j4y + j5x * j5y
            a02 = j0x * j0z + j1x * j1z + j2x * j2z + j3x * j3z + j4x * j4z + j5x * j5z
            a11 = j0y * j0y + j1y * j1y + j2y * j2y + j3y * j3y + j4y * j4y + j5y * j5y + damping
            a12 = j0y * j0z + j1y * j1z + j2y * j2z + j3y * j3z + j4y * j4z + j5y * j5z
            a22 = j0z * j0z + j1z * j1z + j2z * j2z + j3z * j3z + j4z * j4z + j5z * j5z + damping
            yx, yy, yz = _solve_spd3(a00, a01, a02, a11, a12, a22, ex, ey, ez)
            q0 = tl.minimum(tl.maximum(q0 + tl.minimum(tl.maximum(j0x * yx + j0y * yy + j0z * yz, -max_dq), max_dq), lo0), hi0)
            q1 = tl.minimum(tl.maximum(q1 + tl.minimum(tl.maximum(j1x * yx + j1y * yy + j1z * yz, -max_dq), max_dq), lo1), hi1)
            q2 = tl.minimum(tl.maximum(q2 + tl.minimum(tl.maximum(j2x * yx + j2y * yy + j2z * yz, -max_dq), max_dq), lo2), hi2)
            q3 = tl.minimum(tl.maximum(q3 + tl.minimum(tl.maximum(j3x * yx + j3y * yy + j3z * yz, -max_dq), max_dq), lo3), hi3)
            q4 = tl.minimum(tl.maximum(q4 + tl.minimum(tl.maximum(j4x * yx + j4y * yy + j4z * yz, -max_dq), max_dq), lo4), hi4)
            q5 = tl.minimum(tl.maximum(q5 + tl.minimum(tl.maximum(j5x * yx + j5y * yy + j5z * yz, -max_dq), max_dq), lo5), hi5)

        b = gain_alpha * w
        tl.store(q_out_ptr + q_base + 0, tl.minimum(tl.maximum(q0_orig + b * (q0 - q0_orig), lo0), hi0), mask=mask)
        tl.store(q_out_ptr + q_base + 1, tl.minimum(tl.maximum(q1_orig + b * (q1 - q1_orig), lo1), hi1), mask=mask)
        tl.store(q_out_ptr + q_base + 2, tl.minimum(tl.maximum(q2_orig + b * (q2 - q2_orig), lo2), hi2), mask=mask)
        tl.store(q_out_ptr + q_base + 3, tl.minimum(tl.maximum(q3_orig + b * (q3 - q3_orig), lo3), hi3), mask=mask)
        tl.store(q_out_ptr + q_base + 4, tl.minimum(tl.maximum(q4_orig + b * (q4 - q4_orig), lo4), hi4), mask=mask)
        tl.store(q_out_ptr + q_base + 5, tl.minimum(tl.maximum(q5_orig + b * (q5 - q5_orig), lo5), hi5), mask=mask)

    @triton.jit
    def _arx5_bimanual_rel_dgn_kernel(
        ql_in_ptr, qr_in_ptr, ref_ptr, w_ptr, ql_out_ptr, qr_out_ptr,
        n_total, n_free,
        gain, left_mob, right_mob, damping, max_dq,
        lbx, lby, lbz, lbr00, lbr01, lbr02, lbr10, lbr11, lbr12, lbr20, lbr21, lbr22,
        rbx, rby, rbz, rbr00, rbr01, rbr02, rbr10, rbr11, rbr12, rbr20, rbr21, rbr22,
        l0x, l0y, l0z, l1x, l1y, l1z, l2x, l2y, l2z,
        l3x, l3y, l3z, l4x, l4y, l4z, l5x, l5y, l5z,
        c2_00, c2_01, c2_02, c2_10, c2_11, c2_12, c2_20, c2_21, c2_22,
        c4_00, c4_01, c4_02, c4_10, c4_11, c4_12, c4_20, c4_21, c4_22,
        c5_00, c5_01, c5_02, c5_10, c5_11, c5_12, c5_20, c5_21, c5_22,
        tcp_x,
        lo0, lo1, lo2, lo3, lo4, lo5,
        hi0, hi1, hi2, hi3, hi4, hi5,
        N_INNER: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        idx = pid * BLOCK + tl.arange(0, BLOCK)
        mask = idx < n_total
        step_idx = idx % n_free
        q_base = idx * 6
        r_base = step_idx * 3

        ql0_o = tl.load(ql_in_ptr + q_base + 0, mask=mask, other=0.0)
        ql1_o = tl.load(ql_in_ptr + q_base + 1, mask=mask, other=0.0)
        ql2_o = tl.load(ql_in_ptr + q_base + 2, mask=mask, other=0.0)
        ql3_o = tl.load(ql_in_ptr + q_base + 3, mask=mask, other=0.0)
        ql4_o = tl.load(ql_in_ptr + q_base + 4, mask=mask, other=0.0)
        ql5_o = tl.load(ql_in_ptr + q_base + 5, mask=mask, other=0.0)

        qr0_o = tl.load(qr_in_ptr + q_base + 0, mask=mask, other=0.0)
        qr1_o = tl.load(qr_in_ptr + q_base + 1, mask=mask, other=0.0)
        qr2_o = tl.load(qr_in_ptr + q_base + 2, mask=mask, other=0.0)
        qr3_o = tl.load(qr_in_ptr + q_base + 3, mask=mask, other=0.0)
        qr4_o = tl.load(qr_in_ptr + q_base + 4, mask=mask, other=0.0)
        qr5_o = tl.load(qr_in_ptr + q_base + 5, mask=mask, other=0.0)

        rx = tl.load(ref_ptr + r_base + 0, mask=mask, other=0.0)
        ry = tl.load(ref_ptr + r_base + 1, mask=mask, other=0.0)
        rz = tl.load(ref_ptr + r_base + 2, mask=mask, other=0.0)
        w = tl.load(w_ptr + step_idx, mask=mask, other=0.0)

        ql0, ql1, ql2, ql3, ql4, ql5 = ql0_o, ql1_o, ql2_o, ql3_o, ql4_o, ql5_o
        qr0, qr1, qr2, qr3, qr4, qr5 = qr0_o, qr1_o, qr2_o, qr3_o, qr4_o, qr5_o

        for _ in tl.static_range(N_INNER):
            (
                tlx, tly, tlz,
                jl0x, jl0y, jl0z, jl1x, jl1y, jl1z, jl2x, jl2y, jl2z,
                jl3x, jl3y, jl3z, jl4x, jl4y, jl4z, jl5x, jl5y, jl5z,
            ) = _fk_jac_arx5_arm(
                ql0, ql1, ql2, ql3, ql4, ql5,
                lbx, lby, lbz, lbr00, lbr01, lbr02, lbr10, lbr11, lbr12, lbr20, lbr21, lbr22,
                l0x, l0y, l0z, l1x, l1y, l1z, l2x, l2y, l2z,
                l3x, l3y, l3z, l4x, l4y, l4z, l5x, l5y, l5z,
                c2_00, c2_01, c2_02, c2_10, c2_11, c2_12, c2_20, c2_21, c2_22,
                c4_00, c4_01, c4_02, c4_10, c4_11, c4_12, c4_20, c4_21, c4_22,
                c5_00, c5_01, c5_02, c5_10, c5_11, c5_12, c5_20, c5_21, c5_22,
                tcp_x,
            )
            (
                trx, try_, trz,
                jr0x, jr0y, jr0z, jr1x, jr1y, jr1z, jr2x, jr2y, jr2z,
                jr3x, jr3y, jr3z, jr4x, jr4y, jr4z, jr5x, jr5y, jr5z,
            ) = _fk_jac_arx5_arm(
                qr0, qr1, qr2, qr3, qr4, qr5,
                rbx, rby, rbz, rbr00, rbr01, rbr02, rbr10, rbr11, rbr12, rbr20, rbr21, rbr22,
                l0x, l0y, l0z, l1x, l1y, l1z, l2x, l2y, l2z,
                l3x, l3y, l3z, l4x, l4y, l4z, l5x, l5y, l5z,
                c2_00, c2_01, c2_02, c2_10, c2_11, c2_12, c2_20, c2_21, c2_22,
                c4_00, c4_01, c4_02, c4_10, c4_11, c4_12, c4_20, c4_21, c4_22,
                c5_00, c5_01, c5_02, c5_10, c5_11, c5_12, c5_20, c5_21, c5_22,
                tcp_x,
            )
            ex = rx - (tlx - trx)
            ey = ry - (tly - try_)
            ez = rz - (tlz - trz)
            a00 = left_mob * (jl0x * jl0x + jl1x * jl1x + jl2x * jl2x + jl3x * jl3x + jl4x * jl4x + jl5x * jl5x) + right_mob * (jr0x * jr0x + jr1x * jr1x + jr2x * jr2x + jr3x * jr3x + jr4x * jr4x + jr5x * jr5x) + damping
            a01 = left_mob * (jl0x * jl0y + jl1x * jl1y + jl2x * jl2y + jl3x * jl3y + jl4x * jl4y + jl5x * jl5y) + right_mob * (jr0x * jr0y + jr1x * jr1y + jr2x * jr2y + jr3x * jr3y + jr4x * jr4y + jr5x * jr5y)
            a02 = left_mob * (jl0x * jl0z + jl1x * jl1z + jl2x * jl2z + jl3x * jl3z + jl4x * jl4z + jl5x * jl5z) + right_mob * (jr0x * jr0z + jr1x * jr1z + jr2x * jr2z + jr3x * jr3z + jr4x * jr4z + jr5x * jr5z)
            a11 = left_mob * (jl0y * jl0y + jl1y * jl1y + jl2y * jl2y + jl3y * jl3y + jl4y * jl4y + jl5y * jl5y) + right_mob * (jr0y * jr0y + jr1y * jr1y + jr2y * jr2y + jr3y * jr3y + jr4y * jr4y + jr5y * jr5y) + damping
            a12 = left_mob * (jl0y * jl0z + jl1y * jl1z + jl2y * jl2z + jl3y * jl3z + jl4y * jl4z + jl5y * jl5z) + right_mob * (jr0y * jr0z + jr1y * jr1z + jr2y * jr2z + jr3y * jr3z + jr4y * jr4z + jr5y * jr5z)
            a22 = left_mob * (jl0z * jl0z + jl1z * jl1z + jl2z * jl2z + jl3z * jl3z + jl4z * jl4z + jl5z * jl5z) + right_mob * (jr0z * jr0z + jr1z * jr1z + jr2z * jr2z + jr3z * jr3z + jr4z * jr4z + jr5z * jr5z) + damping
            yx, yy, yz = _solve_spd3(a00, a01, a02, a11, a12, a22, ex, ey, ez)

            ql0 = tl.minimum(tl.maximum(ql0 + tl.minimum(tl.maximum(left_mob * (jl0x * yx + jl0y * yy + jl0z * yz), -max_dq), max_dq), lo0), hi0)
            ql1 = tl.minimum(tl.maximum(ql1 + tl.minimum(tl.maximum(left_mob * (jl1x * yx + jl1y * yy + jl1z * yz), -max_dq), max_dq), lo1), hi1)
            ql2 = tl.minimum(tl.maximum(ql2 + tl.minimum(tl.maximum(left_mob * (jl2x * yx + jl2y * yy + jl2z * yz), -max_dq), max_dq), lo2), hi2)
            ql3 = tl.minimum(tl.maximum(ql3 + tl.minimum(tl.maximum(left_mob * (jl3x * yx + jl3y * yy + jl3z * yz), -max_dq), max_dq), lo3), hi3)
            ql4 = tl.minimum(tl.maximum(ql4 + tl.minimum(tl.maximum(left_mob * (jl4x * yx + jl4y * yy + jl4z * yz), -max_dq), max_dq), lo4), hi4)
            ql5 = tl.minimum(tl.maximum(ql5 + tl.minimum(tl.maximum(left_mob * (jl5x * yx + jl5y * yy + jl5z * yz), -max_dq), max_dq), lo5), hi5)

            qr0 = tl.minimum(tl.maximum(qr0 + tl.minimum(tl.maximum(-right_mob * (jr0x * yx + jr0y * yy + jr0z * yz), -max_dq), max_dq), lo0), hi0)
            qr1 = tl.minimum(tl.maximum(qr1 + tl.minimum(tl.maximum(-right_mob * (jr1x * yx + jr1y * yy + jr1z * yz), -max_dq), max_dq), lo1), hi1)
            qr2 = tl.minimum(tl.maximum(qr2 + tl.minimum(tl.maximum(-right_mob * (jr2x * yx + jr2y * yy + jr2z * yz), -max_dq), max_dq), lo2), hi2)
            qr3 = tl.minimum(tl.maximum(qr3 + tl.minimum(tl.maximum(-right_mob * (jr3x * yx + jr3y * yy + jr3z * yz), -max_dq), max_dq), lo3), hi3)
            qr4 = tl.minimum(tl.maximum(qr4 + tl.minimum(tl.maximum(-right_mob * (jr4x * yx + jr4y * yy + jr4z * yz), -max_dq), max_dq), lo4), hi4)
            qr5 = tl.minimum(tl.maximum(qr5 + tl.minimum(tl.maximum(-right_mob * (jr5x * yx + jr5y * yy + jr5z * yz), -max_dq), max_dq), lo5), hi5)

        b = gain * w
        tl.store(ql_out_ptr + q_base + 0, tl.minimum(tl.maximum(ql0_o + b * (ql0 - ql0_o), lo0), hi0), mask=mask)
        tl.store(ql_out_ptr + q_base + 1, tl.minimum(tl.maximum(ql1_o + b * (ql1 - ql1_o), lo1), hi1), mask=mask)
        tl.store(ql_out_ptr + q_base + 2, tl.minimum(tl.maximum(ql2_o + b * (ql2 - ql2_o), lo2), hi2), mask=mask)
        tl.store(ql_out_ptr + q_base + 3, tl.minimum(tl.maximum(ql3_o + b * (ql3 - ql3_o), lo3), hi3), mask=mask)
        tl.store(ql_out_ptr + q_base + 4, tl.minimum(tl.maximum(ql4_o + b * (ql4 - ql4_o), lo4), hi4), mask=mask)
        tl.store(ql_out_ptr + q_base + 5, tl.minimum(tl.maximum(ql5_o + b * (ql5 - ql5_o), lo5), hi5), mask=mask)

        tl.store(qr_out_ptr + q_base + 0, tl.minimum(tl.maximum(qr0_o + b * (qr0 - qr0_o), lo0), hi0), mask=mask)
        tl.store(qr_out_ptr + q_base + 1, tl.minimum(tl.maximum(qr1_o + b * (qr1 - qr1_o), lo1), hi1), mask=mask)
        tl.store(qr_out_ptr + q_base + 2, tl.minimum(tl.maximum(qr2_o + b * (qr2 - qr2_o), lo2), hi2), mask=mask)
        tl.store(qr_out_ptr + q_base + 3, tl.minimum(tl.maximum(qr3_o + b * (qr3 - qr3_o), lo3), hi3), mask=mask)
        tl.store(qr_out_ptr + q_base + 4, tl.minimum(tl.maximum(qr4_o + b * (qr4 - qr4_o), lo4), hi4), mask=mask)
        tl.store(qr_out_ptr + q_base + 5, tl.minimum(tl.maximum(qr5_o + b * (qr5 - qr5_o), lo5), hi5), mask=mask)


class TritonGenericDualArmDGN:
    """Single-kernel Triton DGN solver for ANY 6-DoF dual-arm URDF (with PyTorch fallback)."""

    def __init__(self, kin: DualArmURDFKinematics, device: torch.device | str):
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        self.device = dev
        self.kin = kin
        self.supported = bool(TRITON_AVAILABLE and dev.type == "cuda")
        self._fallback = TorchDualArmKinematics(kin, dev)
        self._const_t = {
            side: torch.tensor(kin.chains[side].pack_constants_f32(), dtype=torch.float32, device=dev)
            for side in ("left", "right")
        }

    def project_single_arm(
        self,
        side: str,
        q_in: torch.Tensor,
        ref_3d: torch.Tensor,
        w_ramp: torch.Tensor,
        *,
        gain_alpha: float = 1.0,
        damping: float = 1.5e-2,
        max_dq: float = 0.25,
        n_inner: int = 4,
        joint_inset: float = 0.0,
    ) -> torch.Tensor:
        if not self.supported:
            return self._fallback.project_single_arm(
                side, q_in, ref_3d, w_ramp,
                gain_alpha=gain_alpha, damping=damping, max_dq=max_dq,
                n_inner=n_inner, joint_inset=joint_inset,
            )
        bsz, n_free, _ = q_in.shape
        n_total = bsz * n_free
        q_flat = q_in.contiguous().view(n_total, 6).float()
        ref_flat = ref_3d.contiguous().view(n_free, 3).float()
        w_flat = w_ramp.contiguous().view(n_free).float()
        q_out = torch.empty_like(q_flat)
        block = 64
        grid = ((n_total + block - 1) // block,)
        _generic_single_arm_dgn_kernel[grid](
            q_flat, ref_flat, w_flat, self._const_t[side], q_out,
            n_total, n_free,
            float(gain_alpha), float(damping), float(max_dq), float(joint_inset),
            N_INNER=int(n_inner),
            BLOCK=block,
        )
        return q_out.view(bsz, n_free, 6)

    def project_bimanual_relative(
        self,
        ql_in: torch.Tensor,
        qr_in: torch.Tensor,
        ref_3d: torch.Tensor,
        w_ramp: torch.Tensor,
        *,
        gain: float = 1.0,
        left_mobility: float = 0.5,
        right_mobility: float = 0.5,
        damping: float = 1.5e-2,
        max_dq: float = 0.25,
        n_inner: int = 4,
        joint_inset: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.supported:
            return self._fallback.project_bimanual_relative(
                ql_in, qr_in, ref_3d, w_ramp,
                gain=gain, left_mobility=left_mobility, right_mobility=right_mobility,
                damping=damping, max_dq=max_dq, n_inner=n_inner, joint_inset=joint_inset,
            )
        bsz, n_free, _ = ql_in.shape
        n_total = bsz * n_free
        ql_flat = ql_in.contiguous().view(n_total, 6).float()
        qr_flat = qr_in.contiguous().view(n_total, 6).float()
        ref_flat = ref_3d.contiguous().view(n_free, 3).float()
        w_flat = w_ramp.contiguous().view(n_free).float()
        ql_out = torch.empty_like(ql_flat)
        qr_out = torch.empty_like(qr_flat)
        block = 64
        grid = ((n_total + block - 1) // block,)
        _generic_bimanual_rel_dgn_kernel[grid](
            ql_flat, qr_flat, ref_flat, w_flat,
            self._const_t["left"], self._const_t["right"],
            ql_out, qr_out,
            n_total, n_free,
            float(gain), float(left_mobility), float(right_mobility),
            float(damping), float(max_dq), float(joint_inset),
            N_INNER=int(n_inner),
            BLOCK=block,
        )
        return ql_out.view(bsz, n_free, 6), qr_out.view(bsz, n_free, 6)


class TritonAlohaDGN:
    """Specialized register-resident Triton 1-Kernel DGN solver for RoboTwin 2.0 ``aloha-agilex``."""

    def __init__(self, kin: AlohaAgileXKinematics, device: torch.device | str):
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        self.device = dev
        self.kin = kin
        self.supported = bool(TRITON_AVAILABLE and dev.type == "cuda")
        self._fallback = TorchDualArmKinematics(kin, dev)
        self._const: dict[str, tuple[float, ...]] = {}
        for side in ("left", "right"):
            ch = kin.chains[side]
            self._const[side] = (
                float(ch.base_pos_w[0]), float(ch.base_pos_w[1]), float(ch.base_pos_w[2]),
                *[float(v) for v in ch.base_rot_w.reshape(-1)],
                *[float(v) for v in ch.link_xyz.reshape(-1)],
                *[float(v) for v in ch.link_rot[2].reshape(-1)],
                *[float(v) for v in ch.link_rot[4].reshape(-1)],
                *[float(v) for v in ch.link_rot[5].reshape(-1)],
                float(ch.tcp_offset[0]),
                *[float(v) for v in ch.q_min],
                *[float(v) for v in ch.q_max],
            )

    def project_single_arm(
        self,
        side: str,
        q_in: torch.Tensor,
        ref_3d: torch.Tensor,
        w_ramp: torch.Tensor,
        *,
        gain_alpha: float = 1.0,
        damping: float = 1.5e-2,
        max_dq: float = 0.25,
        n_inner: int = 4,
    ) -> torch.Tensor:
        if not self.supported:
            return self._fallback.project_single_arm(
                side, q_in, ref_3d, w_ramp,
                gain_alpha=gain_alpha, damping=damping, max_dq=max_dq, n_inner=n_inner,
            )
        bsz, n_free, _ = q_in.shape
        n_total = bsz * n_free
        q_flat = q_in.contiguous().view(n_total, 6).float()
        ref_flat = ref_3d.contiguous().view(n_free, 3).float()
        w_flat = w_ramp.contiguous().view(n_free).float()
        q_out = torch.empty_like(q_flat)
        block = 64
        grid = ((n_total + block - 1) // block,)
        _arx5_single_arm_dgn_kernel[grid](
            q_flat, ref_flat, w_flat, q_out,
            n_total, n_free,
            float(gain_alpha), float(damping), float(max_dq),
            *self._const[side],
            N_INNER=int(n_inner),
            BLOCK=block,
        )
        return q_out.view(bsz, n_free, 6)

    def project_bimanual_relative(
        self,
        ql_in: torch.Tensor,
        qr_in: torch.Tensor,
        ref_3d: torch.Tensor,
        w_ramp: torch.Tensor,
        *,
        gain: float = 1.0,
        left_mobility: float = 0.5,
        right_mobility: float = 0.5,
        damping: float = 1.5e-2,
        max_dq: float = 0.25,
        n_inner: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.supported:
            return self._fallback.project_bimanual_relative(
                ql_in, qr_in, ref_3d, w_ramp,
                gain=gain, left_mobility=left_mobility, right_mobility=right_mobility,
                damping=damping, max_dq=max_dq, n_inner=n_inner,
            )
        bsz, n_free, _ = ql_in.shape
        n_total = bsz * n_free
        ql_flat = ql_in.contiguous().view(n_total, 6).float()
        qr_flat = qr_in.contiguous().view(n_total, 6).float()
        ref_flat = ref_3d.contiguous().view(n_free, 3).float()
        w_flat = w_ramp.contiguous().view(n_free).float()
        ql_out = torch.empty_like(ql_flat)
        qr_out = torch.empty_like(qr_flat)
        chl = self.kin.chains["left"]
        chr_ = self.kin.chains["right"]
        block = 64
        grid = ((n_total + block - 1) // block,)
        _arx5_bimanual_rel_dgn_kernel[grid](
            ql_flat, qr_flat, ref_flat, w_flat, ql_out, qr_out,
            n_total, n_free,
            float(gain), float(left_mobility), float(right_mobility), float(damping), float(max_dq),
            float(chl.base_pos_w[0]), float(chl.base_pos_w[1]), float(chl.base_pos_w[2]),
            *[float(v) for v in chl.base_rot_w.reshape(-1)],
            float(chr_.base_pos_w[0]), float(chr_.base_pos_w[1]), float(chr_.base_pos_w[2]),
            *[float(v) for v in chr_.base_rot_w.reshape(-1)],
            *[float(v) for v in chl.link_xyz.reshape(-1)],
            *[float(v) for v in chl.link_rot[2].reshape(-1)],
            *[float(v) for v in chl.link_rot[4].reshape(-1)],
            *[float(v) for v in chl.link_rot[5].reshape(-1)],
            float(chl.tcp_offset[0]),
            *[float(v) for v in chl.q_min],
            *[float(v) for v in chl.q_max],
            N_INNER=int(n_inner),
            BLOCK=block,
        )
        return ql_out.view(bsz, n_free, 6), qr_out.view(bsz, n_free, 6)
