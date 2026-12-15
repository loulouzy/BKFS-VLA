"""Pure-CPU unit tests for generic URDF kinematics, analytical Jacobians, and DGN solvers."""
from __future__ import annotations

from pathlib import Path
import textwrap

import numpy as np
import pytest
import torch

from bkfs.kinematics import DualArmURDFKinematics, TorchDualArmKinematics

SAMPLE_DUAL_ARM_URDF = textwrap.dedent(
    """\
    <robot name="test_dual_6dof">
      <link name="base_link"/>
      <joint name="l_base" type="fixed">
        <origin xyz="-0.22 -0.10 0.80" rpy="0.0 0.0 0.25"/>
      </joint>
      <joint name="l_j1" type="revolute">
        <origin xyz="0.0 0.0 0.06" rpy="0.0 0.0 0.0"/>
        <axis xyz="0 0 1"/>
        <limit lower="-3.0" upper="3.0"/>
      </joint>
      <joint name="l_j2" type="revolute">
        <origin xyz="0.0 0.0 0.05" rpy="0.1 -0.05 0.0"/>
        <axis xyz="0 1 0"/>
        <limit lower="-0.5" upper="3.0"/>
      </joint>
      <joint name="l_j3" type="revolute">
        <origin xyz="0.26 0.0 0.0" rpy="0.0 0.2 0.0"/>
        <axis xyz="0 1 0"/>
        <limit lower="-2.5" upper="2.5"/>
      </joint>
      <joint name="l_j4" type="revolute">
        <origin xyz="0.24 0.0 0.0" rpy="-0.15 0.0 0.1"/>
        <axis xyz="0 1 0"/>
        <limit lower="-2.2" upper="2.2"/>
      </joint>
      <joint name="l_j5" type="revolute">
        <origin xyz="0.06 0.0 0.0" rpy="0.0 0.0 0.3"/>
        <axis xyz="0 0 1"/>
        <limit lower="-1.8" upper="1.8"/>
      </joint>
      <joint name="l_j6" type="revolute">
        <origin xyz="0.05 0.0 0.0" rpy="0.2 0.0 0.0"/>
        <axis xyz="1 0 0"/>
        <limit lower="-3.1" upper="3.1"/>
      </joint>

      <joint name="r_base" type="fixed">
        <origin xyz="0.22 -0.10 0.80" rpy="0.0 0.0 -0.25"/>
      </joint>
      <joint name="r_j1" type="revolute">
        <origin xyz="0.0 0.0 0.06" rpy="0.0 0.0 0.0"/>
        <axis xyz="0 0 1"/>
        <limit lower="-3.0" upper="3.0"/>
      </joint>
      <joint name="r_j2" type="revolute">
        <origin xyz="0.0 0.0 0.05" rpy="-0.1 -0.05 0.0"/>
        <axis xyz="0 1 0"/>
        <limit lower="-0.5" upper="3.0"/>
      </joint>
      <joint name="r_j3" type="revolute">
        <origin xyz="0.26 0.0 0.0" rpy="0.0 0.2 0.0"/>
        <axis xyz="0 1 0"/>
        <limit lower="-2.5" upper="2.5"/>
      </joint>
      <joint name="r_j4" type="revolute">
        <origin xyz="0.24 0.0 0.0" rpy="0.15 0.0 -0.1"/>
        <axis xyz="0 1 0"/>
        <limit lower="-2.2" upper="2.2"/>
      </joint>
      <joint name="r_j5" type="revolute">
        <origin xyz="0.06 0.0 0.0" rpy="0.0 0.0 -0.3"/>
        <axis xyz="0 0 1"/>
        <limit lower="-1.8" upper="1.8"/>
      </joint>
      <joint name="r_j6" type="revolute">
        <origin xyz="0.05 0.0 0.0" rpy="-0.2 0.0 0.0"/>
        <axis xyz="1 0 0"/>
        <limit lower="-3.1" upper="3.1"/>
      </joint>
    </robot>
    """
)


@pytest.fixture()
def test_kin(tmp_path: Path) -> DualArmURDFKinematics:
    urdf = tmp_path / "dual_arm.urdf"
    urdf.write_text(SAMPLE_DUAL_ARM_URDF, encoding="utf-8")
    return DualArmURDFKinematics.from_urdf(
        urdf,
        left_base_joints=("l_base",),
        right_base_joints=("r_base",),
        left_joint_names=tuple(f"l_j{k}" for k in range(1, 7)),
        right_joint_names=tuple(f"r_j{k}" for k in range(1, 7)),
        world_pos=(0.0, -0.60, 0.0),
        world_quat_wxyz=(np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)),
        tcp_offset=(0.12, 0.01, -0.02),
    )


def test_analytical_jacobian_matches_finite_difference(test_kin: DualArmURDFKinematics):
    eps = 1e-6
    for side in ("left", "right"):
        q = np.array([0.25, 0.75, -0.80, -0.35, 0.20, -0.15], dtype=np.float64)
        _, _, jac = test_kin.fk_and_pos_jacobian(side, q)
        j_num = np.zeros((3, 6), dtype=np.float64)
        for i in range(6):
            qp = q.copy(); qp[i] += eps
            qm = q.copy(); qm[i] -= eps
            pp, _, _ = test_kin.fk_and_pos_jacobian(side, qp)
            pm, _, _ = test_kin.fk_and_pos_jacobian(side, qm)
            j_num[:, i] = (pp - pm) / (2.0 * eps)
        assert np.max(np.abs(jac - j_num)) < 1e-7


def test_batch_fk_and_torch_parity(test_kin: DualArmURDFKinematics):
    tkin = TorchDualArmKinematics(test_kin, device="cpu")
    rng = np.random.default_rng(7)
    q_batch = rng.uniform(-0.6, 0.8, size=(12, 6))
    for side in ("left", "right"):
        p_np, j_np = test_kin.fk_and_pos_jacobian_batch(side, q_batch)
        p_t, j_t = tkin.fk_and_pos_jacobian(side, torch.tensor(q_batch, dtype=torch.float32))
        assert np.max(np.abs(p_t.numpy() - p_np)) < 1e-5
        assert np.max(np.abs(j_t.numpy() - j_np)) < 1e-5


def test_single_arm_and_bimanual_relative_dgn_converge(test_kin: DualArmURDFKinematics):
    ql = np.array([[0.15, 0.70, -0.80, -0.30, 0.10, 0.0]], dtype=np.float64)
    qr = np.array([[-0.15, 0.70, -0.80, -0.30, -0.10, 0.0]], dtype=np.float64)

    pr0, _, _ = test_kin.fk_and_pos_jacobian("right", qr[0])
    p_target = pr0[None, :] + np.array([[0.06, -0.09, 0.04]])
    q_cur = qr.copy()
    for _ in range(15):
        dq, err = test_kin.single_arm_dgn_batch("right", q_cur, p_target)
        q_cur = q_cur + dq
    assert float(err[0]) < 1e-3

    pl0, _, _ = test_kin.fk_and_pos_jacobian("left", ql[0])
    rel_target = (pl0 - pr0)[None, :] + np.array([[0.04, 0.05, -0.03]])
    ql_c, qr_c = ql.copy(), qr.copy()
    for _ in range(15):
        dql, dqr, rerr = test_kin.bimanual_relative_dgn_batch(ql_c, qr_c, rel_target, left_mobility=0.8, right_mobility=0.2)
        ql_c = ql_c + dql
        qr_c = qr_c + dqr
    assert float(rerr[0]) < 1e-3
    # Higher left mobility must produce larger left joint displacement than right
    assert np.linalg.norm(ql_c - ql) > np.linalg.norm(qr_c - qr)
