"""Pure-CPU unit tests for BKFS in-loop steering, quantile bridge, and exact RTC seam invariance."""
from __future__ import annotations

import numpy as np
import torch

from bkfs.benchmarks.bench_latency import make_synthetic_dual_arm_kinematics
from bkfs.steering import (
    BKFSSteeringEngine,
    QuantileNormBridge,
    SteerSpec,
    flow_step_schedule,
)


def _make_engine():
    kin = make_synthetic_dual_arm_kinematics()
    q01 = np.full(14, -2.5, dtype=np.float64)
    q99 = np.full(14, 2.5, dtype=np.float64)
    bridge = QuantileNormBridge(q01, q99)
    engine = BKFSSteeringEngine(kin, bridge, device="cpu", action_horizon=50, total_action_dims=32)
    return kin, bridge, engine


def test_quantile_norm_bridge_roundtrip():
    q01 = np.linspace(-2.0, -0.1, 14)
    q99 = np.linspace(0.5, 2.5, 14)
    bridge = QuantileNormBridge(q01, q99)
    q = np.linspace(-1.0, 1.0, 14)[None, :].repeat(50, axis=0)
    assert np.allclose(bridge.unnormalize(bridge.normalize(q)), q, atol=1e-10)
    qt = torch.tensor(q, dtype=torch.float32)
    assert torch.allclose(bridge.unnormalize_torch(bridge.normalize_torch(qt)), qt, atol=1e-5)


def test_flow_step_schedule_monotonic():
    vals = [flow_step_schedule(t, 1.0) for t in (1.0, 0.8, 0.5, 0.2, 0.1)]
    assert all(vals[i] <= vals[i + 1] + 1e-12 for i in range(len(vals) - 1))
    assert vals[-1] == 1.0


def test_inloop_bkfs_converges_preserves_contralateral_and_rtc_seam():
    kin, bridge, engine = _make_engine()
    state = np.zeros(14, dtype=np.float64)
    state[:6] = [0.10, 0.70, -0.75, -0.30, 0.05, 0.0]
    state[6] = 0.8
    state[7:13] = [-0.10, 0.70, -0.75, -0.30, -0.05, 0.0]
    state[13] = 0.8

    pr0, _, _ = kin.fk_and_pos_jacobian("right", state[7:13])
    p_target = pr0 + np.array([0.05, -0.08, 0.03])

    # Constant-target mock denoiser pointing to memorized nominal pose `state`
    x_nom = np.zeros((1, 50, 32), dtype=np.float32)
    x_nom[:, :, :14] = bridge.normalize(state[None, :]).astype(np.float32)
    x_nom_t = torch.from_numpy(x_nom)
    rng = np.random.default_rng(123)
    noise = torch.from_numpy(rng.standard_normal((1, 50, 32)).astype(np.float32))

    def mock_denoiser(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return (x - x_nom_t) / torch.clamp(t[:, None, None], min=1e-3)

    rtc_ref = np.tile(state[None, :], (50, 1))
    rtc_ref[:4, 7] += 0.07  # Distinct frozen prefix seam values

    spec_t05 = SteerSpec(
        method="bkfs_t05",
        mode="right_only",
        right_target_m=tuple(float(v) for v in p_target),
        corridor_speed_mps=0.50,
        step_gain=1.0,
        max_dq=0.25,
        ramp_steps=8,
        rtc_frozen=4,
        rtc_reference_rad=rtc_ref,
    )
    res = engine.denoise_and_steer(mock_denoiser, state, spec_t05, noise=noise, num_steps=10)
    act = res["actions"]

    assert res["steered_steps"] == 5  # Mid-late window t <= 0.5
    # Exact RTC frozen-prefix seam invariance (0.0000 rad error)
    assert np.max(np.abs(act[:4, :14] - rtc_ref[:4, :14])) < 1e-5
    # Contralateral left arm & both grippers must remain untouched
    assert np.max(np.abs(act[4:, :7] - state[None, :7])) < 1e-4
    assert np.max(np.abs(act[4:, 13] - state[13])) < 1e-4
    # Steered right endpoint reduces the ~9.9 cm OOD shift to < 8 mm in 4 damped inner iters
    pr_end, _, _ = kin.fk_and_pos_jacobian("right", act[-1, 7:13])
    assert float(np.linalg.norm(pr_end - p_target)) < 0.008


def test_posthoc_last1_and_waypoint_only_modes():
    kin, bridge, engine = _make_engine()
    state = np.zeros(14, dtype=np.float64)
    state[:6] = [0.10, 0.70, -0.75, -0.30, 0.05, 0.0]
    state[7:13] = [-0.10, 0.70, -0.75, -0.30, -0.05, 0.0]
    pl0, _, _ = kin.fk_and_pos_jacobian("left", state[:6])
    pr0, _, _ = kin.fk_and_pos_jacobian("right", state[7:13])
    rel_tgt = tuple(float(v) for v in ((pl0 - pr0) + np.array([0.03, 0.04, -0.02])))

    x_nom = np.zeros((1, 50, 32), dtype=np.float32)
    x_nom[:, :, :14] = bridge.normalize(state[None, :]).astype(np.float32)
    x_nom_t = torch.from_numpy(x_nom)
    noise = torch.zeros((1, 50, 32), dtype=torch.float32)

    def mock_denoiser(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return (x - x_nom_t) / torch.clamp(t[:, None, None], min=1e-3)

    for method, expected_steps in (("last_1_step", 1), ("posthoc_fullconv", 0), ("waypoint_only_ik", 0)):
        spec = SteerSpec(
            method=method,  # type: ignore[arg-type]
            mode="bimanual_relative",
            rel_target_m=rel_tgt,
            corridor_speed_mps=0.50,
            step_gain=1.0,
            max_dq=0.25,
            ramp_steps=6,
        )
        res = engine.denoise_and_steer(mock_denoiser, state, spec, noise=noise, num_steps=10)
        assert res["steered_steps"] == expected_steps
        act = res["actions"]
        ple, _, _ = kin.fk_and_pos_jacobian("left", act[-1, :6])
        pre, _, _ = kin.fk_and_pos_jacobian("right", act[-1, 7:13])
        assert float(np.linalg.norm((ple - pre) - np.asarray(rel_tgt))) < 0.008


def test_delta_joint_actions_steering_and_rtc_seam():
    kin = make_synthetic_dual_arm_kinematics()
    bridge = QuantileNormBridge(np.full(14, -2.0), np.full(14, 2.0))
    engine = BKFSSteeringEngine(
        kin, bridge, device="cpu", action_horizon=50, total_action_dims=32, delta_joint_actions=True
    )
    state = np.zeros(14, dtype=np.float64)
    state[:6] = [0.10, 0.70, -0.75, -0.30, 0.05, 0.0]
    state[6] = 0.85
    state[7:13] = [-0.10, 0.70, -0.75, -0.30, -0.05, 0.0]
    state[13] = 0.85

    pr0, _, _ = kin.fk_and_pos_jacobian("right", state[7:13])
    p_target = pr0 + np.array([0.05, -0.07, 0.03])

    # Delta model predicts zero joint delta and constant absolute grippers (0.85)
    zero_delta = np.zeros((1, 14), dtype=np.float64)
    zero_delta[0, 6] = state[6]
    zero_delta[0, 13] = state[13]
    x_nom = np.zeros((1, 50, 32), dtype=np.float32)
    x_nom[:, :, :14] = bridge.normalize(zero_delta).astype(np.float32)
    x_nom_t = torch.from_numpy(x_nom)
    noise = torch.zeros((1, 50, 32), dtype=torch.float32)

    def mock_denoiser(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return (x - x_nom_t) / torch.clamp(t[:, None, None], min=1e-3)

    rtc_ref = np.tile(state[None, :], (50, 1))
    rtc_ref[:3, 7] += 0.05
    spec = SteerSpec(
        method="bkfs_t05",
        mode="right_only",
        right_target_m=tuple(float(v) for v in p_target),
        corridor_speed_mps=0.50,
        step_gain=1.0,
        max_dq=0.25,
        ramp_steps=6,
        rtc_frozen=3,
        rtc_reference_rad=rtc_ref,
    )
    res = engine.denoise_and_steer(mock_denoiser, state, spec, noise=noise, num_steps=10)
    act = res["actions"]
    assert np.max(np.abs(act[:3, :14] - rtc_ref[:3, :14])) < 1e-5
    assert np.max(np.abs(act[3:, :7] - state[None, :7])) < 1e-4
    pr_end, _, _ = kin.fk_and_pos_jacobian("right", act[-1, 7:13])
    assert float(np.linalg.norm(pr_end - p_target)) < 0.008
