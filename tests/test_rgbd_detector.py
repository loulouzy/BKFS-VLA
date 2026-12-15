"""Pure-CPU unit tests for RoboTwin sensor-only RGB-D tabletop detector."""
from __future__ import annotations

import numpy as np

from bkfs.benchmarks.robotwin.rgbd_detector import detect_robotwin_rgbd


def _make_topdown_obs(points_w: np.ndarray, colors_rgb: np.ndarray, h: int = 120, w: int = 160) -> dict:
    """Project synthetic 3D world points into an overhead pinhole head camera frame."""
    # Overhead camera at (0, 0, 1.50) looking straight down (-Z_world = +Z_cam)
    r_mat = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    cam_pos = np.array([0.0, 0.0, 1.50], dtype=np.float64)
    t_vec = -r_mat @ cam_pos
    ext = np.hstack([r_mat, t_vec[:, None]])
    fx = fy = 180.0
    cx, cy = w / 2.0, h / 2.0
    k_mat = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    depth_mm = np.full((h, w), np.nan, dtype=np.float32)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)

    pts_cam = points_w @ r_mat.T + t_vec[None, :]
    z = pts_cam[:, 2]
    u = np.round(pts_cam[:, 0] * fx / z + cx).astype(int)
    v = np.round(pts_cam[:, 1] * fy / z + cy).astype(int)
    valid = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (z > 0.2)
    for ui, vi, zi, col in zip(u[valid], v[valid], z[valid], colors_rgb[valid]):
        if np.isnan(depth_mm[vi, ui]) or zi * 1000.0 < depth_mm[vi, ui]:
            depth_mm[vi, ui] = float(zi * 1000.0)
            rgb[vi, ui] = col

    return {
        "observation": {
            "head_camera": {
                "depth": depth_mm,
                "rgb": rgb,
                "intrinsic_cv": k_mat,
                "extrinsic_cv": ext,
            }
        }
    }


def _table_cloud(z_table: float = 0.74) -> tuple[np.ndarray, np.ndarray]:
    gx, gy = np.meshgrid(np.linspace(-0.32, 0.32, 160), np.linspace(-0.24, 0.22, 120))
    pts = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z_table)], axis=-1)
    cols = np.full((len(pts), 3), 180, dtype=np.uint8)
    return pts, cols


def test_detect_lift_pot_handles():
    t_pts, t_col = _table_cloud(0.74)
    # Elongated pot centered at (0.02, -0.06) spanning x in [-0.09, 0.13] (22 cm wide)
    px, py = np.meshgrid(np.linspace(-0.09, 0.13, 90), np.linspace(-0.10, -0.02, 40))
    pot_pts = np.stack([px.ravel(), py.ravel(), np.full(px.size, 0.83)], axis=-1)
    pot_col = np.full((len(pot_pts), 3), 90, dtype=np.uint8)

    obs = _make_topdown_obs(np.vstack([t_pts, pot_pts]), np.vstack([t_col, pot_col]))
    det = detect_robotwin_rgbd(obs, np.array([-0.25, -0.45, 0.90]), np.array([0.25, -0.45, 0.90]), "lift_pot")
    assert "c_l" in det and "c_r" in det
    assert abs(det["table_z"] - 0.74) < 0.015
    assert det["c_l"][0] < -0.05 and det["c_r"][0] > 0.09


def test_detect_stack_blocks_two():
    t_pts, t_col = _table_cloud(0.75)
    bx1, by1 = np.meshgrid(np.linspace(-0.14, -0.09, 14), np.linspace(-0.10, -0.05, 14))
    red_pts = np.stack([bx1.ravel(), by1.ravel(), np.full(bx1.size, 0.80)], axis=-1)
    red_col = np.tile(np.array([230, 30, 30], dtype=np.uint8), (len(red_pts), 1))

    bx2, by2 = np.meshgrid(np.linspace(0.08, 0.13, 14), np.linspace(-0.08, -0.03, 14))
    grn_pts = np.stack([bx2.ravel(), by2.ravel(), np.full(bx2.size, 0.80)], axis=-1)
    grn_col = np.tile(np.array([30, 220, 40], dtype=np.uint8), (len(grn_pts), 1))

    obs = _make_topdown_obs(np.vstack([t_pts, red_pts, grn_pts]), np.vstack([t_col, red_col, grn_col]))
    det = detect_robotwin_rgbd(obs, np.array([-0.25, -0.45, 0.90]), np.array([0.25, -0.45, 0.90]), "stack_blocks_two")
    assert "b1" in det and "b2" in det
    assert np.linalg.norm(det["b1"][:2] - np.array([-0.115, -0.075])) < 0.02
    assert np.linalg.norm(det["b2"][:2] - np.array([0.105, -0.055])) < 0.02


def test_detect_handover_block():
    t_pts, t_col = _table_cloud(0.74)
    # Visible front face of tall red block centered at (-0.14, 0.10, 0.84) (detector adds +2.2cm Y half-depth)
    rx, ry = np.meshgrid(np.linspace(-0.17, -0.11, 20), np.linspace(0.065, 0.091, 20))
    red_pts = np.stack([rx.ravel(), ry.ravel(), np.full(rx.size, 0.86)], axis=-1)
    red_col = np.tile(np.array([235, 25, 25], dtype=np.uint8), (len(red_pts), 1))

    bx, by = np.meshgrid(np.linspace(0.11, 0.21, 28), np.linspace(0.12, 0.22, 28))
    blue_pts = np.stack([bx.ravel(), by.ravel(), np.full(bx.size, 0.748)], axis=-1)
    blue_col = np.tile(np.array([25, 30, 235], dtype=np.uint8), (len(blue_pts), 1))

    obs = _make_topdown_obs(np.vstack([t_pts, red_pts, blue_pts]), np.vstack([t_col, red_col, blue_col]))
    det = detect_robotwin_rgbd(obs, np.array([-0.25, -0.45, 0.90]), np.array([0.25, -0.45, 0.90]), "handover_block")
    assert "box_p" in det and "tgt_p" in det
    assert np.linalg.norm(det["box_p"][:2] - np.array([-0.14, 0.10])) < 0.02
    assert np.linalg.norm(det["tgt_p"][:2] - np.array([0.16, 0.17])) < 0.02
