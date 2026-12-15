"""Pure-CPU unit tests for dual-mode LingBot-Depth + YOLO26s-seg perception (`bkfs.perception`)."""
from __future__ import annotations

import numpy as np

from bkfs.perception import (
    ColorIntrinsics,
    DepthIntrinsics,
    align_depth_to_color,
    localize_target_dual_mode,
)


def _render_synthetic_tabletop_scene(
    *,
    cup_xy: tuple[float, float] = (0.76, 0.04),
    cup_radius: float = 0.042,
    cup_height: float = 0.11,
    include_tall_shaker: bool = True,
    include_bg_bleed_px: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[dict], DepthIntrinsics, np.ndarray]:
    """Synthesize an aligned depth_mm image + YOLO mask_id_map in a tilted overhead camera."""
    w, h = 320, 180
    intr = DepthIntrinsics(fx=240.0, fy=240.0, cx=160.0, cy=90.0, width=w, height=h)

    # Overhead camera at (0.28, 0.0, 0.62) looking down-forward toward (0.76, 0.0, 0.15)
    cam_pos = np.array([0.28, 0.0, 0.62], dtype=np.float64)
    fwd = np.array([0.76, 0.0, 0.15], dtype=np.float64) - cam_pos
    z_cam = fwd / np.linalg.norm(fwd)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_cam = np.cross(z_cam, world_up)
    x_cam /= np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)

    t_base_cam = np.eye(4, dtype=np.float64)
    t_base_cam[:3, 0] = x_cam
    t_base_cam[:3, 1] = y_cam
    t_base_cam[:3, 2] = z_cam
    t_base_cam[:3, 3] = cam_pos
    t_cam_base = np.linalg.inv(t_base_cam)

    table_z = 0.13
    depth_m = np.full((h, w), np.inf, dtype=np.float64)
    mask_id = np.zeros((h, w), dtype=np.uint8)

    def _paint_points(pts_base: np.ndarray, inst_id: int = 0) -> None:
        pts_c = pts_base @ t_cam_base[:3, :3].T + t_cam_base[:3, 3][None, :]
        ok = pts_c[:, 2] > 0.2
        pts_c = pts_c[ok]
        u = np.round(intr.fx * pts_c[:, 0] / pts_c[:, 2] + intr.cx).astype(np.int32)
        v = np.round(intr.fy * pts_c[:, 1] / pts_c[:, 2] + intr.cy).astype(np.int32)
        in_b = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        u, v, z = u[in_b], v[in_b], pts_c[in_b, 2]
        for ui, vi, zi in zip(u, v, z):
            if zi < depth_m[vi, ui]:
                depth_m[vi, ui] = zi
                if inst_id > 0:
                    mask_id[vi, ui] = np.uint8(inst_id)

    # 1. Dense tabletop plane
    gx, gy = np.meshgrid(np.linspace(0.46, 0.94, 140), np.linspace(-0.32, 0.22, 140))
    table_pts = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, table_z)], axis=-1)
    _paint_points(table_pts, inst_id=0)

    # 2. Target cup cylinder (instance id = 1)
    theta = np.linspace(0.0, 2.0 * np.pi, 180)
    zs = np.linspace(table_z + 0.005, table_z + cup_height, 70)
    th_g, z_g = np.meshgrid(theta, zs)
    cup_pts = np.stack(
        [
            cup_xy[0] + cup_radius * np.cos(th_g).ravel(),
            cup_xy[1] + cup_radius * np.sin(th_g).ravel(),
            z_g.ravel(),
        ],
        axis=-1,
    )
    _paint_points(cup_pts, inst_id=1)

    # 3. Tall shaker cylinder (20 cm tall, instance id = 2 — COCO may label shaker as cup!)
    yolo_instances = [{"id": 1, "class_id": 41, "conf": 0.91}]
    if include_tall_shaker:
        zs_s = np.linspace(table_z + 0.005, table_z + 0.20, 90)
        th_s, z_s = np.meshgrid(theta, zs_s)
        shaker_pts = np.stack(
            [
                0.62 + 0.043 * np.cos(th_s).ravel(),
                -0.12 + 0.043 * np.sin(th_s).ravel(),
                z_s.ravel(),
            ],
            axis=-1,
        )
        _paint_points(shaker_pts, inst_id=2)
        yolo_instances.append({"id": 2, "class_id": 41, "conf": 0.72})

    # 4. Simulate 2 px silhouette background bleed inside cup YOLO mask
    if include_bg_bleed_px:
        ys, xs = np.nonzero(mask_id == 1)
        if ys.size > 0:
            y_top = max(0, int(ys.min()) - 2)
            x_lo, x_hi = max(0, int(xs.min())), min(w, int(xs.max()) + 1)
            mask_id[y_top : int(ys.min()), x_lo:x_hi] = 1
            depth_m[y_top : int(ys.min()), x_lo:x_hi] = 1.25  # far background depth

    depth_m[~np.isfinite(depth_m)] = 0.0
    depth_mm = np.round(depth_m * 1000.0).astype(np.uint16)
    return depth_mm, mask_id, yolo_instances, intr, t_base_cam


def test_dual_mode_yolo_fusion_filters_shaker_and_bg_bleed() -> None:
    target_xy = (0.76, 0.05)
    depth_mm, mask_id, yolo_instances, intr, t_base_cam = _render_synthetic_tabletop_scene(
        cup_xy=target_xy, include_tall_shaker=True, include_bg_bleed_px=True
    )

    res = localize_target_dual_mode(
        depth_mm,
        intr,
        t_base_cam,
        mode="lingbot_yolo26",
        mask_id_map=mask_id,
        yolo_instances=yolo_instances,
        min_points=25,
        stride=1,
    )
    assert res.active_source == "lingbot_yolo26"
    assert res.best is not None
    # Tall 20 cm shaker must be rejected by max_height_m=0.145 -> only the real cup remains
    assert len(res.candidates) == 1
    assert res.best.yolo_conf == 0.91
    err_xy = float(np.linalg.norm(res.best.center_base_m[:2] - np.array(target_xy)))
    assert err_xy < 0.015, f"Fused cup XY error too large: {err_xy:.4f} m"


def test_dual_mode_pure_lingbot_and_automatic_fallback() -> None:
    target_xy = (0.72, -0.04)
    depth_mm, mask_id, yolo_instances, intr, t_base_cam = _render_synthetic_tabletop_scene(
        cup_xy=target_xy, include_tall_shaker=True, include_bg_bleed_px=False
    )

    # 1. Explicit pure LingBot-Depth mode ignores YOLO masks
    res_geom = localize_target_dual_mode(
        depth_mm,
        intr,
        t_base_cam,
        mode="lingbot",
        mask_id_map=mask_id,
        yolo_instances=yolo_instances,
        min_points=25,
        stride=1,
    )
    assert res_geom.active_source == "lingbot"
    assert res_geom.best is not None
    assert res_geom.best.yolo_conf is None
    assert float(np.linalg.norm(res_geom.best.center_base_m[:2] - np.array(target_xy))) < 0.015

    # 2. Automatic geometric fallback when YOLO misses on an occluded frame
    res_fb = localize_target_dual_mode(
        depth_mm,
        intr,
        t_base_cam,
        mode="lingbot_yolo26",
        mask_id_map=np.zeros_like(mask_id),
        yolo_instances=[],
        min_points=25,
        stride=1,
    )
    assert res_fb.active_source == "lingbot_geom_fallback"
    assert res_fb.best is not None
    assert float(np.linalg.norm(res_fb.best.center_base_m[:2] - np.array(target_xy))) < 0.015


def test_align_depth_to_color_zbuffer() -> None:
    d_intr = DepthIntrinsics(fx=200.0, fy=200.0, cx=80.0, cy=60.0, width=160, height=120)
    c_intr = ColorIntrinsics(fx=400.0, fy=400.0, cx=160.0, cy=120.0, width=320, height=240)
    depth_mm = np.zeros((120, 160), dtype=np.uint16)
    depth_mm[60, 80] = 1000  # 1.0 m directly on optical axis
    aligned, scaled = align_depth_to_color(
        depth_mm, d_intr, c_intr, np.eye(4, dtype=np.float32), out_width=160, out_height=120
    )
    assert scaled.width == 160 and scaled.height == 120
    assert abs(float(aligned[60, 80]) - 1.0) < 1e-4
