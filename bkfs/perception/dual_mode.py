"""Dual-mode metric 3D object localization combining LingBot-Depth and optional YOLO26s-seg.

Pure-NumPy geometric fusion & cylinder center estimation with a lightweight subprocess client
(`LingBotYoloClient`) for querying the persistent GPU worker (`bkfs.perception.lingbot_yolo_worker`)
from CPU-only robot control or GUI environments.
"""
from __future__ import annotations

from dataclasses import dataclass
import io
import json
from pathlib import Path
import subprocess
import sys
import threading
from typing import Literal

import numpy as np

VisionMode = Literal["lingbot_yolo26", "lingbot"]


@dataclass(frozen=True)
class DepthIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int


@dataclass(frozen=True)
class ColorIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    dist_coeffs: tuple[float, ...] = ()


@dataclass(frozen=True)
class ObjectDetection3D:
    center_base_m: np.ndarray   # (3,) target 3D grasp point in robot base frame
    table_z_m: float
    point_count: int
    radius_est_m: float
    height_est_m: float
    yolo_conf: float | None = None


@dataclass(frozen=True)
class DualModeLocalizationResult:
    requested_mode: VisionMode
    active_source: str          # "lingbot_yolo26", "lingbot", or "lingbot_geom_fallback"
    table_z_m: float | None
    candidates: list[ObjectDetection3D]

    @property
    def best(self) -> ObjectDetection3D | None:
        return self.candidates[0] if self.candidates else None


def align_depth_to_color(
    depth_mm: np.ndarray,
    depth_intrinsics: DepthIntrinsics,
    color_intrinsics: ColorIntrinsics,
    t_color_depth: np.ndarray,
    *,
    out_width: int = 640,
    out_height: int = 360,
    min_depth_m: float = 0.15,
    max_depth_m: float = 3.0,
) -> tuple[np.ndarray, DepthIntrinsics]:
    """Z-buffered projection of raw uint16 depth (mm) onto the target RGB plane via `T_{color<-depth}`."""
    d_m = np.asarray(depth_mm, dtype=np.float32) * 1e-3
    sx = float(out_width) / float(color_intrinsics.width)
    sy = float(out_height) / float(color_intrinsics.height)
    fx_c = float(color_intrinsics.fx) * sx
    fy_c = float(color_intrinsics.fy) * sy
    cx_c = float(color_intrinsics.cx) * sx
    cy_c = float(color_intrinsics.cy) * sy
    scaled_intr = DepthIntrinsics(
        fx=fx_c, fy=fy_c, cx=cx_c, cy=cy_c, width=int(out_width), height=int(out_height)
    )

    ys, xs = np.nonzero(np.isfinite(d_m) & (d_m >= min_depth_m) & (d_m <= max_depth_m))
    if ys.size == 0:
        return np.zeros((out_height, out_width), dtype=np.float32), scaled_intr

    zs = d_m[ys, xs]
    x_d = (xs.astype(np.float32) - float(depth_intrinsics.cx)) * zs / float(depth_intrinsics.fx)
    y_d = (ys.astype(np.float32) - float(depth_intrinsics.cy)) * zs / float(depth_intrinsics.fy)
    p_d = np.stack([x_d, y_d, zs], axis=-1)
    t = np.asarray(t_color_depth, dtype=np.float32)
    p_c = p_d @ t[:3, :3].T + t[:3, 3][None, :]
    valid_c = p_c[:, 2] >= min_depth_m
    if not np.any(valid_c):
        return np.zeros((out_height, out_width), dtype=np.float32), scaled_intr

    p_c = p_c[valid_c]
    u_c = np.round(fx_c * p_c[:, 0] / p_c[:, 2] + cx_c).astype(np.int32)
    v_c = np.round(fy_c * p_c[:, 1] / p_c[:, 2] + cy_c).astype(np.int32)
    in_b = (u_c >= 0) & (u_c < out_width) & (v_c >= 0) & (v_c < out_height)
    if not np.any(in_b):
        return np.zeros((out_height, out_width), dtype=np.float32), scaled_intr

    u_c, v_c, z_c = u_c[in_b], v_c[in_b], p_c[in_b, 2]
    aligned = np.full((out_height, out_width), np.inf, dtype=np.float32)
    order = np.argsort(z_c)[::-1]
    aligned[v_c[order], u_c[order]] = z_c[order]
    aligned[~np.isfinite(aligned)] = 0.0
    return aligned, scaled_intr


def depth_to_base_points(
    depth_mm: np.ndarray,
    intrinsics: DepthIntrinsics,
    t_base_cam: np.ndarray,
    *,
    stride: int = 2,
    min_depth_m: float = 0.25,
    max_depth_m: float = 1.60,
) -> np.ndarray:
    """Back-project aligned depth (mm) into metric 3D points `(N, 3)` in the robot base frame."""
    dep = np.asarray(depth_mm, dtype=np.float64)[::stride, ::stride] * 1e-3
    h, w = dep.shape
    v_grid, u_grid = np.mgrid[0:h, 0:w]
    u = u_grid * stride
    v = v_grid * stride
    valid = np.isfinite(dep) & (dep >= min_depth_m) & (dep <= max_depth_m)
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float64)
    z = dep[valid]
    x = (u[valid] - intrinsics.cx) * z / intrinsics.fx
    y = (v[valid] - intrinsics.cy) * z / intrinsics.fy
    pts_cam = np.stack([x, y, z], axis=-1)
    t = np.asarray(t_base_cam, dtype=np.float64)
    return pts_cam @ t[:3, :3].T + t[:3, 3][None, :]


def estimate_table_z_from_points(
    pts_base: np.ndarray,
    *,
    workspace_x: tuple[float, float] = (0.45, 0.95),
    workspace_y: tuple[float, float] = (-0.35, 0.25),
    workspace_z: tuple[float, float] = (-0.05, 0.45),
) -> tuple[float | None, np.ndarray]:
    """Estimate tabletop height `table_z` via a 1 cm Z-histogram peak, returning `(table_z, ws_pts)`."""
    if len(pts_base) < 50:
        return None, np.empty((0, 3), dtype=np.float64)
    in_box = (
        (pts_base[:, 0] >= workspace_x[0]) & (pts_base[:, 0] <= workspace_x[1])
        & (pts_base[:, 1] >= workspace_y[0]) & (pts_base[:, 1] <= workspace_y[1])
        & (pts_base[:, 2] >= workspace_z[0]) & (pts_base[:, 2] <= workspace_z[1])
    )
    ws = pts_base[in_box]
    if len(ws) < 50:
        return None, ws
    hist, edges = np.histogram(ws[:, 2], bins=np.arange(workspace_z[0], workspace_z[1] + 0.01, 0.01))
    peak_idx = int(np.argmax(hist))
    table_z = float(0.5 * (edges[peak_idx] + edges[peak_idx + 1]))
    return table_z, ws


def _apply_exclusion_spheres(
    pts: np.ndarray,
    exclusion_spheres: list[tuple[np.ndarray, float]] | None,
) -> np.ndarray:
    """Optionally drop points inside robot-arm/shaker spherical exclusion zones `(center_3d, radius_m)`."""
    if not exclusion_spheres or len(pts) == 0:
        return pts
    keep = np.ones(len(pts), dtype=bool)
    for center, radius in exclusion_spheres:
        c = np.asarray(center, dtype=np.float64).reshape(1, 3)
        d2 = np.sum((pts - c) ** 2, axis=-1)
        keep &= d2 > float(radius) ** 2
    return pts[keep]


def _fit_cylinder_candidate(
    c_pts: np.ndarray,
    table_z: float,
    *,
    grasp_height_offset_m: float,
    cam_xy: np.ndarray | None,
    prior_xy: np.ndarray | None,
    min_radius_m: float,
    max_radius_m: float,
    min_height_m: float,
    max_height_m: float,
    nominal_radius_m: float,
    nominal_height_m: float,
    min_ray_radius_m: float,
    front_percentile: float,
    yolo_conf: float | None = None,
) -> tuple[float, ObjectDetection3D] | None:
    """Fit a front-arc ray-compensated 3D cylinder center and score one tabletop object cluster."""
    xy_med = np.median(c_pts[:, :2], axis=0)
    if cam_xy is not None:
        ray = xy_med - cam_xy
        ray_norm = float(np.linalg.norm(ray))
        if ray_norm > 1e-4:
            u_ray = ray / ray_norm
            u_perp = np.array([-u_ray[1], u_ray[0]], dtype=np.float64)
            rel = c_pts[:, :2] - cam_xy[None, :]
            proj_along = rel @ u_ray
            proj_lat = rel @ u_perp
            rad_lat = 0.5 * float(np.percentile(proj_lat, 95) - np.percentile(proj_lat, 5))
            rad_est = float(np.clip(rad_lat, float(min_ray_radius_m), max_radius_m))
            d_front = float(np.percentile(proj_along, float(front_percentile)))
            lat_mid = 0.5 * float(np.percentile(proj_lat, 95) + np.percentile(proj_lat, 5))
            xy_center = cam_xy + (d_front + rad_est) * u_ray + lat_mid * u_perp
            rad_est_out = rad_lat
        else:
            xy_center = xy_med
            rad_est_out = float(np.percentile(np.linalg.norm(c_pts[:, :2] - xy_center[None, :], axis=-1), 90))
    else:
        xy_center = xy_med
        rad_est_out = float(np.percentile(np.linalg.norm(c_pts[:, :2] - xy_center[None, :], axis=-1), 90))

    height = float(np.percentile(c_pts[:, 2], 95) - table_z)
    if not (min_radius_m <= rad_est_out <= max_radius_m and min_height_m <= height <= max_height_m):
        return None

    score = (
        float(np.sqrt(len(c_pts)))
        * float(np.exp(-((rad_est_out - nominal_radius_m) / 0.025) ** 2))
        * float(np.exp(-((height - nominal_height_m) / 0.040) ** 2))
    )
    if yolo_conf is not None:
        score *= 0.5 + 0.5 * float(np.clip(yolo_conf, 0.0, 1.0))
    if prior_xy is not None:
        dist_prior = float(np.linalg.norm(xy_center - prior_xy))
        score *= float(np.exp(-0.5 * (dist_prior / 0.22) ** 2))

    center_base = np.array([xy_center[0], xy_center[1], table_z + grasp_height_offset_m], dtype=np.float64)
    return (
        score,
        ObjectDetection3D(
            center_base_m=center_base,
            table_z_m=table_z,
            point_count=len(c_pts),
            radius_est_m=rad_est_out,
            height_est_m=height,
            yolo_conf=round(float(yolo_conf), 3) if yolo_conf is not None else None,
        ),
    )


def list_cylinders_from_points(
    pts_base: np.ndarray,
    *,
    workspace_x: tuple[float, float] = (0.45, 0.95),
    workspace_y: tuple[float, float] = (-0.35, 0.25),
    workspace_z: tuple[float, float] = (-0.05, 0.45),
    height_above_table_m: tuple[float, float] = (0.03, 0.20),
    grasp_height_offset_m: float = 0.093,
    camera_pos_base: np.ndarray | None = None,
    prior_xy_base: tuple[float, float] | None = None,
    exclusion_spheres: list[tuple[np.ndarray, float]] | None = None,
    min_radius_m: float = 0.018,
    max_radius_m: float = 0.085,
    min_height_m: float = 0.055,
    max_height_m: float = 0.145,
    nominal_radius_m: float = 0.040,
    nominal_height_m: float = 0.105,
    min_ray_radius_m: float = 0.025,
    front_percentile: float = 5.0,
    min_points: int = 80,
    voxel_size_m: float = 0.02,
) -> tuple[float | None, list[ObjectDetection3D]]:
    """Pure 3D geometric tabletop cylinder detector (LingBot-Depth only, no 2D detector)."""
    table_z, ws = estimate_table_z_from_points(
        pts_base,
        workspace_x=workspace_x,
        workspace_y=workspace_y,
        workspace_z=workspace_z,
    )
    if table_z is None:
        return None, []

    above = ws[
        (ws[:, 2] >= table_z + height_above_table_m[0])
        & (ws[:, 2] <= table_z + height_above_table_m[1])
    ]
    above = _apply_exclusion_spheres(above, exclusion_spheres)
    if len(above) < max(20, int(min_points)):
        return table_z, []

    keys = np.floor(above[:, :2] / float(voxel_size_m)).astype(np.int64)
    voxel_map: dict[tuple[int, int], list[int]] = {}
    for idx, k in enumerate(keys):
        voxel_map.setdefault((int(k[0]), int(k[1])), []).append(idx)

    visited: set[tuple[int, int]] = set()
    scored: list[tuple[float, ObjectDetection3D]] = []
    cam_xy = np.asarray(camera_pos_base, dtype=np.float64)[:2] if camera_pos_base is not None else None
    prior_xy = np.asarray(prior_xy_base, dtype=np.float64)[:2] if prior_xy_base is not None else None

    for seed in voxel_map:
        if seed in visited:
            continue
        stack = [seed]
        comp: list[int] = []
        while stack:
            cur = stack.pop()
            if cur in visited or cur not in voxel_map:
                continue
            visited.add(cur)
            comp.extend(voxel_map[cur])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nxt = (cur[0] + dx, cur[1] + dy)
                    if nxt in voxel_map and nxt not in visited:
                        stack.append(nxt)
        if len(comp) < max(20, int(min_points)):
            continue
        fitted = _fit_cylinder_candidate(
            above[comp],
            table_z,
            grasp_height_offset_m=grasp_height_offset_m,
            cam_xy=cam_xy,
            prior_xy=prior_xy,
            min_radius_m=min_radius_m,
            max_radius_m=max_radius_m,
            min_height_m=min_height_m,
            max_height_m=max_height_m,
            nominal_radius_m=nominal_radius_m,
            nominal_height_m=nominal_height_m,
            min_ray_radius_m=min_ray_radius_m,
            front_percentile=front_percentile,
        )
        if fitted is not None:
            scored.append(fitted)

    scored.sort(key=lambda item: item[0], reverse=True)
    return table_z, [det for _, det in scored]


def list_cylinders_from_yolo_masks(
    depth_mm: np.ndarray,
    mask_id_map: np.ndarray | None,
    yolo_instances: list[dict],
    t_base_cam: np.ndarray,
    intrinsics: DepthIntrinsics,
    table_z: float,
    *,
    workspace_x: tuple[float, float] = (0.45, 0.95),
    workspace_y: tuple[float, float] = (-0.35, 0.25),
    workspace_z: tuple[float, float] = (-0.05, 0.45),
    height_above_table_m: tuple[float, float] = (0.03, 0.20),
    grasp_height_offset_m: float = 0.093,
    camera_pos_base: np.ndarray | None = None,
    prior_xy_base: tuple[float, float] | None = None,
    exclusion_spheres: list[tuple[np.ndarray, float]] | None = None,
    min_radius_m: float = 0.018,
    max_radius_m: float = 0.085,
    min_height_m: float = 0.055,
    max_height_m: float = 0.145,
    nominal_radius_m: float = 0.040,
    nominal_height_m: float = 0.105,
    min_ray_radius_m: float = 0.025,
    front_percentile: float = 5.0,
    min_points: int = 80,
    stride: int = 2,
    min_depth_m: float = 0.25,
    max_depth_m: float = 1.60,
    fg_band_behind_m: float = 0.12,
    fg_band_front_m: float = 0.04,
) -> list[ObjectDetection3D]:
    """Fuse 2D YOLO26s-seg instance masks with aligned LingBot-Depth to localize 3D objects.

    Each detected 2D mask is back-projected into the robot base frame, filtered to the 3D
    workspace and height band, trimmed along the camera viewing ray around the foreground
    20th percentile (eliminating 1-3 px mask-boundary background bleed), and fitted with the
    same ray-compensated cylinder center estimator as pure geometric localization.
    """
    if not yolo_instances or mask_id_map is None or depth_mm is None:
        return []
    dep = np.asarray(depth_mm, dtype=np.float64)[::stride, ::stride] * 1e-3
    mid = np.asarray(mask_id_map, dtype=np.uint8)[::stride, ::stride]
    if dep.shape != mid.shape:
        return []

    t = np.asarray(t_base_cam, dtype=np.float64)
    cam_pos = np.asarray(camera_pos_base, dtype=np.float64) if camera_pos_base is not None else t[:3, 3]
    cam_xy = cam_pos[:2]
    prior_xy = np.asarray(prior_xy_base, dtype=np.float64)[:2] if prior_xy_base is not None else None

    h, w = dep.shape
    v_grid, u_grid = np.mgrid[0:h, 0:w]
    u_full = u_grid * stride
    v_full = v_grid * stride
    valid_depth = np.isfinite(dep) & (dep >= min_depth_m) & (dep <= max_depth_m)

    z_lo = float(table_z) + float(height_above_table_m[0])
    z_hi = float(table_z) + float(height_above_table_m[1])
    scored: list[tuple[float, ObjectDetection3D]] = []

    for meta in yolo_instances:
        inst_id = int(meta.get("id", 0))
        if inst_id <= 0:
            continue
        conf = float(meta.get("conf", 0.0))
        sel = valid_depth & (mid == inst_id)
        if int(sel.sum()) < max(20, int(min_points)):
            continue

        z = dep[sel]
        x = (u_full[sel] - intrinsics.cx) * z / intrinsics.fx
        y = (v_full[sel] - intrinsics.cy) * z / intrinsics.fy
        pts_cam = np.stack([x, y, z], axis=-1)
        pts = pts_cam @ t[:3, :3].T + t[:3, 3][None, :]

        in_ws = (
            (pts[:, 0] >= workspace_x[0]) & (pts[:, 0] <= workspace_x[1])
            & (pts[:, 1] >= workspace_y[0]) & (pts[:, 1] <= workspace_y[1])
            & (pts[:, 2] >= max(workspace_z[0], z_lo)) & (pts[:, 2] <= min(workspace_z[1], z_hi))
        )
        pts = _apply_exclusion_spheres(pts[in_ws], exclusion_spheres)
        if len(pts) < max(20, int(min_points)):
            continue

        d_cam = np.linalg.norm(pts - cam_pos[None, :], axis=-1)
        d_fg = float(np.percentile(d_cam, 20.0))
        pts = pts[(d_cam >= d_fg - fg_band_front_m) & (d_cam <= d_fg + fg_band_behind_m)]
        if len(pts) < max(20, int(min_points)):
            continue

        fitted = _fit_cylinder_candidate(
            pts,
            table_z,
            grasp_height_offset_m=grasp_height_offset_m,
            cam_xy=cam_xy,
            prior_xy=prior_xy,
            min_radius_m=min_radius_m,
            max_radius_m=max_radius_m,
            min_height_m=min_height_m,
            max_height_m=max_height_m,
            nominal_radius_m=nominal_radius_m,
            nominal_height_m=nominal_height_m,
            min_ray_radius_m=min_ray_radius_m,
            front_percentile=front_percentile,
            yolo_conf=conf,
        )
        if fitted is not None:
            scored.append(fitted)

    scored.sort(key=lambda item: item[0], reverse=True)
    return [det for _, det in scored]


def localize_target_dual_mode(
    depth_mm: np.ndarray,
    intrinsics: DepthIntrinsics,
    t_base_cam: np.ndarray,
    *,
    mode: VisionMode = "lingbot_yolo26",
    mask_id_map: np.ndarray | None = None,
    yolo_instances: list[dict] | None = None,
    workspace_x: tuple[float, float] = (0.45, 0.95),
    workspace_y: tuple[float, float] = (-0.35, 0.25),
    workspace_z: tuple[float, float] = (-0.05, 0.45),
    height_above_table_m: tuple[float, float] = (0.03, 0.20),
    grasp_height_offset_m: float = 0.093,
    prior_xy_base: tuple[float, float] | None = None,
    exclusion_spheres: list[tuple[np.ndarray, float]] | None = None,
    max_height_m: float = 0.145,
    min_points: int = 80,
    stride: int = 2,
) -> DualModeLocalizationResult:
    """Unified dual-mode 3D localizer with instant switching and automatic geometric fallback.

    - ``mode="lingbot_yolo26"``: First fuses ``mask_id_map`` + ``yolo_instances`` with metric
      depth; if no valid instance passes 3D workspace/height checks, seamlessly falls back to
      pure 3D geometric clustering (``active_source="lingbot_geom_fallback"``).
    - ``mode="lingbot"``: Skips 2D masks and runs pure 3D geometric clustering directly.
    """
    pts_base = depth_to_base_points(depth_mm, intrinsics, t_base_cam, stride=stride)
    table_z, _ = estimate_table_z_from_points(
        pts_base,
        workspace_x=workspace_x,
        workspace_y=workspace_y,
        workspace_z=workspace_z,
    )
    if table_z is None:
        return DualModeLocalizationResult(mode, mode, None, [])

    cam_pos = np.asarray(t_base_cam, dtype=np.float64)[:3, 3]
    if mode == "lingbot_yolo26" and mask_id_map is not None and yolo_instances:
        fused = list_cylinders_from_yolo_masks(
            depth_mm,
            mask_id_map,
            yolo_instances,
            t_base_cam,
            intrinsics,
            table_z,
            workspace_x=workspace_x,
            workspace_y=workspace_y,
            workspace_z=workspace_z,
            height_above_table_m=height_above_table_m,
            grasp_height_offset_m=grasp_height_offset_m,
            camera_pos_base=cam_pos,
            prior_xy_base=prior_xy_base,
            exclusion_spheres=exclusion_spheres,
            max_height_m=max_height_m,
            min_points=min_points,
            stride=stride,
        )
        if fused:
            return DualModeLocalizationResult(mode, "lingbot_yolo26", table_z, fused)

    _, geom = list_cylinders_from_points(
        pts_base,
        workspace_x=workspace_x,
        workspace_y=workspace_y,
        workspace_z=workspace_z,
        height_above_table_m=height_above_table_m,
        grasp_height_offset_m=grasp_height_offset_m,
        camera_pos_base=cam_pos,
        prior_xy_base=prior_xy_base,
        exclusion_spheres=exclusion_spheres,
        max_height_m=max_height_m,
        min_points=min_points,
    )
    source = "lingbot_geom_fallback" if mode == "lingbot_yolo26" else "lingbot"
    return DualModeLocalizationResult(mode, source, table_z, geom)


class LingBotYoloClient:
    """Thread-safe subprocess client for the co-located LingBot-Depth + YOLO26s-seg GPU worker."""

    def __init__(
        self,
        *,
        python_executable: str | Path = sys.executable,
        lingbot_ckpt: str = "robbyant/lingbot-depth-pretrain-vitl-14-v0.5",
        yolo_ckpt: str | None = "yolo26s-seg.pt",
        yolo_classes: tuple[int, ...] = (41,),
        yolo_conf: float = 0.25,
        device: str = "cuda",
        lingbot_repo_dir: str | Path | None = None,
    ) -> None:
        self._python = str(python_executable)
        self._lingbot_ckpt = str(lingbot_ckpt)
        self._yolo_ckpt = "" if yolo_ckpt is None else str(yolo_ckpt)
        self._yolo_classes = tuple(int(c) for c in yolo_classes)
        self._yolo_conf = float(yolo_conf)
        self._device = str(device)
        self._lingbot_repo_dir = str(lingbot_repo_dir) if lingbot_repo_dir else ""
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self.ready_info: dict = {}

    def start(self) -> dict:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return self.ready_info
            cmd = [
                self._python,
                "-m",
                "bkfs.perception.lingbot_yolo_worker",
                "--lingbot-ckpt",
                self._lingbot_ckpt,
                "--yolo-ckpt",
                self._yolo_ckpt,
                "--yolo-classes",
                ",".join(str(c) for c in self._yolo_classes),
                "--yolo-conf",
                str(self._yolo_conf),
                "--device",
                self._device,
            ]
            if self._lingbot_repo_dir:
                cmd.extend(["--lingbot-repo", self._lingbot_repo_dir])
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            assert self._proc.stdout is not None
            line = self._proc.stdout.readline().decode("utf-8", errors="replace").strip()
            if not line:
                err = self._proc.stderr.read().decode("utf-8", errors="replace") if self._proc.stderr else ""
                raise RuntimeError(f"LingBot+YOLO worker exited before ready: {err}")
            info = json.loads(line)
            if not info.get("ready"):
                raise RuntimeError(f"LingBot+YOLO worker failed to initialize: {info.get('error')}")
            self.ready_info = info
            return info

    def infer(
        self,
        rgb_uint8: np.ndarray,
        aligned_depth_m: np.ndarray,
        intrinsics: DepthIntrinsics,
        *,
        use_yolo_seg: bool = True,
        yolo_conf: float | None = None,
        resolution_level: int = 5,
    ) -> tuple[np.ndarray, np.ndarray | None, list[dict], dict]:
        """Run depth completion (+ optional YOLO26s-seg) in one persistent GPU round-trip.

        Returns ``(completed_depth_mm, mask_id_map_or_None, yolo_instances, meta)``.
        """
        self.start()
        rgb = np.ascontiguousarray(rgb_uint8, dtype=np.uint8)
        dep = np.ascontiguousarray(aligned_depth_m, dtype=np.float32)
        h, w = int(dep.shape[0]), int(dep.shape[1])
        if rgb.shape[:2] != (h, w):
            from PIL import Image

            rgb = np.asarray(Image.fromarray(rgb).resize((w, h), Image.BILINEAR), dtype=np.uint8)
            rgb = np.ascontiguousarray(rgb)

        rgb_bytes = rgb.tobytes()
        dep_bytes = dep.tobytes()
        req = {
            "width": w,
            "height": h,
            "rgb_format": "rgb",
            "rgb_bytes": len(rgb_bytes),
            "depth_bytes": len(dep_bytes),
            "fx": float(intrinsics.fx),
            "fy": float(intrinsics.fy),
            "cx": float(intrinsics.cx),
            "cy": float(intrinsics.cy),
            "resolution_level": int(resolution_level),
            "yolo_seg": bool(use_yolo_seg),
            "yolo_conf": float(self._yolo_conf if yolo_conf is None else yolo_conf),
        }
        with self._lock:
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            self._proc.stdin.write((json.dumps(req) + "\n").encode("utf-8"))
            self._proc.stdin.write(rgb_bytes)
            self._proc.stdin.write(dep_bytes)
            self._proc.stdin.flush()

            resp_line = self._proc.stdout.readline().decode("utf-8", errors="replace").strip()
            resp = json.loads(resp_line)
            if not resp.get("ok"):
                raise RuntimeError(f"LingBot+YOLO worker inference failed: {resp.get('error')}")
            d_n = int(resp["depth_bytes"])
            m_n = int(resp.get("mask_bytes", 0))
            d_raw = _read_exact(self._proc.stdout, d_n)
            m_raw = _read_exact(self._proc.stdout, m_n) if m_n > 0 else b""

        depth_mm = np.frombuffer(d_raw, dtype=np.uint16).reshape(h, w).copy()
        mask_map = np.frombuffer(m_raw, dtype=np.uint8).reshape(h, w).copy() if m_raw else None
        return depth_mm, mask_map, list(resp.get("yolo_instances", [])), resp

    def close(self) -> None:
        with self._lock:
            if self._proc is None:
                return
            try:
                if self._proc.stdin and self._proc.poll() is None:
                    self._proc.stdin.write(b'{"cmd":"quit"}\n')
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=3.0)
            except Exception:
                self._proc.kill()
            finally:
                self._proc = None


def _read_exact(stream: io.BufferedReader, n: int) -> bytes:
    if n <= 0:
        return b""
    chunks: list[bytes] = []
    rem = n
    while rem > 0:
        buf = stream.read(rem)
        if not buf:
            raise EOFError(f"Unexpected EOF while reading {n} bytes (remaining {rem})")
        chunks.append(buf)
        rem -= len(buf)
    return b"".join(chunks)
