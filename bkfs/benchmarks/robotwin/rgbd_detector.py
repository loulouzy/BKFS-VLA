"""Sensor-only head RGB-D tabletop object localizer in RoboTwin 2.0 world frame.

Estimates 3D handle / object target coordinates directly from the head camera's RGB-D
frame (depth map, RGB image, intrinsics, and extrinsics) without calling any privileged
simulator ``get_pose()`` APIs. Masks out robot arm points using proprioceptive TCPs,
identifies the table plane via Z-histogram peak detection, extracts 1.8 cm voxel
connected components, and recovers task-specific targets (e.g., PCA handle endpoints
for ``lift_pot`` / ``grab_roller``, dome apex for ``click_bell``, blue target pad and
tall red block for ``handover_block``, color-separated cubes for ``stack_blocks_two``).
"""
from __future__ import annotations

from typing import Any

import numpy as np


def detect_robotwin_rgbd(
    obs: dict[str, Any],
    p_l: np.ndarray,
    p_r: np.ndarray,
    task: str,
) -> dict[str, Any]:
    """Detect tabletop target 3D coordinates in RoboTwin world frame from head RGB-D."""
    hc = obs["observation"]["head_camera"]
    depth_m = np.asarray(hc["depth"], dtype=np.float64) * 1e-3
    rgb = np.asarray(hc["rgb"], dtype=np.float64)
    k_mat = np.asarray(hc["intrinsic_cv"], dtype=np.float64)
    ext = np.asarray(hc["extrinsic_cv"], dtype=np.float64)  # 3x4 world -> cam_cv
    r_mat, t_vec = ext[:3, :3], ext[:3, 3]

    h, w = depth_m.shape
    v, u = np.mgrid[0:h:2, 0:w:2]
    z = depth_m[::2, ::2]
    rgb_s = rgb[::2, ::2]
    valid = np.isfinite(z) & (z > 0.15) & (z < 2.0)
    if not np.any(valid):
        return {}
    zv = z[valid]
    xv = (u[valid] - k_mat[0, 2]) * zv / k_mat[0, 0]
    yv = (v[valid] - k_mat[1, 2]) * zv / k_mat[1, 1]
    pts_cam = np.stack([xv, yv, zv], axis=-1)
    pts_w_raw = (pts_cam - t_vec[None, :]) @ r_mat
    cols_raw = rgb_s[valid]

    # Mask out robot arms (forearms + wrists + grippers) using proprioceptive TCPs
    mask_keep = np.ones(len(pts_w_raw), dtype=bool)
    arm_anchors = [
        (np.array([-0.24, -0.58, 0.92]), np.asarray(p_l, dtype=np.float64)),
        (np.array([0.24, -0.58, 0.92]), np.asarray(p_r, dtype=np.float64)),
    ]
    for base_p, tcp_p in arm_anchors:
        for frac in (0.35, 0.55, 0.72, 0.86, 1.0):
            c = (1.0 - frac) * base_p + frac * tcp_p
            mask_keep &= np.sum((pts_w_raw - c[None, :]) ** 2, axis=-1) > (0.105 ** 2)
    pts_w = pts_w_raw[mask_keep]
    cols = cols_raw[mask_keep]
    if len(pts_w) < 60:
        return {}

    in_ws = (
        (pts_w[:, 0] >= -0.34)
        & (pts_w[:, 0] <= 0.34)
        & (pts_w[:, 1] >= -0.25)
        & (pts_w[:, 1] <= 0.30)
        & (pts_w[:, 2] >= 0.68)
        & (pts_w[:, 2] <= 1.10)
    )
    ws = pts_w[in_ws]
    ws_col = cols[in_ws]
    if len(ws) < 50:
        return {}

    z_tab_cand = ws[(ws[:, 2] >= 0.68) & (ws[:, 2] <= 0.80), 2]
    if len(z_tab_cand) < 20:
        return {}
    hist, edges = np.histogram(z_tab_cand, bins=np.arange(0.68, 0.81, 0.008))
    pk = int(np.argmax(hist))
    table_z = float(0.5 * (edges[pk] + edges[pk + 1]))

    if task == "handover_block":
        out_hb: dict[str, Any] = {"table_z": table_z}
        # Static flat blue target pad on tabletop (x > 0.04, near table_z)
        pad_m = (
            (ws[:, 0] >= 0.04)
            & (ws[:, 1] >= 0.05)
            & (ws[:, 2] >= table_z - 0.015)
            & (ws[:, 2] <= table_z + 0.030)
        )
        pad_pts, pad_col = ws[pad_m], ws_col[pad_m]
        if len(pad_pts) >= 8:
            blue_score = pad_col[:, 2] - 0.5 * (pad_col[:, 0] + pad_col[:, 1])
            b_sel = pad_pts[blue_score > 45.0]
            if len(b_sel) >= 6:
                out_hb["tgt_p"] = np.array(
                    [float(np.median(b_sel[:, 0])), float(np.median(b_sel[:, 1])), table_z + 0.010],
                    dtype=np.float64,
                )
        # Tall red block (either on table or held mid-air; use raw cloud since arms are not bright red)
        all_ws = (
            (pts_w_raw[:, 0] >= -0.34)
            & (pts_w_raw[:, 0] <= 0.34)
            & (pts_w_raw[:, 1] >= -0.25)
            & (pts_w_raw[:, 1] <= 0.30)
            & (pts_w_raw[:, 2] >= table_z + 0.020)
            & (pts_w_raw[:, 2] <= table_z + 0.34)
        )
        ab_pts, ab_col = pts_w_raw[all_ws], cols_raw[all_ws]
        if len(ab_pts) >= 6:
            red_score = ab_col[:, 0] - 0.5 * (ab_col[:, 1] + ab_col[:, 2])
            r_sel = ab_pts[red_score > 55.0]
            if len(r_sel) >= 6:
                # Compensate ~2.2 cm front-face camera bias of the 6 cm red block along +Y (camera viewing dir)
                out_hb["box_p"] = np.array(
                    [
                        float(np.median(r_sel[:, 0])),
                        float(np.median(r_sel[:, 1])) + 0.022,
                        float(np.median(r_sel[:, 2])),
                    ],
                    dtype=np.float64,
                )
        return out_hb

    above_m = (ws[:, 2] >= table_z + 0.015) & (ws[:, 2] <= table_z + 0.24)
    above = ws[above_m]
    above_col = ws_col[above_m]
    if len(above) < 15:
        return {"table_z": table_z}

    # 1.8 cm XY voxel connected components
    cell = 0.018
    keys = np.floor(above[:, :2] / cell).astype(np.int64)
    vmap: dict[tuple[int, int], list[int]] = {}
    for idx, k in enumerate(keys):
        vmap.setdefault((int(k[0]), int(k[1])), []).append(idx)

    visited: set[tuple[int, int]] = set()
    clusters = []
    for seed in vmap:
        if seed in visited:
            continue
        stack = [seed]
        c_idx: list[int] = []
        while stack:
            cur = stack.pop()
            if cur in visited or cur not in vmap:
                continue
            visited.add(cur)
            c_idx.extend(vmap[cur])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nxt = (cur[0] + dx, cur[1] + dy)
                    if nxt in vmap and nxt not in visited:
                        stack.append(nxt)
        if len(c_idx) < 12:
            continue
        cp = above[c_idx]
        cc = above_col[c_idx]
        span_xy = np.ptp(cp[:, :2], axis=0)
        clusters.append(
            {
                "pts": cp,
                "cols": cc,
                "n": len(c_idx),
                "med": np.median(cp, axis=0),
                "max_span": float(np.max(span_xy)),
                "height": float(np.percentile(cp[:, 2], 95) - table_z),
                "rgb_mean": np.mean(cc, axis=0),
            }
        )

    if not clusters:
        return {"table_z": table_z}

    if task in ("lift_pot", "grab_roller"):
        # Focus on the central tabletop zone to avoid randomized background clutter props
        central_c = [
            c
            for c in clusters
            if c["max_span"] >= 0.09
            and abs(float(c["med"][0])) <= 0.16
            and -0.18 <= float(c["med"][1]) <= 0.12
            and 0.03 <= c["height"] <= 0.18
        ]
        valid_c = central_c or [c for c in clusters if c["max_span"] >= 0.09 and float(c["med"][1]) <= 0.15]
        target_c = max(valid_c or clusters, key=lambda c: c["n"])
        cp = target_c["pts"]
        # Trim outlier clutter tail points beyond 14 cm from the cluster median in XY
        med_xy = np.median(cp[:, :2], axis=0)
        in_pot = np.linalg.norm(cp[:, :2] - med_xy[None, :], axis=-1) <= 0.18
        if int(np.sum(in_pot)) >= 12:
            cp = cp[in_pot]
        xy = cp[:, :2]
        mu = np.mean(xy, axis=0)
        centered = xy - mu
        cov = centered.T @ centered
        eigvals, eigvecs = np.linalg.eigh(cov)
        u_axis = eigvecs[:, int(np.argmax(eigvals))]
        if u_axis[0] < 0:
            u_axis = -u_axis
        proj = centered @ u_axis
        # Thin side handles protrude ~4 cm past the 4th/96th percentile of the pot body;
        # oblique head view also sees front rim (~1.6 cm in -Y)
        handle_ext = 0.040 if task == "lift_pot" else 0.0
        y_bias = 0.016 if task == "lift_pot" else 0.0
        p_lo = float(np.percentile(proj, 4)) - handle_ext
        p_hi = float(np.percentile(proj, 96)) + handle_ext
        z_handle = float(np.percentile(cp[:, 2], 85)) if task == "lift_pot" else float(np.percentile(cp[:, 2], 60))
        c_l = np.array([mu[0] + p_lo * u_axis[0], mu[1] + p_lo * u_axis[1] + y_bias, z_handle], dtype=np.float64)
        c_r = np.array([mu[0] + p_hi * u_axis[0], mu[1] + p_hi * u_axis[1] + y_bias, z_handle], dtype=np.float64)
        if c_l[0] > c_r[0]:
            c_l, c_r = c_r, c_l
        return {"table_z": table_z, "c_l": c_l, "c_r": c_r}

    if task == "click_bell":
        bell_c = [
            c
            for c in clusters
            if 0.03 <= c["max_span"] <= 0.14 and 0.02 <= c["height"] <= 0.10 and c["med"][1] <= 0.05
        ]
        target_c = max(bell_c or clusters, key=lambda c: c["n"])
        cp = target_c["pts"]
        bell_top = np.array(
            [
                float(np.median(cp[:, 0])),
                float(np.median(cp[:, 1])),
                float(np.percentile(cp[:, 2], 95)),
            ],
            dtype=np.float64,
        )
        return {"table_z": table_z, "bell_top": bell_top}

    if task == "stack_blocks_two":
        small = [c for c in clusters if c["max_span"] <= 0.10 and c["height"] <= 0.10]
        if len(small) < 2:
            small = clusters
        red_scores = [
            (float(c["rgb_mean"][0] - 0.5 * (c["rgb_mean"][1] + c["rgb_mean"][2])), i)
            for i, c in enumerate(small)
        ]
        grn_scores = [
            (float(c["rgb_mean"][1] - 0.5 * (c["rgb_mean"][0] + c["rgb_mean"][2])), i)
            for i, c in enumerate(small)
        ]
        i_red = max(red_scores)[1]
        grn_other = [item for item in grn_scores if item[1] != i_red]
        i_grn = max(grn_other)[1] if grn_other else i_red
        b1 = np.array([small[i_red]["med"][0], small[i_red]["med"][1], table_z + 0.025], dtype=np.float64)
        b2 = np.array([small[i_grn]["med"][0], small[i_grn]["med"][1], table_z + 0.025], dtype=np.float64)
        return {"table_z": table_z, "b1": b1, "b2": b2}

    return {"table_z": table_z}
