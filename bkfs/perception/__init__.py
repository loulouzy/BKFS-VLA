"""Dual-mode real-world RGB-D perception for BKFS-VLA (`LingBot-Depth` + optional `YOLO26s-seg`).

Supports switching cleanly between:
- ``mode="lingbot_yolo26"``: Co-located zero-shot YOLO26s-seg instance masks fused with
  LingBot-Depth v0.5 metric depth completion (clutter-resistant, with automatic fallback to
  pure 3D geometric clustering if a frame is occluded or yields no valid mask).
- ``mode="lingbot"``: Pure LingBot-Depth 3D geometric tabletop cylinder clustering (zero
  2D detector dependency).
"""
from .dual_mode import (
    ColorIntrinsics,
    DepthIntrinsics,
    DualModeLocalizationResult,
    LingBotYoloClient,
    ObjectDetection3D,
    VisionMode,
    align_depth_to_color,
    depth_to_base_points,
    estimate_table_z_from_points,
    list_cylinders_from_points,
    list_cylinders_from_yolo_masks,
    localize_target_dual_mode,
)

__all__ = [
    "ColorIntrinsics",
    "DepthIntrinsics",
    "DualModeLocalizationResult",
    "LingBotYoloClient",
    "ObjectDetection3D",
    "VisionMode",
    "align_depth_to_color",
    "depth_to_base_points",
    "estimate_table_z_from_points",
    "list_cylinders_from_points",
    "list_cylinders_from_yolo_masks",
    "localize_target_dual_mode",
]
