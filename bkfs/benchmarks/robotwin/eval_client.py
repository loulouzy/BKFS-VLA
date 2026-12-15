"""RoboTwin 2.0 Resumable Closed-Loop Bimanual Benchmark Client (Runs inside RoboTwin Python).

Evaluates matched verified feasible seeds across up to 10 standardized RoboTwin 2.0 tasks under
official ``demo_randomized`` or ``demo_clean`` settings, supporting both simulator-pose (``oracle``)
and sensor-only head RGB-D (``rgbd``) target localization.

Supported methods:
  - ``unsteered``        : Frozen pi0.5
  - ``posthoc_fullconv`` : Full-convergence post-hoc IK (N=20, identical dual-arm/relative targets)
  - ``single_arm``       : In-loop Triton flow steering on a single arm only (ablation)
  - ``bkfs``             : Full 10-step annealed in-loop BKFS (dual-arm + 12-DoF relative)
  - ``bkfs_t05``         : Recommended mid-to-late in-loop BKFS (t <= 0.5)
  - ``waypoint_only_ik`` : No-VLA reference baseline (20-iter DGN from current proprioception)
"""
from __future__ import annotations

import argparse
import gc
import importlib
import json
from multiprocessing.connection import Client
import os
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np
import yaml

from bkfs.benchmarks.robotwin import get_authkey
from bkfs.benchmarks.robotwin.rgbd_detector import detect_robotwin_rgbd

SUPPORTED_TASKS = (
    "lift_pot",
    "grab_roller",
    "handover_block",
    "stack_blocks_two",
    "beat_block_hammer",
    "stamp_seal",
    "click_bell",
    "shake_bottle",
    "adjust_bottle",
    "turn_switch",
    # Extended simultaneous & cooperative dual-arm RoboTwin 2.0 tasks (50-task suite)
    "pick_dual_bottles",
    "pick_diverse_bottles",
    "place_dual_shoes",
    "place_cans_plasticbox",
    "place_burger_fries",
    "place_bread_skillet",
    "scan_object",
    "handover_mic",
)


def _build_task_config(simroot: Path, task: str, setting: str, out_dir: Path, *, enable_depth: bool = False) -> dict:
    cfg = yaml.safe_load((simroot / "task_config" / f"{setting}.yml").read_text())
    emb = yaml.safe_load((simroot / "task_config/_embodiment_config.yml").read_text())
    robot = emb[cfg["embodiment"][0]]["file_path"]
    rcfg = yaml.safe_load((simroot / robot / "config.yml").read_text())
    if enable_depth:
        cfg["data_type"] = dict(cfg.get("data_type", {}), depth=True)
    cfg.update(
        task_name=task,
        task_config=setting,
        left_robot_file=robot,
        right_robot_file=robot,
        left_embodiment_config=rcfg,
        right_embodiment_config=rcfg,
        dual_arm_embodied=True,
        eval_mode=True,
        render_freq=0,
        save_data=False,
        collect_data=False,
        eval_video_log=False,
        save_path=str(out_dir / "_unused"),
    )
    return cfg


def _cleanup_env(env, *, clear_cache: bool = True) -> None:
    try:
        env.close_env(clear_cache=clear_cache)
    except TypeError:
        try:
            env.close_env()
        except Exception:
            pass
    except Exception:
        pass
    try:
        env.__dict__.clear()
    except Exception:
        pass
    gc.collect()


def prepare_feasible_seeds(
    simroot: Path,
    task: str,
    setting: str,
    count: int,
    start_seed: int,
    cache_path: Path,
) -> list[dict]:
    """Find ``count`` expert-feasible RoboTwin 2.0 seeds + canonical language instructions."""
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text())
        if len(cached) >= count:
            return cached[:count]
        results = list(cached)
        seed = int(results[-1]["seed"]) + 1 if results else start_seed
    else:
        results = []
        seed = start_seed

    from description.utils.generate_episode_instructions import generate_episode_descriptions

    cfg = _build_task_config(simroot, task, setting, cache_path.parent)
    cls = getattr(importlib.import_module(f"envs.{task}"), task)

    while len(results) < count:
        env = cls()
        ok = False
        info = None
        try:
            env.setup_demo(now_ep_num=len(results), seed=seed, is_test=True, **cfg)
            info = env.play_once()
            ok = bool(env.plan_success and env.check_success())
        except Exception:
            ok = False
        finally:
            _cleanup_env(env, clear_cache=True)

        if ok and info is not None:
            random.seed(seed)
            desc_info = (info.get("info", {}) if isinstance(info, dict) else {}) or {}
            desc_list = generate_episode_descriptions(task, [desc_info], 1)
            instrs = desc_list[0].get("seen", []) if desc_list else []
            if not instrs:
                seed += 1
                continue
            instruction = str(instrs[0])
            results.append({"seed": seed, "instruction": instruction})
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(results, indent=2) + "\n")
            if len(results) % 10 == 0 or len(results) == count:
                print(f"[seeds:{task}/{setting}] cached {len(results)}/{count} feasible seeds (last={seed})", flush=True)
        seed += 1

    return results[:count]


def _hover_or_target(p_tcp: np.ndarray, p_obj: np.ndarray, *, hover_dz: float, xy_thresh: float = 0.032) -> np.ndarray:
    xy_err = float(np.linalg.norm(p_tcp[:2] - p_obj[:2]))
    if xy_err > xy_thresh and float(p_tcp[2]) < float(p_obj[2]) + hover_dz - 0.01:
        return np.array([p_obj[0], p_obj[1], p_obj[2] + hover_dz], dtype=np.float64)
    return p_obj.copy()


def _is_single_arm_method(method: str) -> bool:
    return method in ("single_arm", "cairn_single_arm")


def _hover_above_target(p_tcp: np.ndarray, p_obj: np.ndarray, *, hover_dz: float, xy_thresh: float = 0.032) -> np.ndarray:
    """Always hover at ``z = p_obj[2] + hover_dz`` until horizontally aligned, preventing tall-object collisions."""
    xy_err = float(np.linalg.norm(p_tcp[:2] - p_obj[:2]))
    if xy_err > xy_thresh:
        return np.array([p_obj[0], p_obj[1], p_obj[2] + hover_dz], dtype=np.float64)
    return p_obj.copy()


def _actor_grasp_pos(actor) -> np.ndarray:
    """Return mean 3D world-frame contact point of a RoboTwin actor (falls back to ``get_pose().p``)."""
    try:
        cps = [np.asarray(cp[:3], dtype=np.float64) for _, cp in actor.iter_contact_points("list")]
        if cps:
            return np.mean(cps, axis=0)
    except Exception:
        pass
    return np.asarray(actor.get_pose().p, dtype=np.float64)


def _set_dual_targets(
    base: dict,
    method: str,
    t_l: np.ndarray | None,
    t_r: np.ndarray | None,
    *,
    rel_target: np.ndarray | None = None,
) -> dict:
    """Populate single-arm / dual-independent / 12-DoF dual_and_rel targets consistently."""
    if _is_single_arm_method(method):
        if t_l is not None:
            base.update(mode="left_only", left_target_m=t_l.tolist())
        else:
            base.update(mode="none")
        return base
    if t_l is not None and t_r is not None:
        if rel_target is not None:
            base.update(
                mode="dual_and_rel",
                left_target_m=t_l.tolist(),
                right_target_m=t_r.tolist(),
                rel_target_m=rel_target.tolist(),
                left_mob=0.5,
                right_mob=0.5,
            )
        else:
            base.update(mode="dual_independent", left_target_m=t_l.tolist(), right_target_m=t_r.tolist())
    elif t_l is not None:
        base.update(mode="left_only", left_target_m=t_l.tolist())
    elif t_r is not None:
        base.update(mode="right_only", right_target_m=t_r.tolist())
    else:
        base.update(mode="none")
    return base


def build_task_steer_spec(
    task: str,
    env,
    state: np.ndarray,
    method: str,
    *,
    num_candidates: int = 1,
    rtc_reference_rad: np.ndarray | None = None,
    rtc_frozen: int = 0,
    obs: dict | None = None,
    perception: str = "oracle",
    rgbd_cache: dict | None = None,
) -> dict:
    """Compute stage-conditioned geometric targets in RoboTwin world frame (identical across methods)."""
    base: dict = {
        "method": method,
        "mode": "none",
        "num_candidates": int(num_candidates),
        "rtc_reference_rad": rtc_reference_rad,
        "rtc_frozen": int(rtc_frozen),
        "corridor_speed_mps": 0.14,
        "step_gain": 0.85,
        "max_dq": 0.12,
        "n_inner": 4,
        "ramp_steps": 14,
    }
    if method == "unsteered":
        return base

    p_l = np.asarray(env.robot.get_left_tcp_pose()[:3], dtype=np.float64)
    p_r = np.asarray(env.robot.get_right_tcp_pose()[:3], dtype=np.float64)
    g_l = float(state[6])
    g_r = float(state[13])

    if task in ("lift_pot", "grab_roller"):
        if perception == "rgbd" and obs is not None:
            # Capture unoccluded handles before arms enter the tabletop zone; keep locked once captured
            if rgbd_cache is not None and "c_l" in rgbd_cache and "c_r" in rgbd_cache:
                c_l, c_r = rgbd_cache["c_l"], rgbd_cache["c_r"]
            else:
                det = detect_robotwin_rgbd(obs, p_l, p_r, task)
                if "c_l" in det and "c_r" in det:
                    c_l, c_r = det["c_l"], det["c_r"]
                    if rgbd_cache is not None:
                        rgbd_cache["c_l"] = c_l
                        rgbd_cache["c_r"] = c_r
                else:
                    return base
        else:
            actor = env.pot if task == "lift_pot" else env.roller
            c0 = np.asarray(actor.get_contact_point(0)[:3], dtype=np.float64)
            c1 = np.asarray(actor.get_contact_point(1)[:3], dtype=np.float64)
            c_l, c_r = (c0, c1) if c0[0] <= c1[0] else (c1, c0)
        hover_dz = 0.055 if task == "lift_pot" else 0.065
        lift_z = 0.89 if task == "lift_pot" else 0.87

        if perception == "rgbd" and rgbd_cache is not None:
            near_handles = (
                float(np.linalg.norm(p_l - c_l)) < 0.080
                and float(np.linalg.norm(p_r - c_r)) < 0.080
            )
            if g_l < 0.45 and g_r < 0.45 and (near_handles or rgbd_cache.get("both_gripped", False)):
                rgbd_cache["both_gripped"] = True
            else:
                rgbd_cache["both_gripped"] = False
            both_gripped = bool(rgbd_cache["both_gripped"])
            c_l_live = p_l if both_gripped else c_l
            c_r_live = p_r if both_gripped else c_r
        else:
            both_gripped = (
                g_l < 0.45
                and g_r < 0.45
                and float(np.linalg.norm(p_l - c_l)) < 0.065
                and float(np.linalg.norm(p_r - c_r)) < 0.065
            )
            c_l_live, c_r_live = c_l, c_r
        if both_gripped:
            t_l = np.array([c_l_live[0], c_l_live[1], max(lift_z, c_l_live[2] + 0.05)], dtype=np.float64)
            t_r = np.array([c_r_live[0], c_r_live[1], max(lift_z, c_r_live[2] + 0.05)], dtype=np.float64)
            rel_level = np.array([c_l[0] - c_r[0], c_l[1] - c_r[1], 0.0], dtype=np.float64)
            if _is_single_arm_method(method):
                base.update(mode="left_only", left_target_m=t_l.tolist())
            else:
                base.update(
                    mode="dual_and_rel",
                    left_target_m=t_l.tolist(),
                    right_target_m=t_r.tolist(),
                    rel_target_m=rel_level.tolist(),
                    left_mob=0.5,
                    right_mob=0.5,
                )
        else:
            t_l = _hover_or_target(p_l, c_l, hover_dz=hover_dz, xy_thresh=0.032)
            t_r = _hover_or_target(p_r, c_r, hover_dz=hover_dz, xy_thresh=0.032)
            if _is_single_arm_method(method):
                base.update(mode="left_only", left_target_m=t_l.tolist())
            else:
                base.update(mode="dual_independent", left_target_m=t_l.tolist(), right_target_m=t_r.tolist())
        return base

    if task == "handover_block":
        if perception == "rgbd" and obs is not None:
            det = detect_robotwin_rgbd(obs, p_l, p_r, task)
            if "tgt_p" in det and rgbd_cache is not None and "tgt_p" not in rgbd_cache:
                rgbd_cache["tgt_p"] = det["tgt_p"]
            if "box_p" in det and rgbd_cache is not None and "box_init" not in rgbd_cache:
                rgbd_cache["box_init"] = det["box_p"]
                rgbd_cache["box_p"] = det["box_p"]
            elif "box_p" in det and rgbd_cache is not None:
                rgbd_cache["box_p"] = det["box_p"]
            tgt_p = rgbd_cache.get("tgt_p") if rgbd_cache is not None else det.get("tgt_p")
            box_p = det.get("box_p") if "box_p" in det else (rgbd_cache.get("box_p") if rgbd_cache is not None else None)
            if tgt_p is None or box_p is None:
                return base
            # Latch grasp state cleanly using proprioception once gripper closes near the detected block
            prev_l = bool(rgbd_cache.get("left_holding", False)) if rgbd_cache is not None else False
            prev_r = bool(rgbd_cache.get("right_holding", False)) if rgbd_cache is not None else False
            left_holding = g_l < 0.45 and (prev_l or float(np.linalg.norm(p_l - box_p)) < 0.11)
            right_holding = g_r < 0.45 and (prev_r or float(np.linalg.norm(p_r - box_p)) < 0.11)
            if rgbd_cache is not None:
                rgbd_cache["left_holding"] = left_holding
                rgbd_cache["right_holding"] = right_holding
            if left_holding and "box_p" not in det:
                box_p = p_l.copy()
        else:
            box_p = np.asarray(env.box.get_pose().p, dtype=np.float64)
            tgt_p = np.asarray(env.target_box.get_functional_point(1, "pose").p, dtype=np.float64)
            left_holding = g_l < 0.45 and float(np.linalg.norm(p_l - box_p)) < 0.095
            right_holding = g_r < 0.45 and float(np.linalg.norm(p_r - box_p)) < 0.095

        if right_holding:
            if float(np.linalg.norm(p_r[:2] - tgt_p[:2])) < 0.024:
                base.update(mode="none")
            else:
                t_place = _hover_or_target(
                    p_r,
                    np.array([tgt_p[0], tgt_p[1], tgt_p[2] + 0.065], dtype=np.float64),
                    hover_dz=0.065,
                    xy_thresh=0.030,
                )
                if _is_single_arm_method(method):
                    base.update(mode="none")
                else:
                    base.update(mode="right_only", right_target_m=t_place.tolist())
        elif left_holding:
            handover_l = np.array([0.0, 0.0, 0.90], dtype=np.float64)
            recv_r = np.array([box_p[0], box_p[1], box_p[2] - 0.025], dtype=np.float64)
            if float(np.linalg.norm(p_r - recv_r)) > 0.065 and p_r[0] < box_p[0] + 0.045:
                recv_r = recv_r + np.array([0.065, 0.0, 0.0], dtype=np.float64)
            if _is_single_arm_method(method):
                base.update(mode="left_only", left_target_m=handover_l.tolist())
            else:
                base.update(mode="dual_independent", left_target_m=handover_l.tolist(), right_target_m=recv_r.tolist())
        else:
            pick_p = np.array([box_p[0], box_p[1], box_p[2] + 0.015], dtype=np.float64)
            t_l = _hover_or_target(p_l, pick_p, hover_dz=0.065, xy_thresh=0.035)
            base.update(mode="left_only", left_target_m=t_l.tolist())
        return base

    if task == "stack_blocks_two":
        center_xy = np.array([0.0, -0.13], dtype=np.float64)
        if perception == "rgbd" and obs is not None:
            if rgbd_cache is not None and "b1" not in rgbd_cache:
                det = detect_robotwin_rgbd(obs, p_l, p_r, task)
                if "b1" in det and "b2" in det:
                    rgbd_cache.update(
                        b1=det["b1"].copy(),
                        b2=det["b2"].copy(),
                        table_z=float(det.get("table_z", 0.75)),
                        b1_placed=False,
                        held=None,
                    )
            if rgbd_cache is None or "b1" not in rgbd_cache:
                return base
            b1 = rgbd_cache["b1"]
            b2 = rgbd_cache["b2"]
            table_z = float(rgbd_cache["table_z"])
            held = rgbd_cache.get("held")

            # Track latched grasp state via proprioception so lifting a block never unlatches
            if held is not None:
                h_side, h_obj = held
                g_h = g_l if h_side == "left" else g_r
                p_h = p_l if h_side == "left" else p_r
                if g_h < 0.45:
                    if h_obj == "b1":
                        b1 = p_h.copy()
                    else:
                        b2 = p_h.copy()
                else:
                    # Released block: update placed flag & estimated resting pose
                    if h_obj == "b1" and float(np.linalg.norm(p_h[:2] - center_xy)) < 0.060:
                        rgbd_cache["b1_placed"] = True
                        rgbd_cache["b1"] = np.array([p_h[0], p_h[1], table_z + 0.025], dtype=np.float64)
                        b1 = rgbd_cache["b1"]
                    rgbd_cache["held"] = None
                    held = None

            if held is None:
                if not rgbd_cache.get("b1_placed", False):
                    if g_l < 0.45 and float(np.linalg.norm(p_l - b1)) < 0.075:
                        held = ("left", "b1")
                    elif g_r < 0.45 and float(np.linalg.norm(p_r - b1)) < 0.075:
                        held = ("right", "b1")
                else:
                    # Refresh red block pose from RGB-D once arms are open and retracted
                    if g_l >= 0.45 and g_r >= 0.45 and min(float(np.linalg.norm(p_l - b1)), float(np.linalg.norm(p_r - b1))) > 0.09:
                        det_upd = detect_robotwin_rgbd(obs, p_l, p_r, task)
                        if "b1" in det_upd and float(np.linalg.norm(det_upd["b1"][:2] - center_xy)) < 0.060:
                            rgbd_cache["b1"] = det_upd["b1"].copy()
                            b1 = rgbd_cache["b1"]
                    if g_l < 0.45 and float(np.linalg.norm(p_l - b2)) < 0.075:
                        held = ("left", "b2")
                    elif g_r < 0.45 and float(np.linalg.norm(p_r - b2)) < 0.075:
                        held = ("right", "b2")
                rgbd_cache["held"] = held

            b1_placed = bool(rgbd_cache.get("b1_placed", False))
            l_hold_b1 = held == ("left", "b1")
            r_hold_b1 = held == ("right", "b1")
            l_hold_b2 = held == ("left", "b2")
            r_hold_b2 = held == ("right", "b2")
        else:
            b1 = np.asarray(env.block1.get_pose().p, dtype=np.float64)
            b2 = np.asarray(env.block2.get_pose().p, dtype=np.float64)
            table_z = float(0.75 + getattr(env, "table_z_bias", 0.0))
            b1_placed = (
                float(np.linalg.norm(b1[:2] - center_xy)) < 0.042
                and abs(b1[2] - (table_z + 0.016)) < 0.035
            )
            l_hold_b1 = g_l < 0.45 and float(np.linalg.norm(p_l - b1)) < 0.065
            r_hold_b1 = g_r < 0.45 and float(np.linalg.norm(p_r - b1)) < 0.065
            l_hold_b2 = g_l < 0.45 and float(np.linalg.norm(p_l - b2)) < 0.065
            r_hold_b2 = g_r < 0.45 and float(np.linalg.norm(p_r - b2)) < 0.065

        if l_hold_b1 or r_hold_b1:
            side = "left" if l_hold_b1 else "right"
            p_cur = p_l if side == "left" else p_r
            if float(np.linalg.norm(p_cur[:2] - center_xy)) < 0.022:
                return base
            tgt = _hover_or_target(p_cur, np.array([0.0, -0.13, table_z + 0.032]), hover_dz=0.060, xy_thresh=0.025)
        elif not b1_placed:
            side = "left" if b1[0] < 0.0 else "right"
            p_cur = p_l if side == "left" else p_r
            tgt = _hover_or_target(p_cur, b1 + np.array([0.0, 0.0, 0.005]), hover_dz=0.065, xy_thresh=0.025)
        elif l_hold_b2 or r_hold_b2:
            side = "left" if l_hold_b2 else "right"
            p_cur = p_l if side == "left" else p_r
            if float(np.linalg.norm(p_cur[:2] - b1[:2])) < 0.020:
                return base
            stack_top = np.array([b1[0], b1[1], b1[2] + 0.056], dtype=np.float64)
            tgt = _hover_or_target(p_cur, stack_top, hover_dz=0.060, xy_thresh=0.025)
        else:
            side = "left" if b2[0] < 0.0 else "right"
            p_cur = p_l if side == "left" else p_r
            tgt = _hover_or_target(p_cur, b2 + np.array([0.0, 0.0, 0.005]), hover_dz=0.065, xy_thresh=0.025)

        if _is_single_arm_method(method) and side != "left":
            base.update(mode="none")
        elif side == "left":
            base.update(mode="left_only", left_target_m=tgt.tolist())
        else:
            base.update(mode="right_only", right_target_m=tgt.tolist())
        return base

    if task == "beat_block_hammer":
        block_top = np.asarray(env.block.get_functional_point(1, "pose").p, dtype=np.float64)
        hammer_cp = np.asarray(env.hammer.get_contact_point(0)[:3], dtype=np.float64)
        hammer_head = np.asarray(env.hammer.get_functional_point(0, "pose").p, dtype=np.float64)
        side = "left" if block_top[0] < 0.0 else "right"
        p_cur = p_l if side == "left" else p_r
        g_cur = g_l if side == "left" else g_r
        holding = g_cur < 0.45 and float(np.linalg.norm(p_cur - hammer_cp)) < 0.105
        if holding:
            tcp_strike = p_cur + (block_top - hammer_head)
            tgt = _hover_or_target(p_cur, tcp_strike, hover_dz=0.065, xy_thresh=0.025)
        else:
            tgt = _hover_or_target(p_cur, hammer_cp + np.array([0.0, 0.0, 0.005]), hover_dz=0.075, xy_thresh=0.025)
        if _is_single_arm_method(method) and side != "left":
            base.update(mode="none")
        elif side == "left":
            base.update(mode="left_only", left_target_m=tgt.tolist())
        else:
            base.update(mode="right_only", right_target_m=tgt.tolist())
        return base

    if task == "stamp_seal":
        seal_p = np.asarray(env.seal.get_pose().p, dtype=np.float64)
        seal_grip = np.asarray(env.seal.get_contact_point(4)[:3], dtype=np.float64)
        tgt_p = np.asarray(env.target.get_pose().p, dtype=np.float64)
        side = "right" if seal_p[0] > 0.0 else "left"
        p_cur = p_l if side == "left" else p_r
        g_cur = g_l if side == "left" else g_r
        holding = g_cur < 0.45 and float(np.linalg.norm(p_cur - seal_grip)) < 0.080
        if holding:
            if float(np.linalg.norm(seal_p[:2] - tgt_p[:2])) < 0.015:
                return base
            dz = max(0.045, float(p_cur[2] - seal_p[2]))
            tcp_place = np.array([tgt_p[0], tgt_p[1], tgt_p[2] + dz], dtype=np.float64)
            tgt = _hover_or_target(p_cur, tcp_place, hover_dz=0.060, xy_thresh=0.022)
        else:
            tgt = _hover_or_target(p_cur, seal_grip, hover_dz=0.065, xy_thresh=0.025)
        if _is_single_arm_method(method) and side != "left":
            base.update(mode="none")
        elif side == "left":
            base.update(mode="left_only", left_target_m=tgt.tolist())
        else:
            base.update(mode="right_only", right_target_m=tgt.tolist())
        return base

    if task == "click_bell":
        if perception == "rgbd" and obs is not None:
            det = detect_robotwin_rgbd(obs, p_l, p_r, task)
            if "bell_top" in det and rgbd_cache is not None and "bell_top" not in rgbd_cache:
                rgbd_cache["bell_top"] = det["bell_top"]
            if rgbd_cache is not None and "bell_top" in rgbd_cache:
                bell_top = rgbd_cache["bell_top"]
            elif "bell_top" in det:
                bell_top = det["bell_top"]
            else:
                return base
        else:
            bell_top = np.asarray(env.bell.get_contact_point(0)[:3], dtype=np.float64)
        side = "right" if bell_top[0] > 0.0 else "left"
        p_cur = p_l if side == "left" else p_r
        tgt = _hover_or_target(p_cur, bell_top + np.array([0.0, 0.0, 0.008]), hover_dz=0.065, xy_thresh=0.022)
        if _is_single_arm_method(method) and side != "left":
            base.update(mode="none")
        elif side == "left":
            base.update(mode="left_only", left_target_m=tgt.tolist())
        else:
            base.update(mode="right_only", right_target_m=tgt.tolist())
        return base

    if task == "shake_bottle":
        bottle_p = np.asarray(env.bottle.get_pose().p, dtype=np.float64)
        table_z = float(0.74 + getattr(env, "table_z_bias", 0.0))
        side = "right" if bottle_p[0] > 0.0 else "left"
        p_cur = p_l if side == "left" else p_r
        g_cur = g_l if side == "left" else g_r
        holding = g_cur < 0.45 and float(np.linalg.norm(p_cur - bottle_p)) < 0.100
        if holding:
            if float(bottle_p[2]) > table_z + 0.10:
                return base
            tgt = np.array([bottle_p[0], bottle_p[1], max(0.89, table_z + 0.16)], dtype=np.float64)
        else:
            tgt = _hover_or_target(p_cur, bottle_p + np.array([0.0, 0.0, 0.015]), hover_dz=0.070, xy_thresh=0.028)
        if _is_single_arm_method(method) and side != "left":
            base.update(mode="none")
        elif side == "left":
            base.update(mode="left_only", left_target_m=tgt.tolist())
        else:
            base.update(mode="right_only", right_target_m=tgt.tolist())
        return base

    if task == "adjust_bottle":
        bottle_p = np.asarray(env.bottle.get_pose().p, dtype=np.float64)
        side = "right" if int(getattr(env, "qpose_tag", 0)) == 1 else "left"
        p_cur = p_l if side == "left" else p_r
        g_cur = g_l if side == "left" else g_r
        holding = g_cur < 0.45 and float(np.linalg.norm(p_cur - bottle_p)) < 0.100
        if holding:
            tgt = np.asarray(env.right_target_pose[:3] if side == "right" else env.left_target_pose[:3], dtype=np.float64)
        else:
            tgt = _hover_or_target(p_cur, bottle_p + np.array([0.0, 0.0, 0.012]), hover_dz=0.070, xy_thresh=0.028)
        if _is_single_arm_method(method) and side != "left":
            base.update(mode="none")
        elif side == "left":
            base.update(mode="left_only", left_target_m=tgt.tolist())
        else:
            base.update(mode="right_only", right_target_m=tgt.tolist())
        return base

    if task == "turn_switch":
        sp = env.switch.get_pose()
        fd = -sp.to_transformation_matrix()[:3, 0]
        fd_xy = fd[:2]
        n_fd = float(np.linalg.norm(fd_xy))
        u_fd = (fd_xy / n_fd) if n_fd > 1e-6 else np.array([0.0, -1.0], dtype=np.float64)
        side = "right" if fd[0] > 0.0 else "left"
        p_cur = p_l if side == "left" else p_r
        cp = np.asarray(env.switch.get_contact_point(0)[:3], dtype=np.float64)
        standoff = np.array([cp[0] + 0.045 * u_fd[0], cp[1] + 0.045 * u_fd[1], cp[2] + 0.008], dtype=np.float64)
        rel_xy = p_cur[:2] - cp[:2]
        along = float(np.dot(rel_xy, u_fd))
        lateral = float(np.linalg.norm(rel_xy - along * u_fd))
        tgt = cp if (lateral < 0.026 and along < 0.065) else standoff
        if _is_single_arm_method(method) and side != "left":
            base.update(mode="none")
        elif side == "left":
            base.update(mode="left_only", left_target_m=tgt.tolist())
        else:
            base.update(mode="right_only", right_target_m=tgt.tolist())
        return base

    if task in ("pick_dual_bottles", "pick_diverse_bottles"):
        b1 = _actor_grasp_pos(env.bottle1)
        b2 = _actor_grasp_pos(env.bottle2)
        fp1 = np.asarray(env.bottle1.get_functional_point(0)[:3], dtype=np.float64)
        fp2 = np.asarray(env.bottle2.get_functional_point(0)[:3], dtype=np.float64)
        l_hold = g_l < 0.45 and float(np.linalg.norm(p_l - b1)) < 0.115
        r_hold = g_r < 0.45 and float(np.linalg.norm(p_r - b2)) < 0.115

        if l_hold:
            goal_l = np.asarray(env.left_target_pose[:3], dtype=np.float64)
            goal_l[2] = min(float(goal_l[2]), 0.96)
            t_l = p_l + (goal_l - fp1)
            t_l[2] = float(np.clip(t_l[2], 0.90, 1.04))
        else:
            t_l = _hover_above_target(p_l, b1, hover_dz=0.045, xy_thresh=0.032)

        if r_hold:
            goal_r = np.asarray(env.right_target_pose[:3], dtype=np.float64)
            goal_r[2] = min(float(goal_r[2]), 0.96)
            t_r = p_r + (goal_r - fp2)
            t_r[2] = float(np.clip(t_r[2], 0.90, 1.04))
        else:
            t_r = _hover_above_target(p_r, b2, hover_dz=0.045, xy_thresh=0.032)

        rel = (t_l - t_r) if (l_hold and r_hold) else None
        return _set_dual_targets(base, method, t_l, t_r, rel_target=rel)

    if task == "place_cans_plasticbox":
        o1 = _actor_grasp_pos(env.object1)
        o2 = _actor_grasp_pos(env.object2)
        o1_p = np.asarray(env.object1.get_pose().p, dtype=np.float64)
        o2_p = np.asarray(env.object2.get_pose().p, dtype=np.float64)
        fp1 = np.asarray(env.plasticbox.get_functional_point(1)[:3], dtype=np.float64)
        fp0 = np.asarray(env.plasticbox.get_functional_point(0)[:3], dtype=np.float64)
        l_hold = g_l < 0.45 and float(np.linalg.norm(p_l - o1)) < 0.11
        r_hold = g_r < 0.45 and float(np.linalg.norm(p_r - o2)) < 0.11
        o1_placed = (not l_hold) and min(
            float(np.linalg.norm(o1_p[:2] - fp1[:2])), float(np.linalg.norm(o1_p[:2] - fp0[:2]))
        ) < 0.040
        o2_placed = (not r_hold) and min(
            float(np.linalg.norm(o2_p[:2] - fp0[:2])), float(np.linalg.norm(o2_p[:2] - fp1[:2]))
        ) < 0.040

        if o1_placed:
            t_l = None
        elif l_hold:
            if float(np.linalg.norm(o1_p[:2] - fp1[:2])) < 0.024:
                t_l = None
            else:
                t_l = _hover_above_target(
                    p_l, np.array([fp1[0], fp1[1], fp1[2] + 0.105], dtype=np.float64), hover_dz=0.095, xy_thresh=0.030
                )
        else:
            t_l = _hover_above_target(p_l, o1, hover_dz=0.065, xy_thresh=0.030)

        if o2_placed:
            t_r = None
        elif r_hold:
            if l_hold:
                t_r = np.array([max(float(o2[0]), float(fp0[0]) + 0.12), float(fp0[1]), float(fp0[2]) + 0.18], dtype=np.float64)
            elif float(np.linalg.norm(o2_p[:2] - fp0[:2])) < 0.024:
                t_r = None
            else:
                t_r = _hover_above_target(
                    p_r, np.array([fp0[0], fp0[1], fp0[2] + 0.105], dtype=np.float64), hover_dz=0.095, xy_thresh=0.030
                )
        else:
            t_r = _hover_above_target(p_r, o2, hover_dz=0.065, xy_thresh=0.030)

        return _set_dual_targets(base, method, t_l, t_r)

    if task == "place_burger_fries":
        o1 = _actor_grasp_pos(env.hamburg)
        o2 = _actor_grasp_pos(env.frenchfries)
        o1_fp = np.asarray(env.hamburg.get_functional_point(0, "pose").p, dtype=np.float64)
        o2_fp = np.asarray(env.frenchfries.get_functional_point(0, "pose").p, dtype=np.float64)
        fp_l = np.asarray(env.tray.get_functional_point(0, "pose").p, dtype=np.float64)
        fp_r = np.asarray(env.tray.get_functional_point(1, "pose").p, dtype=np.float64)
        l_hold = g_l < 0.45 and float(np.linalg.norm(p_l - o1)) < 0.11
        r_hold = g_r < 0.45 and float(np.linalg.norm(p_r - o2)) < 0.11
        o1_placed = (not l_hold) and float(np.linalg.norm(o1_fp[:2] - fp_l[:2])) < 0.068
        o2_placed = (not r_hold) and float(np.linalg.norm(o2_fp[:2] - fp_r[:2])) < 0.068

        if o1_placed:
            t_l = None
        elif l_hold:
            if float(np.linalg.norm(o1_fp[:2] - fp_l[:2])) < 0.030:
                t_l = None
            else:
                t_l = _hover_above_target(
                    p_l, np.array([fp_l[0], fp_l[1], fp_l[2] + 0.060], dtype=np.float64), hover_dz=0.080, xy_thresh=0.032
                )
        else:
            t_l = _hover_above_target(p_l, o1, hover_dz=0.075, xy_thresh=0.030)

        if o2_placed:
            t_r = None
        elif r_hold:
            if l_hold:
                t_r = np.array([max(float(o2[0]), float(fp_r[0]) + 0.08), float(fp_r[1]), float(fp_r[2]) + 0.13], dtype=np.float64)
            elif float(np.linalg.norm(o2_fp[:2] - fp_r[:2])) < 0.030:
                t_r = None
            else:
                t_r = _hover_above_target(
                    p_r, np.array([fp_r[0], fp_r[1], fp_r[2] + 0.060], dtype=np.float64), hover_dz=0.080, xy_thresh=0.032
                )
        else:
            t_r = _hover_above_target(p_r, o2, hover_dz=0.075, xy_thresh=0.030)

        return _set_dual_targets(base, method, t_l, t_r)

    if task == "place_dual_shoes":
        s_l = _actor_grasp_pos(env.left_shoe)
        s_r = _actor_grasp_pos(env.right_shoe)
        s_l_p = np.asarray(env.left_shoe.get_pose().p, dtype=np.float64)
        s_r_p = np.asarray(env.right_shoe.get_pose().p, dtype=np.float64)
        fp_l = np.asarray(env.shoe_box.get_functional_point(0)[:3], dtype=np.float64)
        fp_r = np.asarray(env.shoe_box.get_functional_point(1)[:3], dtype=np.float64)
        l_hold = g_l < 0.45 and float(np.linalg.norm(p_l - s_l)) < 0.115
        r_hold = g_r < 0.45 and float(np.linalg.norm(p_r - s_r)) < 0.115
        l_placed = (not l_hold) and float(np.linalg.norm(s_l_p[:2] - fp_l[:2])) < 0.045
        r_placed = (not r_hold) and float(np.linalg.norm(s_r_p[:2] - fp_r[:2])) < 0.045

        if l_placed:
            t_l = None
        elif l_hold:
            if float(np.linalg.norm(s_l_p[:2] - fp_l[:2])) < 0.025:
                t_l = None
            else:
                t_l = _hover_above_target(
                    p_l, np.array([fp_l[0], fp_l[1], fp_l[2] + 0.055], dtype=np.float64), hover_dz=0.095, xy_thresh=0.032
                )
        else:
            t_l = _hover_above_target(p_l, s_l, hover_dz=0.075, xy_thresh=0.032)

        if r_placed:
            t_r = None
        elif r_hold:
            if l_hold:
                t_r = np.array([max(float(s_r[0]), float(fp_r[0]) + 0.14), float(fp_r[1]), float(fp_r[2]) + 0.14], dtype=np.float64)
            elif float(np.linalg.norm(s_r_p[:2] - fp_r[:2])) < 0.025:
                t_r = None
            else:
                t_r = _hover_above_target(
                    p_r, np.array([fp_r[0], fp_r[1], fp_r[2] + 0.055], dtype=np.float64), hover_dz=0.095, xy_thresh=0.032
                )
        else:
            t_r = _hover_above_target(p_r, s_r, hover_dz=0.075, xy_thresh=0.032)

        return _set_dual_targets(base, method, t_l, t_r)

    if task == "place_bread_skillet":
        sk_p = np.asarray(env.skillet.get_pose().p, dtype=np.float64)
        sk_fp = np.asarray(env.skillet.get_functional_point(0)[:3], dtype=np.float64)
        sk_grip = _actor_grasp_pos(env.skillet)
        br_grip = _actor_grasp_pos(env.bread)
        br_p = np.asarray(env.bread.get_pose().p, dtype=np.float64)

        if g_l < 0.45 and float(np.linalg.norm(p_l - sk_grip)) < 0.14:
            sk_side = "left"
        elif g_r < 0.45 and float(np.linalg.norm(p_r - sk_grip)) < 0.14:
            sk_side = "right"
        else:
            sk_side = "right" if sk_p[0] > 0.0 else "left"
        br_side = "left" if sk_side == "right" else "right"

        p_sk, g_sk = (p_l, g_l) if sk_side == "left" else (p_r, g_r)
        p_br, g_br = (p_l, g_l) if br_side == "left" else (p_r, g_r)
        sk_hold = g_sk < 0.45 and float(np.linalg.norm(p_sk - sk_grip)) < 0.14
        br_hold = g_br < 0.45 and float(np.linalg.norm(p_br - br_grip)) < 0.11

        if sk_hold:
            t_sk = np.array([-0.10 if sk_side == "left" else 0.10, -0.05, 0.87], dtype=np.float64)
        else:
            t_sk = _hover_above_target(p_sk, sk_grip, hover_dz=0.065, xy_thresh=0.030)

        if br_hold and sk_hold:
            if float(np.linalg.norm(br_p[:2] - sk_fp[:2])) < 0.022:
                t_br = np.array([sk_fp[0], sk_fp[1], sk_fp[2] + 0.035], dtype=np.float64)
            else:
                t_br = _hover_above_target(
                    p_br, np.array([sk_fp[0], sk_fp[1], sk_fp[2] + 0.050], dtype=np.float64), hover_dz=0.065, xy_thresh=0.030
                )
        elif br_hold:
            t_br = np.array([br_p[0], br_p[1], 0.90], dtype=np.float64)
        else:
            t_br = _hover_above_target(p_br, br_grip, hover_dz=0.065, xy_thresh=0.030)

        t_l, t_r = (t_sk, t_br) if sk_side == "left" else (t_br, t_sk)
        rel = (t_l - t_r) if (sk_hold and br_hold) else None
        return _set_dual_targets(base, method, t_l, t_r, rel_target=rel)

    if task == "scan_object":
        sc_grip = _actor_grasp_pos(env.scanner)
        ob_grip = _actor_grasp_pos(env.object)
        sc_fp = np.asarray(env.scanner.get_functional_point(0)[:3], dtype=np.float64)
        ob_fp1 = np.asarray(env.object.get_functional_point(1)[:3], dtype=np.float64)

        if g_l < 0.45 and float(np.linalg.norm(p_l - sc_grip)) < 0.13:
            sc_side = "left"
        elif g_r < 0.45 and float(np.linalg.norm(p_r - sc_grip)) < 0.13:
            sc_side = "right"
        else:
            sc_side = "left" if sc_grip[0] < ob_grip[0] else "right"
        ob_side = "right" if sc_side == "left" else "left"

        p_sc, g_sc = (p_l, g_l) if sc_side == "left" else (p_r, g_r)
        p_ob, g_ob = (p_l, g_l) if ob_side == "left" else (p_r, g_r)
        sc_hold = g_sc < 0.45 and float(np.linalg.norm(p_sc - sc_grip)) < 0.14
        ob_hold = g_ob < 0.45 and float(np.linalg.norm(p_ob - ob_grip)) < 0.12

        if ob_hold:
            t_ob = np.asarray(
                env.right_object_target_pose[:3] if ob_side == "right" else env.left_object_target_pose[:3],
                dtype=np.float64,
            )
        else:
            t_ob = _hover_above_target(p_ob, ob_grip, hover_dz=0.065, xy_thresh=0.032)

        if sc_hold and ob_hold:
            t_sc = p_sc + (ob_fp1 - sc_fp)
            t_sc[2] = float(np.clip(t_sc[2], 0.85, 1.04))
        elif sc_hold:
            t_sc = np.array([sc_grip[0], sc_grip[1], 0.94], dtype=np.float64)
        else:
            t_sc = _hover_above_target(p_sc, sc_grip, hover_dz=0.065, xy_thresh=0.032)

        t_l, t_r = (t_sc, t_ob) if sc_side == "left" else (t_ob, t_sc)
        rel = (t_l - t_r) if (sc_hold and ob_hold) else None
        return _set_dual_targets(base, method, t_l, t_r, rel_target=rel)

    if task == "handover_mic":
        mic_grip = _actor_grasp_pos(env.microphone)
        grasp_side = str(env.grasp_arm_tag)
        recv_side = str(env.handover_arm_tag)
        p_g, g_g = (p_l, g_l) if grasp_side == "left" else (p_r, g_r)
        p_h, g_h = (p_l, g_l) if recv_side == "left" else (p_r, g_r)
        g_hold = g_g < 0.45 and float(np.linalg.norm(p_g - mic_grip)) < 0.135
        h_hold = g_h < 0.45 and float(np.linalg.norm(p_h - mic_grip)) < 0.135

        t_g: np.ndarray | None = None
        t_h: np.ndarray | None = None
        if h_hold:
            t_h = np.array([-0.10 if recv_side == "left" else 0.10, -0.05, 0.98], dtype=np.float64)
        elif g_hold:
            t_g = np.array([0.0, -0.05, 0.96], dtype=np.float64)
            sign = 1.0 if recv_side == "right" else -1.0
            recv_p = np.array([mic_grip[0], mic_grip[1], mic_grip[2] - 0.015], dtype=np.float64)
            if float(np.linalg.norm(p_h - recv_p)) > 0.075 and sign * (p_h[0] - mic_grip[0]) < 0.04:
                recv_p[0] += sign * 0.065
            t_h = recv_p
        else:
            t_g = _hover_above_target(p_g, mic_grip, hover_dz=0.075, xy_thresh=0.032)

        t_l, t_r = (t_g, t_h) if grasp_side == "left" else (t_h, t_g)
        return _set_dual_targets(base, method, t_l, t_r)

    raise ValueError(f"Unsupported RoboTwin task for steering: {task}")


def evaluate_task_methods(
    simroot: Path,
    task: str,
    setting: str,
    methods: list[str],
    episodes: int,
    start_seed: int,
    execute_steps: int,
    host: str,
    port: int,
    out_dir: Path,
    *,
    num_candidates: int = 1,
    perception: str = "oracle",
    clear_cache_every: int = 1,
) -> dict:
    authkey = get_authkey()
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_cache = out_dir / f"seeds_{task}_{setting}.json"
    plan = prepare_feasible_seeds(simroot, task, setting, episodes, start_seed, seed_cache)

    cfg = _build_task_config(simroot, task, setting, out_dir, enable_depth=(perception == "rgbd"))
    cls = getattr(importlib.import_module(f"envs.{task}"), task)
    suffix = "_rgbd" if perception == "rgbd" else ""
    out_json = out_dir / f"results_{task}_{setting}{suffix}.json"

    data = (
        json.loads(out_json.read_text())
        if out_json.is_file()
        else {
            "task": task,
            "setting": setting,
            "perception": perception,
            "num_episodes": episodes,
            "execute_steps": execute_steps,
            "methods": {},
        }
    )

    with Client((host, port), authkey=authkey) as conn:
        for method in methods:
            m_rec = data["methods"].setdefault(method, {"episodes": [], "summary": {}})
            done_seeds = {ep["seed"] for ep in m_rec["episodes"]}

            for ep_idx, item in enumerate(plan):
                seed = int(item["seed"])
                instruction = str(item["instruction"])
                if seed in done_seeds:
                    continue

                env = cls()
                t0 = time.monotonic()
                inferences_ms: list[float] = []
                dgns_ms: list[float] = []
                joints_hist: list[np.ndarray] = []
                prev_chunk: np.ndarray | None = None
                rgbd_cache: dict = {}
                try:
                    random.seed(seed)
                    np.random.seed(seed)
                    env.setup_demo(now_ep_num=ep_idx, seed=seed, is_test=True, **cfg)
                    env.set_instruction(instruction=instruction)
                    rng = np.random.default_rng(seed)
                    obs = env.get_obs()

                    while env.take_action_cnt < env.step_lim and not env.eval_success:
                        state_vec = np.asarray(obs["joint_action"]["vector"], dtype=np.float32)
                        inp = {
                            "state": state_vec,
                            "prompt": instruction,
                            "images": {
                                dst: np.transpose(obs["observation"][src]["rgb"], (2, 0, 1))
                                for dst, src in (
                                    ("cam_high", "head_camera"),
                                    ("cam_left_wrist", "left_camera"),
                                    ("cam_right_wrist", "right_camera"),
                                )
                            },
                        }
                        rtc_ref = None
                        cur_frozen = 0
                        if prev_chunk is not None and len(prev_chunk) > execute_steps:
                            tail = prev_chunk[execute_steps:]
                            pad = np.repeat(tail[-1:], execute_steps, axis=0)
                            rtc_ref = np.concatenate([tail, pad], axis=0)
                            cur_frozen = 3 if method != "unsteered" else 0

                        steer_spec = build_task_steer_spec(
                            task,
                            env,
                            state_vec.astype(np.float64),
                            method,
                            num_candidates=(num_candidates if method in ("bkfs", "bkfs_t05", "ours_bkfs", "ours_bkfs_t05") else 1),
                            rtc_reference_rad=rtc_ref,
                            rtc_frozen=cur_frozen,
                            obs=obs,
                            perception=perception,
                            rgbd_cache=rgbd_cache,
                        )
                        noise = rng.standard_normal((50, 32)).astype(np.float32)
                        conn.send({"observation": inp, "steer_spec": steer_spec, "noise": noise})
                        if not conn.poll(180):
                            raise TimeoutError(f"Policy server timed out on {task}/{method}/seed={seed}")
                        pred = conn.recv()
                        if "error" in pred:
                            raise RuntimeError(pred["error"])

                        actions = np.asarray(pred["actions"], dtype=np.float64)
                        prev_chunk = actions
                        inferences_ms.append(float(pred["total_infer_ms"]))
                        dgns_ms.append(float(pred["dgn_ms"]))

                        for a_step in actions[:execute_steps]:
                            if env.take_action_cnt >= env.step_lim or env.eval_success:
                                break
                            env.take_action(a_step, action_type="qpos")
                            q_live = np.asarray(
                                list(env.robot.get_left_arm_jointState()) + list(env.robot.get_right_arm_jointState()),
                                dtype=np.float64,
                            )
                            joints_hist.append(q_live)
                        if env.take_action_cnt < env.step_lim and not env.eval_success:
                            obs = env.get_obs()

                    success = bool(env.eval_success or env.check_success())
                    steps_used = int(env.take_action_cnt)
                except Exception:
                    traceback.print_exc()
                    raise
                finally:
                    should_clear = clear_cache_every > 0 and ((ep_idx + 1) % clear_cache_every == 0)
                    _cleanup_env(env, clear_cache=should_clear)

                jerk = 0.0
                if len(joints_hist) >= 3:
                    tr = np.stack(joints_hist, axis=0)
                    al = np.diff(tr[:, :6], n=2, axis=0)
                    ar = np.diff(tr[:, 7:13], n=2, axis=0)
                    jerk = float(np.mean(np.sum(al * al, axis=-1)) + np.mean(np.sum(ar * ar, axis=-1)))

                m_rec["episodes"].append(
                    {
                        "seed": seed,
                        "success": success,
                        "steps": steps_used,
                        "elapsed_s": round(time.monotonic() - t0, 2),
                        "mean_infer_ms": round(float(np.mean(inferences_ms)), 2) if inferences_ms else 0.0,
                        "mean_dgn_ms": round(float(np.mean(dgns_ms)), 3) if dgns_ms else 0.0,
                        "joint_accel_energy": round(jerk, 6),
                    }
                )

                eps = m_rec["episodes"]
                n_done = len(eps)
                n_ok = sum(1 for r in eps if r["success"])
                m_rec["summary"] = {
                    "completed": n_done,
                    "successes": n_ok,
                    "success_rate": round(100.0 * n_ok / max(1, n_done), 1),
                    "mean_steps": round(float(np.mean([r["steps"] for r in eps])), 1),
                    "mean_infer_ms": round(float(np.mean([r["mean_infer_ms"] for r in eps])), 2),
                    "mean_dgn_ms": round(float(np.mean([r["mean_dgn_ms"] for r in eps])), 3),
                    "joint_accel_energy": round(float(np.mean([r["joint_accel_energy"] for r in eps])), 5),
                }
                tmp = out_json.with_suffix(".tmp")
                tmp.write_text(json.dumps(data, indent=2) + "\n")
                tmp.replace(out_json)

                if n_done % 10 == 0 or n_done == episodes:
                    s = m_rec["summary"]
                    print(
                        f"[robotwin:{task}/{setting}] {method:18s} | {n_done:2d}/{episodes} | "
                        f"SR={s['success_rate']:5.1f}% ({n_ok}/{n_done}) | "
                        f"steps={s['mean_steps']:5.1f} | dgn={s['mean_dgn_ms']:.2f}ms",
                        flush=True,
                    )

    return data


def main() -> None:
    p = argparse.ArgumentParser(description="BKFS RoboTwin 2.0 Closed-Loop Evaluation Client")
    p.add_argument("--simroot", type=Path, default=None, help="Path to RoboTwin 2.0 checkout (or set ROBOTWIN_ROOT)")
    p.add_argument("--task", required=True, choices=list(SUPPORTED_TASKS))
    p.add_argument("--setting", default="demo_randomized", choices=["demo_clean", "demo_randomized"])
    p.add_argument("--methods", default="unsteered,posthoc_fullconv,single_arm,bkfs,bkfs_t05")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--start-seed", type=int, default=100000)
    p.add_argument("--execute", type=int, default=10)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9871)
    p.add_argument("--num-candidates", type=int, default=1)
    p.add_argument("--perception", default="oracle", choices=["oracle", "rgbd"])
    p.add_argument("--clear-cache-every", type=int, default=1, help="Clear SAPIEN Vulkan render cache every N episodes")
    p.add_argument("--out-dir", type=Path, default=Path("outputs/robotwin"))
    args = p.parse_args()

    simroot_raw = args.simroot or os.environ.get("ROBOTWIN_ROOT")
    if not simroot_raw:
        raise SystemExit("Please pass --simroot or set ROBOTWIN_ROOT to your RoboTwin 2.0 directory.")
    simroot = Path(simroot_raw).expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()

    os.chdir(simroot)
    sys.path.insert(0, str(simroot))
    sys.path.append(str(simroot / "description/utils"))

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    evaluate_task_methods(
        simroot,
        args.task,
        args.setting,
        methods,
        args.episodes,
        args.start_seed,
        args.execute,
        args.host,
        args.port,
        out_dir,
        num_candidates=args.num_candidates,
        perception=args.perception,
        clear_cache_every=args.clear_cache_every,
    )


if __name__ == "__main__":
    main()
