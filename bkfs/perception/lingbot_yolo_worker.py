"""Persistent GPU worker co-locating LingBot-Depth v0.5 and optional zero-shot YOLO26s-seg.

Runs LingBot-Depth metric depth completion (~64 ms on RTX 4090) and optional zero-shot
YOLO26s-seg instance segmentation (+4.9 ms, 1.39 GB combined VRAM) inside one GPU round-trip
over binary-framed stdin/stdout, allowing per-frame switching between ``yolo_seg=true`` and
``yolo_seg=false`` without restarting the worker.

Usage:
    python -m bkfs.perception.lingbot_yolo_worker \\
      --lingbot-ckpt robbyant/lingbot-depth-pretrain-vitl-14-v0.5 \\
      --yolo-ckpt yolo26s-seg.pt \\
      --yolo-classes 41
"""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

DEFAULT_LINGBOT_CKPT = os.environ.get(
    "BKFS_LINGBOT_CKPT", "robbyant/lingbot-depth-pretrain-vitl-14-v0.5"
)
DEFAULT_YOLO_CKPT = os.environ.get("BKFS_YOLO_CKPT", "yolo26s-seg.pt")


def _read_exact(stream, n: int) -> bytes:
    if n <= 0:
        return b""
    chunks = []
    rem = n
    while rem > 0:
        buf = stream.read(rem)
        if not buf:
            raise EOFError(f"Unexpected EOF while reading {n} bytes (remaining {rem})")
        chunks.append(buf)
        rem -= len(buf)
    return b"".join(chunks)


def _write_json_and_payload(out, header: dict, payload: bytes = b"") -> None:
    out.write((json.dumps(header, ensure_ascii=False) + "\n").encode("utf-8"))
    if payload:
        out.write(payload)
    out.flush()


def _run_yolo_seg(
    yolo_model,
    rgb_np: np.ndarray,
    *,
    device: torch.device,
    classes: list[int],
    conf: float = 0.25,
    max_instances: int = 15,
) -> tuple[np.ndarray | None, list[dict], float]:
    """Run zero-shot YOLO26s-seg on an RGB `(H, W, 3)` uint8 frame.

    Returns ``(mask_id_map_or_None, instances_meta, yolo_ms)`` where ``mask_id_map`` is
    ``(H, W) uint8`` with ``0 = background`` and ``1..K = instance id``.
    """
    h, w = int(rgb_np.shape[0]), int(rgb_np.shape[1])
    bgr_np = np.ascontiguousarray(rgb_np[:, :, ::-1])  # Ultralytics expects BGR for numpy inputs
    t0 = time.perf_counter()
    res = yolo_model.predict(
        bgr_np,
        conf=float(conf),
        classes=classes if classes else None,
        imgsz=640,
        retina_masks=True,
        verbose=False,
        device=0 if device.type == "cuda" else "cpu",
    )[0]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    yolo_ms = round((time.perf_counter() - t0) * 1e3, 1)

    if res.boxes is None or len(res.boxes) == 0 or res.masks is None or res.masks.data is None:
        return None, [], yolo_ms

    confs = res.boxes.conf.detach().float().cpu().numpy()
    boxes = res.boxes.xyxy.detach().float().cpu().numpy()
    cls_ids = res.boxes.cls.detach().long().cpu().numpy()
    masks = res.masks.data.detach().float().cpu().numpy()

    order = np.argsort(-confs)[:max_instances]
    mask_id_map = np.zeros((h, w), dtype=np.uint8)
    selected: list[tuple[int, float, int, np.ndarray, np.ndarray]] = []
    for rank, idx in enumerate(order, start=1):
        m = masks[int(idx)]
        if m.shape != (h, w):
            m_im = Image.fromarray((m > 0.5).astype(np.uint8) * 255).resize((w, h), Image.NEAREST)
            m_bool = np.asarray(m_im, dtype=np.uint8) > 127
        else:
            m_bool = m > 0.5
        if int(m_bool.sum()) < 16:
            continue
        selected.append((rank, float(confs[int(idx)]), int(cls_ids[int(idx)]), boxes[int(idx)], m_bool))

    if not selected:
        return None, [], yolo_ms

    for inst_id, _, _, _, m_bool in reversed(selected):
        mask_id_map[m_bool] = np.uint8(inst_id)

    meta = [
        {
            "id": int(inst_id),
            "class_id": int(cid),
            "conf": round(float(c_val), 3),
            "bbox_xyxy": [round(float(v), 1) for v in xyxy.tolist()],
            "area_px": int((mask_id_map == inst_id).sum()),
        }
        for inst_id, c_val, cid, xyxy, _ in selected
    ]
    return mask_id_map, meta, yolo_ms


def main() -> int:
    parser = argparse.ArgumentParser(description="Co-located LingBot-Depth v0.5 + YOLO26s-seg GPU worker")
    parser.add_argument("--lingbot-ckpt", type=str, default=DEFAULT_LINGBOT_CKPT)
    parser.add_argument("--lingbot-repo", type=str, default="", help="Optional path to local lingbot-depth clone")
    parser.add_argument("--yolo-ckpt", type=str, default=DEFAULT_YOLO_CKPT, help="Path/name for YOLO26s-seg (empty disables YOLO)")
    parser.add_argument("--yolo-classes", type=str, default="41", help="Comma-separated COCO class IDs (41=cup)")
    parser.add_argument("--yolo-conf", type=float, default=0.25)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    if args.lingbot_repo:
        repo_dir = Path(args.lingbot_repo).resolve()
        if repo_dir.is_dir() and str(repo_dir) not in sys.path:
            sys.path.insert(0, str(repo_dir))

    classes = [int(c.strip()) for c in str(args.yolo_classes).split(",") if c.strip()]
    inp = sys.stdin.buffer
    out = sys.stdout.buffer

    yolo_model = None
    yolo_error = ""
    try:
        from mdm.model.v2 import MDMModel

        t0 = time.perf_counter()
        device = torch.device(args.device)
        model = MDMModel.from_pretrained(str(args.lingbot_ckpt))
        if hasattr(model, "enable_pytorch_native_sdpa"):
            model.enable_pytorch_native_sdpa()
        model = model.to(device).eval()

        use_fp16 = device.type == "cuda"
        with torch.inference_mode():
            w_img = torch.zeros((1, 3, 360, 640), dtype=torch.float32, device=device)
            w_dep = torch.full((1, 360, 640), 0.85, dtype=torch.float32, device=device)
            w_intr = torch.tensor(
                [[[0.56, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]]],
                dtype=torch.float32,
                device=device,
            )
            _ = model.infer(w_img, depth_in=w_dep, intrinsics=w_intr, resolution_level=5, use_fp16=use_fp16)
            if device.type == "cuda":
                torch.cuda.synchronize(device)

        yolo_ckpt_str = str(args.yolo_ckpt or "").strip()
        if yolo_ckpt_str:
            try:
                from ultralytics import YOLO

                yolo_model = YOLO(yolo_ckpt_str)
                yolo_model.to(device)
                _ = _run_yolo_seg(
                    yolo_model,
                    np.zeros((360, 640, 3), dtype=np.uint8),
                    device=device,
                    classes=classes,
                    conf=float(args.yolo_conf),
                )
            except Exception as y_exc:
                yolo_model = None
                yolo_error = f"{type(y_exc).__name__}: {y_exc}"

        load_ms = round((time.perf_counter() - t0) * 1e3, 1)
        vram_gb = round(torch.cuda.memory_allocated(device) / 1e9, 2) if device.type == "cuda" else 0.0
        _write_json_and_payload(
            out,
            {
                "ready": True,
                "device": str(device),
                "load_ms": load_ms,
                "vram_gb": vram_gb,
                "yolo_ready": yolo_model is not None,
                "yolo_error": yolo_error,
            },
        )
    except Exception as exc:
        _write_json_and_payload(out, {"ready": False, "error": f"{type(exc).__name__}: {exc}"})
        return 1

    while True:
        raw_line = inp.readline()
        if not raw_line:
            break
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as exc:
            _write_json_and_payload(out, {"ok": False, "error": f"JSON parse error: {exc}"})
            continue
        if req.get("cmd") == "quit":
            _write_json_and_payload(out, {"ok": True, "quit": True})
            break

        try:
            w = int(req["width"])
            h = int(req["height"])
            rgb_fmt = str(req.get("rgb_format", "rgb")).lower()
            rgb_raw = _read_exact(inp, int(req["rgb_bytes"]))
            dep_raw = _read_exact(inp, int(req["depth_bytes"]))
            fx, fy, cx, cy = float(req["fx"]), float(req["fy"]), float(req["cx"]), float(req["cy"])
            res_lvl = max(0, min(9, int(req.get("resolution_level", 5))))

            if rgb_fmt == "jpeg":
                im = Image.open(io.BytesIO(rgb_raw)).convert("RGB")
                if im.size != (w, h):
                    im = im.resize((w, h), Image.BILINEAR)
                rgb_np = np.asarray(im, dtype=np.uint8)
            else:
                rgb_np = np.frombuffer(rgb_raw, dtype=np.uint8).reshape(h, w, 3)

            dep_np = np.frombuffer(dep_raw, dtype=np.float32).reshape(h, w).copy()
            dep_np[~np.isfinite(dep_np) | (dep_np <= 0.05) | (dep_np > 5.0)] = 0.0

            t_inf = time.perf_counter()
            img_t = torch.from_numpy(rgb_np.astype(np.float32) * (1.0 / 255.0)).permute(2, 0, 1).unsqueeze(0).to(device)
            dep_t = torch.from_numpy(dep_np).unsqueeze(0).to(device)
            intr_t = torch.tensor(
                [[[fx / float(w), 0.0, cx / float(w)], [0.0, fy / float(h), cy / float(h)], [0.0, 0.0, 1.0]]],
                dtype=torch.float32,
                device=device,
            )
            with torch.inference_mode():
                result = model.infer(img_t, depth_in=dep_t, intrinsics=intr_t, resolution_level=res_lvl, use_fp16=use_fp16)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
            depth_out_m = result["depth"][0].detach().float().cpu().numpy()
            infer_ms = round((time.perf_counter() - t_inf) * 1e3, 1)

            depth_out_m = np.where(np.isfinite(depth_out_m) & (depth_out_m > 0.05) & (depth_out_m < 10.0), depth_out_m, 0.0)
            depth_mm = np.clip(np.round(depth_out_m * 1000.0), 0.0, 65535.0).astype(np.uint16)
            payload = depth_mm.tobytes()

            want_yolo = bool(req.get("yolo_seg", False)) and yolo_model is not None
            yolo_ms = None
            yolo_instances: list[dict] = []
            mask_payload = b""
            if want_yolo:
                try:
                    mask_id_map, yolo_instances, yolo_ms = _run_yolo_seg(
                        yolo_model,
                        rgb_np,
                        device=device,
                        classes=classes,
                        conf=float(req.get("yolo_conf", args.yolo_conf)),
                    )
                    if mask_id_map is not None:
                        mask_payload = np.ascontiguousarray(mask_id_map, dtype=np.uint8).tobytes()
                except Exception:
                    yolo_instances = []
                    mask_payload = b""

            _write_json_and_payload(
                out,
                {
                    "ok": True,
                    "width": w,
                    "height": h,
                    "infer_ms": infer_ms,
                    "depth_bytes": len(payload),
                    "yolo_ms": yolo_ms,
                    "yolo_instances": yolo_instances,
                    "mask_bytes": len(mask_payload),
                },
                payload + mask_payload,
            )
        except EOFError:
            break
        except Exception as exc:
            _write_json_and_payload(out, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
