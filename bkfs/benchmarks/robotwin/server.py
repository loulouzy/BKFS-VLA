"""Multi-Client PyTorch + Register-Resident Triton 1-Kernel BKFS Policy Server for RoboTwin 2.0.

Serves a frozen OpenPI PyTorch pi0.5 checkpoint (e.g. trained on RoboTwin 2.0 `aloha-agilex`)
over a local ``multiprocessing.connection.Listener`` socket so isolated SAPIEN RoboTwin 2.0
client processes can run matched-seed closed-loop evaluations across:
  - ``unsteered``        : Frozen pi0.5 10-step Euler flow matching
  - ``posthoc_fullconv`` : Frozen pi0.5 + Full-Convergence Post-Hoc IK (N=20 after denoising)
  - ``single_arm``       : In-loop Triton flow steering on a single arm only (ablation)
  - ``bkfs``             : Full 10-step annealed in-loop BKFS (dual-arm + 12-DoF relative)
  - ``bkfs_t05``         : Recommended mid-to-late in-loop BKFS (t <= 0.5)
  - ``waypoint_only_ik`` : No-VLA reference baseline (20-iter DGN from current proprioception)
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from multiprocessing.connection import Listener
import os
from pathlib import Path
import sys
import threading
import time
import traceback

import numpy as np
import torch

from bkfs.benchmarks.robotwin import get_authkey
from bkfs.kinematics import AlohaAgileXKinematics
from bkfs.steering import BKFSSteeringEngine, QuantileNormBridge, SteerSpec, openpi_model_denoiser
from bkfs.triton_dgn import TritonAlohaDGN


def _ensure_openpi_on_path(openpi_root: Path | None) -> None:
    if openpi_root is None:
        env_root = os.environ.get("OPENPI_ROOT")
        openpi_root = Path(env_root) if env_root else None
    if openpi_root is None:
        return
    for rel in ("src", "packages/openpi-client/src"):
        cand = (openpi_root / rel).resolve()
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))


def _detect_repo_id(ckpt_dir: Path, explicit: str | None) -> str:
    if explicit:
        return explicit
    assets_dir = ckpt_dir / "assets"
    if assets_dir.is_dir():
        matches = list(assets_dir.rglob("norm_stats.json"))
        if matches:
            return str(matches[0].parent.relative_to(assets_dir))
    return "local/robotwin_ten_tasks_zip_v21"


def load_robotwin_pi05_pt(
    ckpt_dir: Path,
    *,
    device: str = "cuda:0",
    repo_id: str | None = None,
    config_name: str = "pi05_robotwin_aloha",
    action_horizon: int = 50,
    delta_joint_actions: bool = False,
    adapt_to_pi: bool = False,
    center_crop: bool = True,
):
    """Load an OpenPI PyTorch pi0.5 RoboTwin Aloha checkpoint."""
    from openpi import transforms
    from openpi.models.pi0_config import Pi0Config
    from openpi.policies import policy_config
    from openpi.training import config as _c

    resolved_repo_id = _detect_repo_id(ckpt_dir, repo_id)

    class _CenterCrop(transforms.DataTransformFn):
        def __call__(self, data):
            res = dict(data)
            res["image"] = {}
            for k, img in data["image"].items():
                arr = np.asarray(img)
                h, w = arr.shape[:2]
                s = min(h, w)
                res["image"][k] = arr[(h - s) // 2 : (h + s) // 2, (w - s) // 2 : (w + s) // 2]
            return res

    @dataclasses.dataclass(frozen=True)
    class _RoboTwinAlohaData(_c.LeRobotAlohaDataConfig):
        use_center_crop: bool = True

        def create(self, assets_dirs, model_config):
            d = super().create(assets_dirs, model_config)
            if self.use_center_crop:
                return dataclasses.replace(d, data_transforms=d.data_transforms.push(inputs=[_CenterCrop()]))
            return d

    mcfg = Pi0Config(
        pi05=True,
        action_dim=32,
        action_horizon=int(action_horizon),
        discrete_state_input=True,
        paligemma_variant="gemma_2b",
        action_expert_variant="gemma_300m",
        dtype="bfloat16",
        pytorch_compile_mode=None,
    )
    cfg = _c.TrainConfig(
        name=config_name,
        model=mcfg,
        data=_RoboTwinAlohaData(
            repo_id=resolved_repo_id,
            base_config=_c.DataConfig(prompt_from_task=True),
            adapt_to_pi=adapt_to_pi,
            use_delta_joint_actions=delta_joint_actions,
            use_center_crop=center_crop,
            repack_transforms=transforms.Group(
                inputs=[
                    transforms.RepackTransform(
                        {
                            "images": {
                                "cam_high": "observation.images.cam_high",
                                "cam_left_wrist": "observation.images.cam_left_wrist",
                                "cam_right_wrist": "observation.images.cam_right_wrist",
                            },
                            "state": "observation.state",
                            "actions": "action",
                            "prompt": "prompt",
                        }
                    )
                ]
            ),
        ),
    )
    return policy_config.create_trained_policy(cfg, ckpt_dir, pytorch_device=device)


class RoboTwinSteeredPolicy:
    """Zero-sync pure-GPU Triton BKFS wrapper over a frozen OpenPI RoboTwin 2.0 pi0.5 policy."""

    def __init__(
        self,
        ckpt_dir: Path,
        *,
        urdf_path: Path | None = None,
        robotwin_root: Path | None = None,
        device: str = "cuda:0",
        repo_id: str | None = None,
        action_horizon: int = 50,
        delta_joint_actions: bool = False,
        adapt_to_pi: bool = False,
        center_crop: bool = True,
    ):
        self.policy = load_robotwin_pi05_pt(
            ckpt_dir,
            device=device,
            repo_id=repo_id,
            action_horizon=action_horizon,
            delta_joint_actions=delta_joint_actions,
            adapt_to_pi=adapt_to_pi,
            center_crop=center_crop,
        )
        self.model = self.policy._model  # noqa: SLF001
        self.model.requires_grad_(False)
        self.device = next(self.model.parameters()).device
        self.norm_bridge = QuantileNormBridge.from_checkpoint(ckpt_dir)
        self.kin = AlohaAgileXKinematics(urdf_path=urdf_path, robotwin_root=robotwin_root)
        self.tdgn = TritonAlohaDGN(self.kin, self.device)
        self.horizon = int(self.model.config.action_horizon)
        self.total_dims = int(self.model.config.action_dim)
        self.engine = BKFSSteeringEngine(
            self.kin,
            self.norm_bridge,
            solver=self.tdgn,
            device=self.device,
            action_horizon=self.horizon,
            total_action_dims=self.total_dims,
            delta_joint_actions=delta_joint_actions,
        )
        self._warmup_triton()

    def _warmup_triton(self) -> None:
        if not self.tdgn.supported:
            return
        for bsz in (1, 4):
            q = torch.zeros((bsz, 46, 6), device=self.device, dtype=torch.float32)
            r = torch.zeros((1, 46, 3), device=self.device, dtype=torch.float32)
            w = torch.ones((1, 46, 1), device=self.device, dtype=torch.float32)
            self.tdgn.project_single_arm("left", q, r, w, gain_alpha=1.0, n_inner=4)
            self.tdgn.project_single_arm("right", q, r, w, gain_alpha=1.0, n_inner=4)
            self.tdgn.project_bimanual_relative(q, q, r, w, gain=1.0, n_inner=4)
        torch.cuda.synchronize(self.device)

    def infer(
        self,
        observation: dict,
        steer_spec: dict,
        *,
        noise_np: np.ndarray | None = None,
        num_steps: int = 10,
    ) -> dict:
        import jax
        from openpi.models import model as _openpi_model

        spec = SteerSpec.from_dict(steer_spec)
        state_now = np.asarray(observation["state"], dtype=np.float64)
        num_cand = spec.num_candidates

        if spec.method == "waypoint_only_ik":
            dummy_noise = torch.zeros((1, self.horizon, self.total_dims), device=self.device)
            return self.engine.denoise_and_steer(
                lambda x, t: torch.zeros_like(x),
                state_now,
                spec,
                noise=dummy_noise,
                num_steps=num_steps,
            )

        inputs = self.policy._input_transform(dict(observation))  # noqa: SLF001

        def _to_t(arr):
            return torch.as_tensor(np.asarray(arr), device=self.device).unsqueeze(0)

        obs_obj = _openpi_model.Observation.from_dict(jax.tree.map(_to_t, inputs))
        denoise_fn = openpi_model_denoiser(self.model, obs_obj, batch=num_cand)

        if noise_np is not None:
            n_arr = np.asarray(noise_np, dtype=np.float32)
            if n_arr.ndim == 2:
                n_arr = n_arr[None]
            noise = torch.from_numpy(n_arr[:num_cand]).to(self.device)
            if noise.shape[0] < num_cand:
                extra = self.model.sample_noise((num_cand - noise.shape[0], self.horizon, self.total_dims), self.device)
                noise = torch.cat([noise, extra], dim=0)
        else:
            noise = self.model.sample_noise((num_cand, self.horizon, self.total_dims), self.device)

        return self.engine.denoise_and_steer(
            denoise_fn,
            state_now,
            spec,
            noise=noise,
            num_steps=num_steps,
        )


def main() -> None:
    p = argparse.ArgumentParser(description="BKFS RoboTwin 2.0 PyTorch/Triton Policy Server")
    p.add_argument("--checkpoint", type=Path, required=True, help="Path to converted OpenPI PyTorch pi0.5 checkpoint")
    p.add_argument("--robotwin-root", type=Path, default=None, help="Path to RoboTwin 2.0 checkout (or set ROBOTWIN_ROOT)")
    p.add_argument("--urdf", type=Path, default=None, help="Explicit path to arx5_description_isaac.urdf")
    p.add_argument("--openpi-root", type=Path, default=None, help="Path to OpenPI checkout if not installed in site-packages")
    p.add_argument("--repo-id", default=None, help="Auto-detected from assets/*/norm_stats.json if omitted")
    p.add_argument("--action-horizon", type=int, default=50)
    p.add_argument("--delta-actions", action="store_true", help="Enable for checkpoints trained with delta joint actions")
    p.add_argument("--adapt-to-pi", action="store_true", help="Enable OpenPI Aloha joint-sign adaptation")
    p.add_argument("--no-center-crop", action="store_true", help="Disable square center-crop input transform")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9871)
    p.add_argument("--ready", type=Path, default=None, help="Optional path to write JSON readiness sentinel")
    args = p.parse_args()
    authkey = get_authkey()

    _ensure_openpi_on_path(args.openpi_root)

    t0 = time.monotonic()
    sp = RoboTwinSteeredPolicy(
        args.checkpoint,
        urdf_path=args.urdf,
        robotwin_root=args.robotwin_root,
        device=args.device,
        repo_id=args.repo_id,
        action_horizon=args.action_horizon,
        delta_joint_actions=args.delta_actions,
        adapt_to_pi=args.adapt_to_pi,
        center_crop=(not args.no_center_crop),
    )
    dummy_obs = {
        "state": np.zeros(14, np.float32),
        "images": {c: np.zeros((3, 240, 320), np.uint8) for c in ("cam_high", "cam_left_wrist", "cam_right_wrist")},
        "prompt": "Lift the pot.",
    }
    _ = sp.infer(dummy_obs, {"method": "unsteered", "mode": "none"})
    warm_s = time.monotonic() - t0

    gpu_lock = threading.Lock()
    shutdown_evt = threading.Event()

    def _handle_client(conn):
        with conn:
            while not shutdown_evt.is_set():
                try:
                    req = conn.recv()
                except EOFError:
                    break
                if req.get("command") == "shutdown":
                    shutdown_evt.set()
                    conn.send({"ok": True})
                    return
                try:
                    with gpu_lock:
                        res = sp.infer(
                            req["observation"],
                            req.get("steer_spec", {"method": "unsteered", "mode": "none"}),
                            noise_np=req.get("noise"),
                        )
                    conn.send(res)
                except Exception:
                    conn.send({"error": traceback.format_exc()})

    with Listener((args.host, args.port), authkey=authkey) as listener:
        if args.ready is not None:
            args.ready.parent.mkdir(parents=True, exist_ok=True)
            args.ready.write_text(
                json.dumps(
                    {
                        "ready": True,
                        "host": args.host,
                        "port": args.port,
                        "checkpoint": str(args.checkpoint),
                        "warmup_s": round(warm_s, 2),
                        "triton_supported": sp.tdgn.supported,
                        "concurrent": True,
                    },
                    indent=2,
                )
            )
        print(
            f"[bkfs-robotwin-server] READY on {args.host}:{args.port} "
            f"(warmup={warm_s:.1f}s, triton={sp.tdgn.supported})",
            flush=True,
        )
        while not shutdown_evt.is_set():
            conn = listener.accept()
            t = threading.Thread(target=_handle_client, args=(conn,), daemon=True)
            t.start()


if __name__ == "__main__":
    main()
