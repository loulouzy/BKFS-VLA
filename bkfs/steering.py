"""Framework-Agnostic Bimanual Kinematic Flow Steering (BKFS) Engine.

Implements zero-backpropagation inference-time kinematic guidance inside a rectified-flow
VLA's Euler denoising loop:
  1. Tweedie clean action estimate: ``x0_hat = x_t - t * v_theta(x_t, t)``
  2. Quantile unnormalization from ``[-1, 1]`` model space to physical joint radians
  3. Analytical URDF single-arm / dual-arm / 12-DoF relative DGN projection
  4. Quantile re-normalization and velocity rewrite: ``v' = (x_t - x0_hat') / t``
  5. Exact Real-Time Chunking (RTC) frozen-prefix invariance (0.0000 rad seam error)

Supported steering methods:
  - ``unsteered``:        Frozen VLA denoising (0 DGN overhead)
  - ``bkfs_t05``:         Recommended mid-to-late in-loop steering (``t <= 0.5``)
  - ``bkfs``:             Full 10-step annealed in-loop steering (``t <= 1.0``)
  - ``last_1_step``:      Final-step-only ablation (``t = 0.1``)
  - ``single_arm``:       Single-arm-only in-loop ablation (no bimanual coupling)
  - ``posthoc_fullconv``: Full-convergence post-hoc IK baseline (N=20 after denoising)
  - ``waypoint_only_ik``: No-VLA reference baseline (20-iter DGN from current proprioception)
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Callable, Literal

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover - optional torch dependency
    torch = None

from .kinematics import DualArmURDFKinematics, TorchDualArmKinematics

SteerMethod = Literal[
    "unsteered",
    "bkfs",
    "bkfs_t05",
    "last_1_step",
    "single_arm",
    "posthoc_fullconv",
    "waypoint_only_ik",
]
SteerMode = Literal[
    "none",
    "left_only",
    "right_only",
    "dual_independent",
    "bimanual_relative",
    "dual_and_rel",
]


class QuantileNormBridge:
    """Bit-exact OpenPI pi0.5 quantile normalization / unnormalization for 14-DoF dual-arm actions."""

    def __init__(self, q01: np.ndarray, q99: np.ndarray, *, action_dims: int = 14):
        self.action_dims = int(action_dims)
        self.q01 = np.asarray(q01, dtype=np.float64)[: self.action_dims]
        self.q99 = np.asarray(q99, dtype=np.float64)[: self.action_dims]
        self.span = (self.q99 - self.q01) + 1e-6
        self._gpu_cache: dict[str, tuple[Any, Any, Any]] = {}

    @classmethod
    def from_checkpoint(cls, ckpt_dir: str | Path, *, action_dims: int = 14) -> "QuantileNormBridge":
        ckpt_path = Path(ckpt_dir).expanduser().resolve()
        matches = list((ckpt_path / "assets").rglob("norm_stats.json"))
        if not matches:
            direct = ckpt_path / "norm_stats.json"
            if direct.is_file():
                matches = [direct]
        if not matches:
            raise FileNotFoundError(f"No norm_stats.json found under {ckpt_path}")
        raw = json.loads(matches[0].read_text(encoding="utf-8"))
        act = raw["norm_stats"]["actions"]
        return cls(
            np.asarray(act["q01"], dtype=np.float64),
            np.asarray(act["q99"], dtype=np.float64),
            action_dims=action_dims,
        )

    def _tensors(self, device: "torch.device") -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
        key = str(device)
        cached = self._gpu_cache.get(key)
        if cached is None:
            q01_t = torch.tensor(self.q01, dtype=torch.float32, device=device)
            half_span_t = torch.tensor(0.5 * self.span, dtype=torch.float32, device=device)
            two_inv_span_t = torch.tensor(2.0 / self.span, dtype=torch.float32, device=device)
            cached = (q01_t, half_span_t, two_inv_span_t)
            self._gpu_cache[key] = cached
        return cached

    def unnormalize(self, x_model: np.ndarray) -> np.ndarray:
        """Map model space ``[-1, 1]`` to physical joint radians."""
        return (x_model[..., : self.action_dims] + 1.0) * 0.5 * self.span + self.q01

    def normalize(self, q_rad: np.ndarray) -> np.ndarray:
        """Map physical joint radians to model space ``[-1, 1]``."""
        return (q_rad[..., : self.action_dims] - self.q01) / self.span * 2.0 - 1.0

    def unnormalize_torch(self, x_model: "torch.Tensor") -> "torch.Tensor":
        q01_t, half_span_t, _ = self._tensors(x_model.device)
        return (x_model[..., : self.action_dims].float() + 1.0) * half_span_t + q01_t

    def normalize_torch(self, q_rad: "torch.Tensor") -> "torch.Tensor":
        q01_t, _, two_inv_span_t = self._tensors(q_rad.device)
        return (q_rad[..., : self.action_dims].float() - q01_t) * two_inv_span_t - 1.0


def flow_step_schedule(t: float, base_gain: float = 1.0) -> float:
    """Flow-time annealing schedule ``eta(t)`` over ``t in (0, 1]``.

    Gentle at early high-noise steps so the VLA establishes its skill prior, ramping smoothly
    toward ``base_gain`` as ``t -> 0.1`` for millimeter-accurate endpoint convergence.
    """
    t_clamped = max(0.0, min(1.0, float(t)))
    ramp = min(1.0, 0.45 + 0.62 * (1.0 - t_clamped))
    return float(base_gain * ramp)


def make_smooth_corridor(
    p_start: np.ndarray,
    p_end: np.ndarray,
    n_free: int,
    *,
    fps: float = 30.0,
    speed_mps: float = 0.28,
) -> np.ndarray:
    """Build a C1 cubic-smoothstep Cartesian reference trajectory from ``p_start`` to ``p_end``."""
    dt = 1.0 / max(1.0, float(fps))
    p0 = np.asarray(p_start, dtype=np.float64)
    p1 = np.asarray(p_end, dtype=np.float64)
    dist = float(np.linalg.norm(p1 - p0))
    steps = np.arange(1, int(n_free) + 1, dtype=np.float64)
    s_raw = np.minimum(1.0, (steps * dt * float(speed_mps)) / max(dist, 1e-4))
    s_k = s_raw * s_raw * (3.0 - 2.0 * s_raw)
    return (1.0 - s_k[:, None]) * p0[None, :] + s_k[:, None] * p1[None, :]


def make_cosine_ramp(n_free: int, ramp_steps: int = 8) -> np.ndarray:
    """Smooth half-cosine ramp from 0 to 1 over ``ramp_steps`` after the frozen RTC prefix."""
    if int(ramp_steps) <= 0:
        return np.ones(int(n_free), dtype=np.float64)
    steps = np.arange(1, int(n_free) + 1, dtype=np.float64)
    u = np.minimum(1.0, steps / max(1.0, float(ramp_steps)))
    return 0.5 * (1.0 - np.cos(np.pi * u))


@dataclass(frozen=True)
class SteerSpec:
    """Per-request kinematic flow steering specification."""

    method: SteerMethod = "unsteered"
    mode: SteerMode = "none"
    left_target_m: tuple[float, float, float] | None = None
    right_target_m: tuple[float, float, float] | None = None
    rel_target_m: tuple[float, float, float] | None = None
    left_mob: float = 0.5
    right_mob: float = 0.5
    corridor_speed_mps: float = 0.14
    step_gain: float = 0.85
    damping: float = 1.5e-2
    max_dq: float = 0.12
    n_inner: int = 4
    ramp_steps: int = 14
    fps: float = 30.0
    num_candidates: int = 1
    rtc_frozen: int = 0
    rtc_reference_rad: np.ndarray | None = None
    posthoc_iters: int = 20

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "SteerSpec":
        method_raw = str(raw.get("method", "unsteered"))
        # Accept legacy alias names seamlessly
        alias_map = {
            "ours_bkfs": "bkfs",
            "ours_bkfs_t05": "bkfs_t05",
            "cairn_single_arm": "single_arm",
        }
        method = alias_map.get(method_raw, method_raw)

        def _vec3(val: Any) -> tuple[float, float, float] | None:
            if val is None:
                return None
            return (float(val[0]), float(val[1]), float(val[2]))

        return cls(
            method=method,  # type: ignore[arg-type]
            mode=str(raw.get("mode", "none")),  # type: ignore[arg-type]
            left_target_m=_vec3(raw.get("left_target_m")),
            right_target_m=_vec3(raw.get("right_target_m")),
            rel_target_m=_vec3(raw.get("rel_target_m")),
            left_mob=float(raw.get("left_mob", 0.5)),
            right_mob=float(raw.get("right_mob", 0.5)),
            corridor_speed_mps=float(raw.get("corridor_speed_mps", 0.14)),
            step_gain=float(raw.get("step_gain", 0.85)),
            damping=float(raw.get("damping", 1.5e-2)),
            max_dq=float(raw.get("max_dq", 0.12)),
            n_inner=int(raw.get("n_inner", 4)),
            ramp_steps=int(raw.get("ramp_steps", 14)),
            fps=float(raw.get("fps", 30.0)),
            num_candidates=max(1, int(raw.get("num_candidates", 1))),
            rtc_frozen=max(0, int(raw.get("rtc_frozen", 0))),
            rtc_reference_rad=raw.get("rtc_reference_rad"),
            posthoc_iters=int(raw.get("posthoc_iters", 20)),
        )


def openpi_model_denoiser(model: Any, observation: Any, *, batch: int = 1) -> Callable[[Any, Any], Any]:
    """Compute the PaliGemma prefix KV cache once and return a fast action-expert velocity closure."""
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

    with torch.no_grad():
        images, img_masks, lang_tokens, lang_masks, state = model._preprocess_observation(
            observation, train=False
        )
        prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
            images, img_masks, lang_tokens, lang_masks
        )
        att_masks = model._prepare_attention_masks_4d(make_att_2d_masks(prefix_pad_masks, prefix_att_masks))
        model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001
        _, cache = model.paligemma_with_expert.forward(
            attention_mask=att_masks,
            position_ids=torch.cumsum(prefix_pad_masks, dim=1) - 1,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
    if batch > 1:
        cache.batch_repeat_interleave(batch)
        state = state.expand(batch, -1)
        prefix_pad_masks = prefix_pad_masks.expand(batch, -1)
    return lambda x, t: model.denoise_step(state, prefix_pad_masks, cache, x, t)


class BKFSSteeringEngine:
    """In-loop rectified-flow kinematic steering engine for any 14-DoF joint-space flow VLA."""

    def __init__(
        self,
        kin: DualArmURDFKinematics,
        norm_bridge: QuantileNormBridge,
        *,
        solver: Any | None = None,
        device: "torch.device | str" = "cpu",
        action_horizon: int = 50,
        total_action_dims: int = 32,
        delta_joint_actions: bool = False,
    ):
        if torch is None:
            raise RuntimeError("PyTorch is required for BKFSSteeringEngine.")
        self.kin = kin
        self.norm_bridge = norm_bridge
        self.device = torch.device(device)
        self.solver = solver if solver is not None else TorchDualArmKinematics(kin, self.device)
        self.action_horizon = int(action_horizon)
        self.total_action_dims = int(total_action_dims)
        self.delta_joint_actions = bool(delta_joint_actions)

    def _delta_offset_np(self, state_arr: np.ndarray) -> np.ndarray:
        off = np.zeros(14, dtype=np.float64)
        if self.delta_joint_actions:
            off[:6] = state_arr[:6]
            off[7:13] = state_arr[7:13]
        return off

    def _prepare_targets(self, state_now: np.ndarray, spec: SteerSpec, start_k: int) -> dict[str, Any]:
        n_free = self.action_horizon - start_k
        w_np = make_cosine_ramp(n_free, spec.ramp_steps)
        w_t = torch.tensor(w_np, dtype=torch.float32, device=self.device)[None, :, None]

        pl0, _, _ = self.kin.fk_and_pos_jacobian("left", state_now[:6])
        pr0, _, _ = self.kin.fk_and_pos_jacobian("right", state_now[7:13])

        out: dict[str, Any] = {
            "mode": spec.mode,
            "start_k": start_k,
            "n_free": n_free,
            "w_np": w_np,
            "w_t": w_t,
            "step_gain": spec.step_gain,
            "damping": spec.damping,
            "max_dq": spec.max_dq,
            "n_inner": spec.n_inner,
            "left_mob": spec.left_mob,
            "right_mob": spec.right_mob,
        }
        if spec.left_target_m is not None:
            ref_l = make_smooth_corridor(
                pl0, np.asarray(spec.left_target_m, dtype=np.float64), n_free,
                fps=spec.fps, speed_mps=spec.corridor_speed_mps,
            )
            out["ref_l_np"] = ref_l
            out["ref_l_t"] = torch.tensor(ref_l, dtype=torch.float32, device=self.device)[None]
        if spec.right_target_m is not None:
            ref_r = make_smooth_corridor(
                pr0, np.asarray(spec.right_target_m, dtype=np.float64), n_free,
                fps=spec.fps, speed_mps=spec.corridor_speed_mps,
            )
            out["ref_r_np"] = ref_r
            out["ref_r_t"] = torch.tensor(ref_r, dtype=torch.float32, device=self.device)[None]
        if spec.rel_target_m is not None:
            ref_rel = make_smooth_corridor(
                pl0 - pr0, np.asarray(spec.rel_target_m, dtype=np.float64), n_free,
                fps=spec.fps, speed_mps=spec.corridor_speed_mps,
            )
            out["ref_rel_np"] = ref_rel
            out["ref_rel_t"] = torch.tensor(ref_rel, dtype=torch.float32, device=self.device)[None]
        return out

    def _apply_step(self, q0: "torch.Tensor", prep: dict[str, Any], eta: float) -> "torch.Tensor":
        mode = prep["mode"]
        if mode == "none" or eta <= 0.0:
            return q0
        q_out = q0.clone()
        sk = prep["start_k"]
        w_t = prep["w_t"]
        damp = prep["damping"]
        mdq = prep["max_dq"]
        ni = prep["n_inner"]

        if mode in ("left_only", "dual_independent", "dual_and_rel") and "ref_l_t" in prep:
            q_out[:, sk:, :6] = self.solver.project_single_arm(
                "left", q_out[:, sk:, :6], prep["ref_l_t"], w_t,
                gain_alpha=eta, damping=damp, max_dq=mdq, n_inner=ni,
            )
        if mode in ("right_only", "dual_independent", "dual_and_rel") and "ref_r_t" in prep:
            q_out[:, sk:, 7:13] = self.solver.project_single_arm(
                "right", q_out[:, sk:, 7:13], prep["ref_r_t"], w_t,
                gain_alpha=eta, damping=damp, max_dq=mdq, n_inner=ni,
            )
        if mode in ("bimanual_relative", "dual_and_rel") and "ref_rel_t" in prep:
            ql_n, qr_n = self.solver.project_bimanual_relative(
                q_out[:, sk:, :6], q_out[:, sk:, 7:13], prep["ref_rel_t"], w_t,
                gain=eta, left_mobility=prep["left_mob"], right_mobility=prep["right_mob"],
                damping=damp, max_dq=mdq, n_inner=ni,
            )
            q_out[:, sk:, :6] = ql_n
            q_out[:, sk:, 7:13] = qr_n
        return q_out

    def _apply_posthoc_fullconv(self, q_chunk: np.ndarray, prep: dict[str, Any], n_iters: int = 20) -> np.ndarray:
        mode = prep["mode"]
        if mode == "none":
            return q_chunk
        q_out = q_chunk.copy()
        sk = prep["start_k"]
        w = prep["w_np"][:, None]
        damp = prep["damping"]
        mdq = prep["max_dq"]

        if mode in ("left_only", "dual_independent", "dual_and_rel") and "ref_l_np" in prep:
            q_orig = q_out[sk:, :6].copy()
            qp = q_orig.copy()
            for _ in range(n_iters):
                dq, _ = self.kin.single_arm_dgn_batch("left", qp, prep["ref_l_np"], damping=damp, max_dq=mdq)
                qp = qp + dq
            lo, hi = self.kin.limits("left")
            q_out[sk:, :6] = np.clip(q_orig + w * (qp - q_orig), lo, hi)

        if mode in ("right_only", "dual_independent", "dual_and_rel") and "ref_r_np" in prep:
            q_orig = q_out[sk:, 7:13].copy()
            qp = q_orig.copy()
            for _ in range(n_iters):
                dq, _ = self.kin.single_arm_dgn_batch("right", qp, prep["ref_r_np"], damping=damp, max_dq=mdq)
                qp = qp + dq
            lo, hi = self.kin.limits("right")
            q_out[sk:, 7:13] = np.clip(q_orig + w * (qp - q_orig), lo, hi)

        if mode in ("bimanual_relative", "dual_and_rel") and "ref_rel_np" in prep:
            ql_o = q_out[sk:, :6].copy()
            qr_o = q_out[sk:, 7:13].copy()
            qlp, qrp = ql_o.copy(), qr_o.copy()
            for _ in range(n_iters):
                dql, dqr, _ = self.kin.bimanual_relative_dgn_batch(
                    qlp, qrp, prep["ref_rel_np"],
                    left_mobility=prep["left_mob"], right_mobility=prep["right_mob"],
                    damping=damp, max_dq=mdq,
                )
                qlp = qlp + dql
                qrp = qrp + dqr
            lo_l, hi_l = self.kin.limits("left")
            lo_r, hi_r = self.kin.limits("right")
            q_out[sk:, :6] = np.clip(ql_o + w * (qlp - ql_o), lo_l, hi_l)
            q_out[sk:, 7:13] = np.clip(qr_o + w * (qrp - qr_o), lo_r, hi_r)

        return q_out

    def denoise_and_steer(
        self,
        denoise_fn: Callable[["torch.Tensor", "torch.Tensor"], "torch.Tensor"],
        state_now: np.ndarray,
        spec: SteerSpec,
        *,
        noise: "torch.Tensor",
        num_steps: int = 10,
    ) -> dict[str, Any]:
        """Run ``num_steps`` Euler rectified-flow integration with optional in-loop BKFS steering."""
        is_cuda = self.device.type == "cuda"
        if is_cuda:
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        state_arr = np.asarray(state_now, dtype=np.float64)
        num_cand = int(noise.shape[0])
        rtc_frozen = min(self.action_horizon, max(0, int(spec.rtc_frozen)))

        if spec.method == "waypoint_only_ik":
            prep = self._prepare_targets(state_arr, spec, rtc_frozen)
            q_init = np.repeat(state_arr[None, :14], self.action_horizon, axis=0)
            if spec.rtc_reference_rad is not None and rtc_frozen > 0:
                q_init[:rtc_frozen] = np.asarray(spec.rtc_reference_rad, dtype=np.float64)[:rtc_frozen, :14]
            tp0 = time.perf_counter()
            actions = (
                self._apply_posthoc_fullconv(q_init, prep, n_iters=spec.posthoc_iters)
                if prep["mode"] != "none"
                else q_init
            )
            dgn_ms = (time.perf_counter() - tp0) * 1e3
            total_ms = (time.perf_counter() - t0) * 1e3
            return {
                "actions": actions.astype(np.float32),
                "total_infer_ms": round(total_ms, 2),
                "dgn_ms": round(dgn_ms, 3),
                "steered_steps": 0,
            }

        delta_off_np = self._delta_offset_np(state_arr)
        delta_off_t = torch.tensor(delta_off_np, dtype=torch.float32, device=self.device)[None, None, :]

        rtc_ref_t = None
        if spec.rtc_reference_rad is not None and rtc_frozen > 0:
            ref_m = np.zeros((self.action_horizon, self.total_action_dims), dtype=np.float32)
            ref_phys = np.asarray(spec.rtc_reference_rad, dtype=np.float64)[:, :14] - delta_off_np[None, :]
            ref_m[:, :14] = self.norm_bridge.normalize(ref_phys).astype(np.float32)
            rtc_ref_t = torch.from_numpy(ref_m).to(self.device)[None].expand(num_cand, -1, -1)

        inloop_active = spec.method in ("bkfs", "bkfs_t05", "last_1_step", "single_arm") and spec.mode != "none"
        if spec.method == "bkfs_t05":
            min_steer_step = num_steps // 2
        elif spec.method == "last_1_step":
            min_steer_step = num_steps - 1
        else:
            min_steer_step = 0

        prep = self._prepare_targets(state_arr, spec, rtc_frozen) if spec.method != "unsteered" else None

        dt = -1.0 / float(num_steps)
        dt_t = torch.tensor(dt, dtype=torch.float32, device=self.device)
        time_t = torch.tensor(1.0, dtype=torch.float32, device=self.device)
        x = noise.to(self.device)
        dgn_events: list[tuple[Any, Any]] = []
        cpu_dgn_ms = 0.0
        steered_steps = 0

        with torch.no_grad():
            for step_idx in range(num_steps):
                t_val = 1.0 + step_idx * dt
                v = denoise_fn(x, time_t.expand(num_cand))

                if inloop_active and prep is not None and step_idx >= min_steer_step:
                    if is_cuda:
                        es = torch.cuda.Event(enable_timing=True)
                        ee = torch.cuda.Event(enable_timing=True)
                        es.record()
                    else:
                        ts_cpu = time.perf_counter()

                    x0_hat = x - t_val * v
                    q0_rad = self.norm_bridge.unnormalize_torch(x0_hat) + delta_off_t
                    eta = flow_step_schedule(t_val, prep["step_gain"])
                    q0_st = self._apply_step(q0_rad, prep, eta)
                    x0_st = x0_hat.clone()
                    x0_st[:, :, :14] = self.norm_bridge.normalize_torch(q0_st - delta_off_t).to(x0_hat.dtype)
                    v = (x - x0_st) / max(t_val, 1e-3)
                    steered_steps += 1

                    if is_cuda:
                        ee.record()
                        dgn_events.append((es, ee))
                    else:
                        cpu_dgn_ms += (time.perf_counter() - ts_cpu) * 1e3

                x = x + dt * v
                if rtc_ref_t is not None and rtc_frozen > 0:
                    t_next = max(0.0, t_val + dt)
                    x = x.clone()
                    x[:, :rtc_frozen, :14] = (
                        t_next * noise[:, :rtc_frozen, :14].to(self.device)
                        + (1.0 - t_next) * rtc_ref_t[:, :rtc_frozen, :14]
                    )
                time_t = time_t + dt_t

            q_final = self.norm_bridge.unnormalize_torch(x) + delta_off_t  # [B, H, 14] absolute rad
            sel_idx = 0
            if num_cand > 1:
                acc = q_final[:, 2:, :13] - 2.0 * q_final[:, 1:-1, :13] + q_final[:, :-2, :13]
                smooth = (acc * acc).sum(dim=-1).mean(dim=-1)
                sel_idx = int(torch.argmin(smooth).item())

        if is_cuda:
            torch.cuda.synchronize(self.device)
            dgn_ms = float(sum(es.elapsed_time(ee) for es, ee in dgn_events))
        else:
            dgn_ms = cpu_dgn_ms

        actions = q_final[sel_idx].detach().cpu().numpy().astype(np.float64)

        if spec.method == "posthoc_fullconv" and prep is not None and prep["mode"] != "none":
            tp0 = time.perf_counter()
            actions = self._apply_posthoc_fullconv(actions, prep, n_iters=spec.posthoc_iters)
            dgn_ms = (time.perf_counter() - tp0) * 1e3

        total_ms = (time.perf_counter() - t0) * 1e3
        return {
            "actions": actions.astype(np.float32),
            "total_infer_ms": round(total_ms, 2),
            "dgn_ms": round(dgn_ms, 3),
            "steered_steps": steered_steps,
        }
