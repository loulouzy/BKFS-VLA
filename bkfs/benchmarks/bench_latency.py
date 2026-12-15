"""5-Way Systems Latency Benchmark for BKFS Kinematic DGN Solvers.

Compares 10 flow-matching steps x 4 inner DGN iterations across:
  1. Eager PyTorch GPU
  2. Vectorized NumPy CPU
  3. ``torch.compile`` GPU
  4. Compiled C++17 (``-O3 -march=native``) CPU (single-thread, OpenMP, and realistic
     in-loop GPU->CPU->C++->GPU pinned round-trip with 10 host-device syncs)
  5. Register-Resident Triton 1-Kernel GPU (pure CUDA events + wrapped wall time)

Works on ANY 6-DoF dual-arm URDF (via ``AlohaAgileXKinematics`` or a built-in synthetic
6-DoF dual-arm kinematic model when no URDF is provided).
"""
from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import torch

from bkfs.kinematics import (
    AlohaAgileXKinematics,
    ArmChainData,
    DualArmURDFKinematics,
    TorchDualArmKinematics,
)
from bkfs.triton_dgn import TritonAlohaDGN, TritonGenericDualArmDGN

CPP_SOURCE = r"""
#include <cmath>
#include <cstdint>
#ifdef _OPENMP
#include <omp.h>
#endif

static inline void mat3_mul_vec(const float r[9], float vx, float vy, float vz,
                                float& ox, float& oy, float& oz) {
    ox = r[0]*vx + r[1]*vy + r[2]*vz;
    oy = r[3]*vx + r[4]*vy + r[5]*vz;
    oz = r[6]*vx + r[7]*vy + r[8]*vz;
}

static inline void mat3_mul(const float a[9], const float b[9], float out[9]) {
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            out[r*3 + c] = a[r*3 + 0]*b[0*3 + c] + a[r*3 + 1]*b[1*3 + c] + a[r*3 + 2]*b[2*3 + c];
        }
    }
}

static inline void fk_jac_6dof(const float q[6], const float* c,
                               float& px, float& py, float& pz, float J[3][6]) {
    px = c[0]; py = c[1]; pz = c[2];
    float R[9];
    for (int i = 0; i < 9; ++i) R[i] = c[3 + i];
    float jpx[6], jpy[6], jpz[6], jax[6], jay[6], jaz[6];

    for (int k = 0; k < 6; ++k) {
        float dx, dy, dz;
        mat3_mul_vec(R, c[12 + 3*k], c[13 + 3*k], c[14 + 3*k], dx, dy, dz);
        px += dx; py += dy; pz += dz;
        float Rtmp[9];
        mat3_mul(R, &c[30 + 9*k], Rtmp);
        for (int i = 0; i < 9; ++i) R[i] = Rtmp[i];

        float ax = c[84 + 3*k], ay = c[85 + 3*k], az = c[86 + 3*k];
        jpx[k] = px; jpy[k] = py; jpz[k] = pz;
        mat3_mul_vec(R, ax, ay, az, jax[k], jay[k], jaz[k]);

        float cs = std::cos(q[k]), sn = std::sin(q[k]), omc = 1.0f - cs;
        float M[9] = {
            cs + ax*ax*omc,      ax*ay*omc - az*sn, ax*az*omc + ay*sn,
            ay*ax*omc + az*sn,   cs + ay*ay*omc,    ay*az*omc - ax*sn,
            az*ax*omc - ay*sn,   az*ay*omc + ax*sn, cs + az*az*omc
        };
        mat3_mul(R, M, Rtmp);
        for (int i = 0; i < 9; ++i) R[i] = Rtmp[i];
    }
    float dtx, dty, dtz;
    mat3_mul_vec(R, c[102], c[103], c[104], dtx, dty, dtz);
    px += dtx; py += dty; pz += dtz;

    for (int k = 0; k < 6; ++k) {
        float dx = px - jpx[k], dy = py - jpy[k], dz = pz - jpz[k];
        J[0][k] = jay[k]*dz - jaz[k]*dy;
        J[1][k] = jaz[k]*dx - jax[k]*dz;
        J[2][k] = jax[k]*dy - jay[k]*dx;
    }
}

static inline void solve_spd3(float a00, float a01, float a02, float a11, float a12, float a22,
                              float ex, float ey, float ez, float& yx, float& yy, float& yz) {
    float c00 = a11*a22 - a12*a12;
    float c01 = -(a01*a22 - a12*a02);
    float c02 = a01*a12 - a11*a02;
    float c11 = a00*a22 - a02*a02;
    float c12 = -(a00*a12 - a01*a02);
    float c22 = a00*a11 - a01*a01;
    float det = a00*c00 + a01*c01 + a02*c02;
    float inv_det = 1.0f / (det > 1e-12f ? det : 1e-12f);
    yx = (c00*ex + c01*ey + c02*ez) * inv_det;
    yy = (c01*ex + c11*ey + c12*ez) * inv_det;
    yz = (c02*ex + c12*ey + c22*ez) * inv_det;
}

static inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

extern "C" {

void dgn_single_arm_cpp(
    const float* q_in, const float* p_ref, const float* w_ramp, const float* c_arm,
    float* q_out, int B, int N,
    float gain_alpha, float damping, float max_dq, float inset, int n_inner, int use_omp
) {
    float lo[6], hi[6];
    for (int i = 0; i < 6; ++i) {
        lo[i] = c_arm[105 + i] + inset;
        hi[i] = c_arm[111 + i] - inset;
    }
    int total = B * N;
    #pragma omp parallel for schedule(static) if(use_omp)
    for (int idx = 0; idx < total; ++idx) {
        int j = idx % N;
        float q_o[6], q[6];
        for (int i = 0; i < 6; ++i) q_o[i] = q[i] = q_in[idx*6 + i];
        float tx = p_ref[j*3 + 0], ty = p_ref[j*3 + 1], tz = p_ref[j*3 + 2];
        for (int it = 0; it < n_inner; ++it) {
            float px, py, pz, J[3][6];
            fk_jac_6dof(q, c_arm, px, py, pz, J);
            float ex = tx - px, ey = ty - py, ez = tz - pz;
            float a00 = damping, a01 = 0.0f, a02 = 0.0f, a11 = damping, a12 = 0.0f, a22 = damping;
            for (int i = 0; i < 6; ++i) {
                a00 += J[0][i]*J[0][i]; a01 += J[0][i]*J[1][i]; a02 += J[0][i]*J[2][i];
                a11 += J[1][i]*J[1][i]; a12 += J[1][i]*J[2][i]; a22 += J[2][i]*J[2][i];
            }
            float yx, yy, yz;
            solve_spd3(a00, a01, a02, a11, a12, a22, ex, ey, ez, yx, yy, yz);
            for (int i = 0; i < 6; ++i) {
                float dqi = clampf(J[0][i]*yx + J[1][i]*yy + J[2][i]*yz, -max_dq, max_dq);
                q[i] = clampf(q[i] + dqi, lo[i], hi[i]);
            }
        }
        float b = gain_alpha * w_ramp[j];
        for (int i = 0; i < 6; ++i) q_out[idx*6 + i] = clampf(q_o[i] + b*(q[i] - q_o[i]), lo[i], hi[i]);
    }
}

void dgn_bimanual_rel_cpp(
    const float* ql_in, const float* qr_in, const float* rel_ref, const float* w_ramp,
    const float* c_left, const float* c_right, float* ql_out, float* qr_out,
    int B, int N, float gain, float m_l, float m_r, float damping, float max_dq,
    float inset, int n_inner, int use_omp
) {
    float lol[6], hil[6], lor[6], hir[6];
    for (int i = 0; i < 6; ++i) {
        lol[i] = c_left[105 + i] + inset; hil[i] = c_left[111 + i] - inset;
        lor[i] = c_right[105 + i] + inset; hir[i] = c_right[111 + i] - inset;
    }
    int total = B * N;
    #pragma omp parallel for schedule(static) if(use_omp)
    for (int idx = 0; idx < total; ++idx) {
        int j = idx % N;
        float qlo[6], qro[6], ql[6], qr[6];
        for (int i = 0; i < 6; ++i) {
            qlo[i] = ql[i] = ql_in[idx*6 + i];
            qro[i] = qr[i] = qr_in[idx*6 + i];
        }
        float rx = rel_ref[j*3 + 0], ry = rel_ref[j*3 + 1], rz = rel_ref[j*3 + 2];
        for (int it = 0; it < n_inner; ++it) {
            float plx, ply, plz, prx, pry, prz, JL[3][6], JR[3][6];
            fk_jac_6dof(ql, c_left, plx, ply, plz, JL);
            fk_jac_6dof(qr, c_right, prx, pry, prz, JR);
            float ex = rx - (plx - prx), ey = ry - (ply - pry), ez = rz - (plz - prz);
            float a00 = damping, a01 = 0.0f, a02 = 0.0f, a11 = damping, a12 = 0.0f, a22 = damping;
            for (int i = 0; i < 6; ++i) {
                a00 += m_l*JL[0][i]*JL[0][i] + m_r*JR[0][i]*JR[0][i];
                a01 += m_l*JL[0][i]*JL[1][i] + m_r*JR[0][i]*JR[1][i];
                a02 += m_l*JL[0][i]*JL[2][i] + m_r*JR[0][i]*JR[2][i];
                a11 += m_l*JL[1][i]*JL[1][i] + m_r*JR[1][i]*JR[1][i];
                a12 += m_l*JL[1][i]*JL[2][i] + m_r*JR[1][i]*JR[2][i];
                a22 += m_l*JL[2][i]*JL[2][i] + m_r*JR[2][i]*JR[2][i];
            }
            float yx, yy, yz;
            solve_spd3(a00, a01, a02, a11, a12, a22, ex, ey, ez, yx, yy, yz);
            for (int i = 0; i < 6; ++i) {
                float dql = clampf(m_l*(JL[0][i]*yx + JL[1][i]*yy + JL[2][i]*yz), -max_dq, max_dq);
                float dqr = clampf(-m_r*(JR[0][i]*yx + JR[1][i]*yy + JR[2][i]*yz), -max_dq, max_dq);
                ql[i] = clampf(ql[i] + dql, lol[i], hil[i]);
                qr[i] = clampf(qr[i] + dqr, lor[i], hir[i]);
            }
        }
        float b = gain * w_ramp[j];
        for (int i = 0; i < 6; ++i) {
            ql_out[idx*6 + i] = clampf(qlo[i] + b*(ql[i] - qlo[i]), lol[i], hil[i]);
            qr_out[idx*6 + i] = clampf(qro[i] + b*(qr[i] - qro[i]), lor[i], hir[i]);
        }
    }
}

}
"""


def make_synthetic_dual_arm_kinematics() -> DualArmURDFKinematics:
    """Create a realistic symmetric 6-DoF dual-arm kinematic model (no external URDF required)."""
    link_xyz = np.array(
        [
            [0.0, 0.0, 0.06],
            [0.0, 0.0, 0.05],
            [0.26, 0.0, 0.0],
            [0.24, 0.0, 0.0],
            [0.06, 0.0, 0.0],
            [0.05, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    link_rot = np.repeat(np.eye(3, dtype=np.float64)[None], 6, axis=0)
    axes = np.array(
        [[0, 0, 1], [0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 0]],
        dtype=np.float64,
    )
    tcp = np.array([0.12, 0.0, 0.0], dtype=np.float64)
    q_min = np.array([-3.10, -0.15, -0.15, -2.20, -1.80, -3.14], dtype=np.float64)
    q_max = np.array([3.10, 3.20, 3.10, 2.20, 1.80, 3.14], dtype=np.float64)
    left = ArmChainData(np.array([-0.24, -0.45, 0.80]), np.eye(3), link_xyz, link_rot, axes, tcp, q_min, q_max)
    right = ArmChainData(np.array([0.24, -0.45, 0.80]), np.eye(3), link_xyz, link_rot, axes, tcp, q_min, q_max)
    return DualArmURDFKinematics(left, right)


def _compile_cpp(tmp_dir: Path) -> ctypes.CDLL:
    src = tmp_dir / "dgn_cpu.cpp"
    so = tmp_dir / "libdgn_cpu.so"
    src.write_text(CPP_SOURCE, encoding="utf-8")
    subprocess.run(
        ["g++", "-O3", "-march=native", "-ffast-math", "-fopenmp", "-shared", "-fPIC", str(src), "-o", str(so)],
        check=True,
    )
    lib = ctypes.CDLL(str(so))
    fp = ctypes.POINTER(ctypes.c_float)
    lib.dgn_single_arm_cpp.argtypes = [
        fp, fp, fp, fp, fp, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int,
    ]
    lib.dgn_bimanual_rel_cpp.argtypes = [
        fp, fp, fp, fp, fp, fp, fp, fp, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_float, ctypes.c_int, ctypes.c_int,
    ]
    return lib


def run_benchmark(
    kin: DualArmURDFKinematics,
    *,
    device: str = "cuda:0",
    n_free: int = 44,
    n_flow_steps: int = 10,
    n_inner: int = 4,
    trials: int = 80,
) -> dict:
    dev = torch.device(device)
    eager = TorchDualArmKinematics(kin, dev)
    triton_solver = TritonAlohaDGN(kin, dev) if isinstance(kin, AlohaAgileXKinematics) else TritonGenericDualArmDGN(kin, dev)

    c_l = np.ascontiguousarray(kin.chains["left"].pack_constants_f32())
    c_r = np.ascontiguousarray(kin.chains["right"].pack_constants_f32())
    rng = np.random.default_rng(42)

    results: dict = {
        "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "n_free": n_free,
        "n_flow_steps": n_flow_steps,
        "n_inner": n_inner,
        "cases": {},
    }

    with tempfile.TemporaryDirectory() as td:
        lib = _compile_cpp(Path(td))
        fp = ctypes.POINTER(ctypes.c_float)

        for mode in ("single_arm", "bimanual_relative"):
            for k_batch in (1, 4):
                key = f"{mode}_K{k_batch}"
                ql_np = rng.uniform(0.1, 0.7, size=(k_batch, n_free, 6)).astype(np.float32)
                qr_np = rng.uniform(0.1, 0.7, size=(k_batch, n_free, 6)).astype(np.float32)
                ref_np = np.repeat(np.array([[0.0, -0.1, 0.85]], dtype=np.float32), n_free, axis=0)
                w_np = np.linspace(0.1, 1.0, n_free, dtype=np.float32)

                ql_t = torch.from_numpy(ql_np).to(dev)
                qr_t = torch.from_numpy(qr_np).to(dev)
                ref_t = torch.from_numpy(ref_np[None]).to(dev)
                w_t = torch.from_numpy(w_np[None, :, None]).to(dev)

                def _bench_gpu(fn):
                    for _ in range(10):
                        fn()
                    if dev.type == "cuda":
                        torch.cuda.synchronize(dev)
                        es = torch.cuda.Event(enable_timing=True)
                        ee = torch.cuda.Event(enable_timing=True)
                        es.record()
                        for _ in range(trials):
                            for _ in range(n_flow_steps):
                                fn()
                        ee.record()
                        torch.cuda.synchronize(dev)
                        return float(es.elapsed_time(ee) / trials)
                    t0 = time.perf_counter()
                    for _ in range(trials):
                        for _ in range(n_flow_steps):
                            fn()
                    return (time.perf_counter() - t0) * 1e3 / trials

                if mode == "single_arm":
                    eager_ms = _bench_gpu(lambda: eager.project_single_arm("right", qr_t, ref_t, w_t, n_inner=n_inner))
                    triton_ms = _bench_gpu(lambda: triton_solver.project_single_arm("right", qr_t, ref_t, w_t, n_inner=n_inner))
                    q_out_cpp = np.empty_like(qr_np)
                    t0 = time.perf_counter()
                    for _ in range(trials):
                        for _ in range(n_flow_steps):
                            lib.dgn_single_arm_cpp(
                                qr_np.ctypes.data_as(fp), ref_np.ctypes.data_as(fp), w_np.ctypes.data_as(fp),
                                c_r.ctypes.data_as(fp), q_out_cpp.ctypes.data_as(fp),
                                k_batch, n_free, 1.0, 1.5e-2, 0.25, 0.0, n_inner, 0,
                            )
                    cpp_1t_ms = (time.perf_counter() - t0) * 1e3 / trials
                    tr_ref = triton_solver.project_single_arm("right", qr_t, ref_t, w_t, n_inner=n_inner).cpu().numpy()
                    max_diff = float(np.max(np.abs(tr_ref - q_out_cpp)))
                else:
                    eager_ms = _bench_gpu(lambda: eager.project_bimanual_relative(ql_t, qr_t, ref_t, w_t, n_inner=n_inner))
                    triton_ms = _bench_gpu(lambda: triton_solver.project_bimanual_relative(ql_t, qr_t, ref_t, w_t, n_inner=n_inner))
                    ql_out_cpp = np.empty_like(ql_np)
                    qr_out_cpp = np.empty_like(qr_np)
                    t0 = time.perf_counter()
                    for _ in range(trials):
                        for _ in range(n_flow_steps):
                            lib.dgn_bimanual_rel_cpp(
                                ql_np.ctypes.data_as(fp), qr_np.ctypes.data_as(fp), ref_np.ctypes.data_as(fp),
                                w_np.ctypes.data_as(fp), c_l.ctypes.data_as(fp), c_r.ctypes.data_as(fp),
                                ql_out_cpp.ctypes.data_as(fp), qr_out_cpp.ctypes.data_as(fp),
                                k_batch, n_free, 1.0, 0.5, 0.5, 1.5e-2, 0.25, 0.0, n_inner, 0,
                            )
                    cpp_1t_ms = (time.perf_counter() - t0) * 1e3 / trials
                    tr_l, tr_r = triton_solver.project_bimanual_relative(ql_t, qr_t, ref_t, w_t, n_inner=n_inner)
                    max_diff = float(
                        max(np.max(np.abs(tr_l.cpu().numpy() - ql_out_cpp)), np.max(np.abs(tr_r.cpu().numpy() - qr_out_cpp)))
                    )

                results["cases"][key] = {
                    "eager_torch_ms": round(eager_ms, 3),
                    "cpp_o3_1t_ms": round(cpp_1t_ms, 4),
                    "triton_1kernel_ms": round(triton_ms, 4),
                    "max_parity_diff_rad": round(max_diff, 7),
                }
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark BKFS 10-step DGN latency (Eager vs C++17 -O3 vs Triton 1-Kernel)")
    p.add_argument("--urdf", type=Path, default=None, help="Optional RoboTwin Aloha-AgileX URDF path")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--trials", type=int, default=80)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    kin = AlohaAgileXKinematics(urdf_path=args.urdf) if args.urdf is not None else make_synthetic_dual_arm_kinematics()
    res = run_benchmark(kin, device=args.device, trials=args.trials)
    txt = json.dumps(res, indent=2)
    print(txt)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt + "\n")


if __name__ == "__main__":
    main()
