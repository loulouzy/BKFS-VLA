# BKFS-VLA: Bimanual Kinematic Flow Steering

[简体中文](README.md) | **English** | [Interactive 3D Demo (EN)](demo/index.html) | [中文 3D 演示](demo/index_zh.html)

**BKFS-VLA** is a zero-backpropagation, sub-millisecond inference-time kinematic guidance framework for **frozen 14-DoF joint-space flow-matching Vision-Language-Action (VLA)** models (such as OpenPI $\pi_{0.5}$, supporting both absolute-joint and delta-joint checkpoints).

Instead of overwriting denoised trajectories with post-hoc inverse kinematics (IK) or backpropagating through a 300M-parameter action expert, BKFS projects the Tweedie clean-action estimate inside the rectified-flow Euler denoising loop ($t \le 0.5$) using **analytical URDF forward kinematics**, **closed-form $3\times 3$ SPD Damped Gauss–Newton (DGN)**, **12-DoF mobility-weighted bimanual relative coordination**, and a **register-resident single-kernel Triton GPU solver**—letting remaining flow steps co-adapt unconstrained dimensions such as gripper timing and wrist orientation.

![BKFS Method Overview](docs/assets/method_overview.png)

---

## Key Highlights

- **Zero Retraining & Zero Backprop:** Operates strictly inside the 10-step Euler denoising loop of any frozen joint-space flow-matching VLA (`72.1 ms` & `28.3 MiB` vs. `184–301 ms` & `916 MiB` for action-expert backprop guidance, while achieving **68.3% vs. 21.7–30.0%** OOD-60 success under the exact same energy).
- **Physical 14-DoF Quanta X1 Validation ($N=26$/Method, Transparent + Unseen Steel Cups):** Using 100% live head RGB-D perception (zero external MoCap/GT), BKFS lifts end-to-end grasp-and-pour success from **7.7% (2/26)** unsteered and **57.7% (15/26)** post-hoc IK to **100.0% (26/26)**—**13/13** transparent ice cup (9/9 static + 4/4 mid-reach dynamic pushes) and **13/13** unseen reflective stainless-steel cup ($p = 9.8 \times 10^{-4}$ vs. post-hoc IK, $p = 1.2 \times 10^{-7}$ vs. unsteered) at **0.81 ms** median Triton DGN overhead.
- **Locked-Protocol MuJoCo Confirmatory, 3-Seed Diverse & Causal Controls:** Fresh-seed confirmatory OOD ($N=260$) reaches **78.8%** pour / **71.2%** full bimanual skill ($p_{\text{Holm}} \le 2.3 \times 10^{-8}$ vs. post-hoc `64.2%` & last-1 `63.5%`; scripted FSM scores **0.0%** on bimanual twist skill). On 3-seed spatially diverse policies ($\pm 8$ cm, $N=675$), BKFS lifts OOD-60 to **92.2%** vs. `81.7%` post-hoc ($p_{\text{Holm}} = 6.6 \times 10^{-5}$) while cutting cup knockover from **31.7% → 7.2%**.
- **2,050 Matched Closed-Loop RoboTwin 2.0 Rollouts (2 Independent $\pi_{0.5}$ Checkpoints):** Verified across **6 distinct dual-arm tasks** on both the public **50-task delta-joint checkpoint [`ShijieSKY/pi05-robotwin`](https://huggingface.co/ShijieSKY/pi05-robotwin)** (`43.5% → 60.5%`, 1,000 rollouts, $p_{\text{Holm}} \le 0.014$ vs. all baselines) and a **10-task absolute-joint checkpoint** (1,050 rollouts, where sensor-only **`bkfs_t05` Live RGB-D** with zero `get_pose()` reaches **55.3%**, $p = 0.020$ vs. oracle post-hoc IK `45.3%`).
- **Sub-Millisecond Triton 1-Kernel GPU Solver + Exact RTC Continuity:** Fuses URDF FK, geometric Jacobian, $3\times 3$ SPD cofactor solve, trust-region clamping, and joint limits into one register-resident kernel (`+0.78–1.02 ms/chunk` in-loop, **1.65×–9.85×** faster than C++17 `-O3` in-loop; `0.14–0.25 ms` pure CUDA; `0.0000 rad` RTC seam error; `< 1.3e-6 rad` parity on real Aloha-AgileX URDF).

---

## Verified Benchmark Results

### 0. Physical 14-DoF Quanta X1 Real-Robot Validation (`N=26`/Method, Live RGB-D)

Evaluated on a physical 14-DoF Quanta X1 manipulator running a **frozen $\pi_{0.5}$ bartending policy** across a **32.5 × 21.5 cm wooden tray** covering **9 static spatial grid positions** (radial offsets up to **17.0 cm** from nominal center P5) plus **4 dynamic mid-reach corner pushes**, repeated on both a **transparent plastic ice cup ($N=13$)** and an **unseen reflective stainless-steel cup ($N=13$)** ($N=26$ paired trials/method, 78 physical rollouts total; curated summary in [`results/real_robot_quanta_x1_n26.json`](results/real_robot_quanta_x1_n26.json)), using **100% live head RGB-D perception** (`LingBot-Depth v0.5`, ~4 Hz async tracking, zero external MoCap/GT):

![Quanta X1 Real-Robot N=26 Protocol, 4 Extreme Corners, Dynamic Push & Unseen Steel Cup](docs/assets/real_robot/real_n26_teaser.jpg)

| Method (Frozen Physical $\pi_{0.5}$) | Transparent Cup ($N=13$: Static / Dynamic) | Unseen Steel Cup ($N=13$) | **Pooled Grasp & Pour ($N=26$) [95% CI]** | Live Triton DGN (med / p95) | End-to-End Chunk |
|---|---:|---:|---:|---:|---:|
| Unsteered Frozen $\pi_{0.5}$ | 1/13 *(1/9, 0/4)* | 1/13 *(7.7%)* | 7.7% (2/26) [2.1, 24.1] | 0.00 / 0.00 ms | ~118 ms |
| Post-Hoc Full-Conv ($N=20$, Triton) | 8/13 *(8/9, 0/4)* | 7/13 *(53.8%)* | 57.7% (15/26) [38.9, 74.5] | **0.32 / 0.46 ms** | 121.7 ms |
| **BKFS (`bkfs_t05`, $t \le 0.5$, Triton)** | **13/13 *(9/9, 4/4)*** | **13/13 *(100%)*** | **100.0% (26/26) [87.1, 100.0]** | 0.81 / 1.06 ms | **118.5 ms** |

> Paired exact McNemar across $N=26$: **BKFS vs. Post-Hoc IK $p = 9.8 \times 10^{-4}$ (11W/0L)** (Glass $p=0.0625$, 5W/0L; Unseen Steel $p=0.031$, 6W/0L); **BKFS vs. Unsteered $p = 1.2 \times 10^{-7}$ (24W/0L)**. Executed 30 Hz joint acceleration energy is $0.00003\text{ rad}^2$ across 620 live chunks. Post-Hoc IK uses the identical Triton GPU solver (`0.32 ms`) yet fails all 4 dynamic mid-reach pushes (`0/4`) and near-right corners—proving that in-loop denoiser co-adaptation, not solver speed, drives BKFS's robustness.

- **Live 4-Corner Grasp Preview (2×2 extreme corners, 12.6–17.0 cm OOD shifts, transparent ice-filled cup):**

![Real-Robot BKFS 4-Corner Grasp Preview](docs/assets/real_robot/real_bkfs_grasp_2x2_corners.gif)

- **Dynamic Mid-Reach Cup Slide Recovery (~12 cm slide during approach, live RGB-D re-tracking → autonomous grasp & pour; 4/4 vs. 0/4 Post-Hoc IK):**

![Real-Robot BKFS Dynamic Cup Push Recovery](docs/assets/real_robot/real_bkfs_dynamic_push.gif)

- **Zero-Shot Cross-Material Transfer to Unseen Reflective Stainless-Steel Cup (13/13 vs. 7/13 Post-Hoc IK & 1/13 Unsteered):**

![Real-Robot BKFS Unseen Stainless Steel Cup](docs/assets/real_robot/real_steel_cup_panel.png)

- **All 9 Tray Positions Synchronized Video & Individual Clips:**
  - Watch all 9 positions simultaneously: [`real_bkfs_grasp_3x3_grid.mp4`](docs/assets/real_robot/real_bkfs_grasp_3x3_grid.mp4) (1.5× speed, 1.6 MB) · [Calibrated 9-Point Tray Protocol](docs/assets/real_robot/tray_9grid_protocol.jpg) · [Dynamic Push 4-Frame Strip](docs/assets/real_robot/real_dynamic_push_strip.png)
  - Individual 1× real-time grasp clips:
    - [Dynamic Mid-Reach Push `(~12 cm)`](docs/assets/real_robot/clips/grasp_dynamic_push.mp4) ·
      [Far-Left corner `(+9.3, +12.3 cm)`](docs/assets/real_robot/clips/grasp_far_left_15cm.mp4) ·
      [Far-Center edge `(+10.9, -0.4 cm)`](docs/assets/real_robot/clips/grasp_far_center_11cm.mp4) ·
      [Far-Right corner `(+9.4, -14.2 cm)`](docs/assets/real_robot/clips/grasp_far_right_17cm.mp4) ·
      [Near-Left corner `(-8.0, +9.8 cm)`](docs/assets/real_robot/clips/grasp_near_left_13cm.mp4) ·
      [Near-Right corner `(-0.3, -14.7 cm)`](docs/assets/real_robot/clips/grasp_near_right_15cm.mp4)

![Real-Robot BKFS 3x3 Tray Grasp Keyframes](docs/assets/real_robot/real_bkfs_grasp_3x3_keyframes.png)

---

### 1. Public One-Command Reproducible Dual-Arm Benchmark (`ShijieSKY/pi05-robotwin`, 1,000 Rollouts)

Evaluated on the **publicly downloadable 50-task delta-joint OpenPI $\pi_{0.5}$ checkpoint** ([`ShijieSKY/pi05-robotwin`](https://huggingface.co/ShijieSKY/pi05-robotwin), `checkpoints/59999`, trained on `demo_clean`) under OOD `demo_randomized` across **4 simultaneous dual-arm tasks × 50 matched verified feasible seeds × 5 methods = 1,000 rollouts** (per-episode outcomes in [`results/robotwin_shijiesky_50ep_demo_randomized.json`](results/robotwin_shijiesky_50ep_demo_randomized.json)):

![RoboTwin 2.0 Dual-Checkpoint 2,050-Rollout Benchmark](docs/assets/robotwin_dualckpt.png)

| Method (Frozen Public `ShijieSKY/pi05-robotwin`) | `lift_pot` *(12-DoF)* | `scan_object` *(12-DoF)* | `place_cans_plasticbox` | `place_burger_fries` | **Mean SR [95% Wilson CI]** | vs. `bkfs_t05` $p_{\text{Holm}}$ (W/L) | vs. `bkfs` $p_{\text{Holm}}$ (W/L) | Jerk ($\downarrow$) | Live DGN (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unsteered Frozen $\pi_{0.5}$ | 10.0% | 12.0% | 68.0% | 84.0% | 43.5% [36.8, 50.4] | $4.9\times 10^{-5}$ (49/15) | $4.9\times 10^{-5}$ (49/15) | **0.00028** | **0.00** |
| Single-Arm Steering (Ablation) | 4.0% | 30.0% | 50.0% | 88.0% | 43.0% [36.3, 49.9] | $2.3\times 10^{-5}$ (48/13) | $3.3\times 10^{-5}$ (49/14) | 0.00349 | 1.39 |
| Post-Hoc Full-Conv ($N=20$) | 12.0% | 32.0% | 76.0% | 90.0% | 52.5% [45.6, 59.3] | **0.014** (27/11) | **0.011** (26/10) | 0.00661 | 7.88 |
| **BKFS Full 10-Step (Triton 1-Kernel)** | **22.0%** | 44.0% | **88.0%** | 88.0% | **60.5% [53.6, 67.0]** | — | — | 0.00459 | 2.17 |
| **BKFS Mid-Late (`bkfs_t05`, $t \le 0.5$)** | 12.0% | **50.0%** | **88.0%** | **92.0%** | **60.5% [53.6, 67.0]** | — | — | 0.00461 | **1.11** |

- **Statistically significant over every baseline after Holm–Bonferroni correction ($n=200$ paired episodes):** Both `bkfs` and `bkfs_t05` reach **60.5%** (+17.0 pp vs. unsteered, $p_{\text{Holm}}=4.9\times 10^{-5}$; +17.5 pp vs. single-arm ablation, $p_{\text{Holm}}\le 3.3\times 10^{-5}$; +8.0 pp vs. post-hoc IK, $p_{\text{Holm}}=0.011 / 0.014$) while cutting jerk by **30%** and cutting live DGN overhead by **7.1×** (`1.11 ms` vs. `7.88 ms`).

---

### 2. Absolute-Joint $\pi_{0.5}$ & Sensor-Only Live RGB-D Benchmark (`demo_randomized`, 1,050 Rollouts)

Evaluated on matched verified feasible seeds (`50 episodes × 3 dual-arm tasks × 7 VLA settings = 1,050 rollouts`) using a frozen 10-task absolute-joint OpenPI $\pi_{0.5}$ checkpoint trained strictly on `demo_clean` (curated per-episode outcomes in [`results/robotwin_50ep_demo_randomized.json`](results/robotwin_50ep_demo_randomized.json)):

| Method (Frozen Absolute-Joint $\pi_{0.5}$) | Perception | `lift_pot` | `handover_block` | `stack_blocks_two` | **Mean SR [95% Wilson CI]** | vs. Unsteered $p_{\text{raw}}$ (W/L) | Jerk ($\downarrow$) | Live DGN (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Unsteered Frozen VLA | `none` | 38.0% | 20.0% | 42.0% | 33.3% [26.3, 41.2] | — | **0.00106** | **0.00** |
| Post-Hoc Full-Conv ($N=20$) | `oracle` | 46.0% | 24.0% | **66.0%** | 45.3% [37.6, 53.3] | 0.013 (33/15) | 0.01267 | 4.12 |
| Single-Arm Steering (Ablation) | `oracle` | 40.0% | 50.0% | 46.0% | 45.3% [37.6, 53.3] | 0.0079 (27/9) | 0.00686 | 1.19 |
| BKFS Full-10 (`bkfs_rgbd`, Zero `get_pose`) | `rgbd` | 40.0% | 46.0% | 62.0% | 49.3% [41.4, 57.3] | $9.4\times 10^{-4}$ (37/13) | 0.00891 | 1.96 |
| BKFS Mid-Late (`bkfs_t05`, $t \le 0.5$) | `oracle` | **56.0%** | 46.0% | 56.0% | 52.7% [44.7, 60.5] | $2.0\times 10^{-4}$ (44/15) | 0.00892 | **0.97** |
| BKFS Full 10-Step (Triton 1-Kernel) | `oracle` | 50.0% | 50.0% | 62.0% | 54.0% [46.0, 61.8] | $2.2\times 10^{-5}$ (42/11) | 0.00907 | 1.83 |
| **BKFS Mid-Late (`bkfs_t05_rgbd`, Zero `get_pose`)** | **`rgbd`** | 50.0% | **52.0%** | 64.0% | **55.3% [47.3, 63.1]** | **$1.3\times 10^{-5}$** (45/12) | 0.00903 | 1.04 |

- **Sensor-only head RGB-D (`bkfs_t05_rgbd`) beats oracle Post-Hoc IK with statistical significance:** With zero simulator `get_pose()` calls (`--perception rgbd`), `bkfs_t05` reaches **55.3%** (+22.0 pp vs. unsteered, $p = 1.3\times 10^{-5}$; **+10.0 pp vs. oracle Post-Hoc IK `45.3%`, $p = 0.020$, 26W/11L**; statistically indistinguishable from oracle full-10 `54.0%`, $p = 0.856$) at **`1.04 ms`** live DGN overhead.

---

### 3. Quanta X1 MuJoCo Confirmatory, 3-Seed Diverse & Mechanistic Controls

All MuJoCo experiments use exact manufacturer Quanta X1 URDF/meshes (`0.0000 mm` FK parity, elliptic-cone contact). Full per-episode JSONs are archived in [`results/mujoco_confirmatory_ood_260ep.json`](results/mujoco_confirmatory_ood_260ep.json), [`results/mujoco_diverse_3seed_675ep.json`](results/mujoco_diverse_3seed_675ep.json), and [`results/mujoco_mechanism_controls.json`](results/mujoco_mechanism_controls.json):

![MuJoCo Comprehensive Confirmatory, 3-Seed Diverse & Causal Feedback Results](docs/assets/mujoco_comprehensive.png)

| Study & Method | Sub-Tier Breakdown | **Primary SR [95% CI]** | Cup Knockover ($\downarrow$) | Notes / Significance |
|---|---|---:|---:|---|
| **(A) Held-Out Fresh-Seed Confirmatory ($N=260$: 150 L2 + 110 L4)** | | | | |
| Post-Hoc Full-Conv ($N=20$) | L2 `70.0%` · L4 `56.4%` | 64.2% [58.2, 69.8] | 30.4% | Full bimanual skill (+twist): `56.5%` |
| Last-1 Step ($t=0.1$) | L2 `67.3%` · L4 `58.2%` | 63.5% [57.5, 69.1] | 31.2% | Full bimanual skill (+twist): `55.4%` |
| **BKFS (`bkfs_t05`, $t \le 0.5$)** | **L2 `83.3%` · L4 `72.7%`** | **78.8% [73.5, 83.4]** | **18.1%** | **Full bimanual skill `71.2%`** ($p_{\text{Holm}} \le 2.3\times 10^{-8}$) |
| *Scripted FSM + Oracle IK (GT)* | *L2 `100.0%` · L4 `94.5%`* | *97.7% [95.1, 98.9]* | — | *Full bimanual skill (+twist): **0.0% (0/260)*** |
| **(B) 3-Seed Spatially Diverse Policy ($\pm 8$ cm Demos, $N=675$)** | | | | |
| Unsteered Frozen VLA | ID `86.7%` · L2 `41.1%` · L4 `53.3%` | 47.2±3.5% *(OOD-60)* | 31.7% | Mean±SD across seeds 42 / 101 / 202 |
| Post-Hoc Full-Conv ($N=20$) | ID `100%` · L2 `91.1%` · L4 `72.2%` | 81.7±5.0% *(OOD-60)* | 13.3% | $p_{\text{Holm}} = 6.6\times 10^{-5}$ vs. BKFS |
| **BKFS (`bkfs_t05`, $t \le 0.5$)** | **ID `100%` · L2 `97.8%` · L4 `86.7%`** | **92.2±1.9% *(OOD-60)*** | **7.2%** | Improves even spatially diverse policies |
| **(C) 5-Tier Single-Spot Suite incl. Live RGB-D ($N=115$)** | | | | |
| Unsteered / Single-Arm / Post-Hoc | — | `24.3%` / `61.7%` / `63.5%` | `20.9%` / `18.3%` / `26.1%` | — |
| **BKFS Live RGB-D (`t<=0.5`) / Oracle** | L2 `63.3/76.7%` · L4 `56.7/60.0%` | **65.2% / 71.3%** | `22.6%` / `19.1%` | Live RGB-D matches/exceeds oracle post-hoc |

#### Zero-Backprop BKFS vs. Action-Expert Backprop & Causal Blocked-Feedback Control

![Zero-Backprop vs Action-Expert Backprop Cost, Paired OOD-60 SR & Same-Basis In-Loop Overhead](docs/assets/mechanism_and_backprop.png)

| Mechanism Control (RTX 4090) | 10-Step Time ($K=1$) | Extra VRAM ($K=4$) | Paired OOD SR [95% CI] | Key Takeaway |
|---|---:|---:|---:|---|
| Unsteered VLA (`OOD-60`) | 71.2 ms | 28.2 MiB | 3.3% [0.9, 11.4] | $p = 1.8\times 10^{-12}$ vs. BKFS |
| Action-Expert Backprop ($t \le 0.5$, 5 grad) | 184.4 ms | 915.9 MiB | 21.7% [13.1, 33.6] | 2.6× slower, +888 MiB activation VRAM |
| Action-Expert Backprop (Full-10, 10 grad) | 301.1 ms | 915.9 MiB | 30.0% [19.9, 42.5] | 4.2× slower, +888 MiB activation VRAM |
| Post-Hoc Full-Conv ($N=20$) | 77.9 ms | 28.2 MiB | 58.3% [45.7, 69.9] | Zero denoiser feedback |
| **BKFS ($t \le 0.5$, Zero-Backprop)** | **72.1 ms** | **28.3 MiB** | **68.3% [55.8, 78.7]** | Same kinematic energy, zero grad through $v_\theta$ |
| *Causal Blocked-Feedback (`OOD-90`)* | Post-Hoc `53.3%` | Last-1 `52.2%` | Blocked `60.0%` → **Full `63.3%`** | Cross-dim gripper/wrist adaptation adds **+6.7 pp** on L4 dynamic |

---

### 4. Same-Basis In-Loop & 5-Way Isolated Latency (RTX 4090)

Sources: [`results/inloop_cpp_vs_triton_rtx4090.json`](results/inloop_cpp_vs_triton_rtx4090.json), [`results/latency_rtx4090.json`](results/latency_rtx4090.json), and [`results/aloha_urdf_latency_rtx4090.json`](results/aloha_urdf_latency_rtx4090.json):

| Mode & Batch ($N_{\text{free}}=44$) | Isolated C++17 vs. **Triton 1-Kernel** | In-Loop $\Delta$, $t \le 0.5$: C++17 vs. **Triton (Speedup)** | In-Loop $\Delta$, Full-10: C++17 vs. **Triton (Speedup)** |
|---|---:|---:|---:|
| Pre-Grasp ($K=1$) | 0.390 vs. **0.148 ms (2.63×)** | +1.33 vs. **+0.78 ms (1.70×)** | +2.19 vs. **+1.81 ms (1.21×)** |
| Pouring 12-DoF ($K=1$) | 0.691 vs. **0.243 ms (2.84×)** | +1.68 vs. **+1.02 ms (1.65×)** | +3.09 vs. **+2.20 ms (1.41×)** |
| Pre-Grasp ($K=4$) | 0.873 vs. **0.145 ms (6.03×)** | +1.42 vs. **+0.14 ms (9.85×)** | +4.16 vs. **+1.31 ms (3.18×)** |
| Pouring 12-DoF ($K=4$) | 1.542 vs. **0.244 ms (6.32×)** | +2.76 vs. **+0.85 ms (3.26×)** | +4.90 vs. **+1.52 ms (3.22×)** |

![5-Way DGN Latency Benchmark](docs/assets/latency_5way.png)

On the real RoboTwin 2.0 `aloha-agilex` (`arx5_description_isaac.urdf`) kinematics, `TritonGenericDualArmDGN` matches the specialized `TritonAlohaDGN` kernel within **`8.64e-7 rad`** (single-arm) and **`1.27e-6 rad`** (12-DoF bimanual relative), running in **`0.309–0.456 ms`** vs. `54.8–93.2 ms` for eager PyTorch GPU.

---

## Repository Structure

```text
BKFS-VLA/
├── bkfs/
│   ├── kinematics.py            # Generic DualArmURDFKinematics (NumPy + PyTorch) & AlohaAgileXKinematics
│   ├── triton_dgn.py            # Register-resident single-kernel Triton DGN (Generic 6-DoF & ARX5/Aloha)
│   ├── steering.py              # QuantileNormBridge, SteerSpec, BKFSSteeringEngine, openpi_model_denoiser
│   ├── stats.py                 # Wilson 95% CI, exact paired McNemar test, Holm-Bonferroni correction
│   ├── perception/
│   │   ├── dual_mode.py         # Dual-mode LingBot-Depth + YOLO26s-seg 3D localizer & auto geometric fallback
│   │   └── lingbot_yolo_worker.py # Persistent GPU worker co-locating LingBot-Depth v0.5 & YOLO26s-seg
│   └── benchmarks/
│       ├── bench_latency.py     # 5-way latency benchmark (Eager / NumPy / C++17 -O3 / Triton 1-Kernel)
│       └── robotwin/
│           ├── rgbd_detector.py # Sensor-only tabletop RGB-D object localizer (zero get_pose calls)
│           ├── server.py        # Multi-client PyTorch + Triton BKFS server for OpenPI pi0.5
│           ├── eval_client.py   # Resumable 18-task RoboTwin 2.0 evaluation client (oracle & rgbd)
│           └── run_suite.py     # Multi-task runner, aggregator, statistical tests & plotting
├── demo/
│   ├── index.html               # Standalone interactive 3D BKFS visual explainer (English, Three.js)
│   └── index_zh.html            # Standalone interactive 3D BKFS visual explainer (中文版, Three.js)
├── results/                     # Curated Real-Robot N=26, MuJoCo (N=260/675/90/60), RoboTwin (2,050) & Latency JSONs
├── docs/assets/                 # Publication-quality method, real-robot, perception & benchmark figures
└── tests/                       # Pure-CPU unit tests (kinematics, steering, RTC seam, RGB-D, stats)
```

---

## Quickstart

### 1. Installation & Unit Tests

```bash
git clone https://github.com/loulouzy/BKFS-VLA.git
cd BKFS-VLA

# Core CPU package (NumPy + SciPy)
pip install -e .

# With PyTorch + Triton GPU kernels + dev tests
pip install -e ".[triton,dev]"

# Pure-CPU unit test suite (no GPU or simulator required)
CUDA_VISIBLE_DEVICES="" pytest
```

### 2. Minimal Python API (Any Dual-Arm 6-DoF URDF)

```python
import numpy as np
import torch
from bkfs import DualArmURDFKinematics, QuantileNormBridge, BKFSSteeringEngine, SteerSpec
from bkfs.triton_dgn import TritonGenericDualArmDGN

# 1. Parse any 6-DoF dual-arm URDF
kin = DualArmURDFKinematics.from_urdf(
    "path/to/dual_arm.urdf",
    left_base_joints=("left_base_joint",),
    right_base_joints=("right_base_joint",),
    left_joint_names=tuple(f"left_joint{i}" for i in range(1, 7)),
    right_joint_names=tuple(f"right_joint{i}" for i in range(1, 7)),
    tcp_offset=(0.12, 0.0, 0.0),
)

# 2. Attach Triton 1-Kernel solver + checkpoint quantile normalization bridge
device = "cuda:0" if torch.cuda.is_available() else "cpu"
solver = TritonGenericDualArmDGN(kin, device=device)
bridge = QuantileNormBridge.from_checkpoint("path/to/openpi_pi05_ckpt")
engine = BKFSSteeringEngine(
    kin, bridge, solver=solver, device=device,
    delta_joint_actions=True,  # set False for absolute-joint checkpoints
)

# 3. Steer inside the 10-step rectified-flow loop (recommended mid-late window: bkfs_t05)
spec = SteerSpec(
    method="bkfs_t05",
    mode="dual_and_rel",
    left_target_m=(0.05, -0.10, 0.88),
    right_target_m=(0.25, -0.10, 0.88),
    rel_target_m=(-0.20, 0.00, 0.00),
    rtc_frozen=3,
    rtc_reference_rad=prev_chunk_tail,  # exact 0.0000 rad seam continuity
)
result = engine.denoise_and_steer(denoise_fn, state_now, spec, noise=noise, num_steps=10)
actions = result["actions"]  # [50, 14] absolute physical joint targets (rad)
```

### 3. Reproducing Table 1 with Public `ShijieSKY/pi05-robotwin`

#### Step A: Download & Convert the Public HuggingFace Checkpoint (One-Time, CPU)

```bash
export OPENPI_ROOT=/path/to/openpi
export ROBOTWIN_ROOT=/path/to/RoboTwin

# 1. Download public 50-task RoboTwin pi0.5 checkpoint (step 59,999)
hf download ShijieSKY/pi05-robotwin \
  --include "checkpoints/59999/*" \
  --local-dir ./checkpoints/shijiesky_pi05_robotwin_jax

# 2. Convert OpenPI JAX checkpoint to PyTorch safetensors on CPU
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu \
PYTHONPATH="$OPENPI_ROOT/src:$OPENPI_ROOT/packages/openpi-client/src" \
python "$OPENPI_ROOT/examples/convert_jax_model_to_pytorch.py" \
  --checkpoint_dir ./checkpoints/shijiesky_pi05_robotwin_jax/checkpoints/59999 \
  --config_name pi05_aloha_sim \
  --output_path ./checkpoints/shijiesky_pi05_robotwin_59999_pt

# Copy norm_stats assets alongside converted PyTorch weights
cp -r ./checkpoints/shijiesky_pi05_robotwin_jax/checkpoints/59999/assets \
      ./checkpoints/shijiesky_pi05_robotwin_59999_pt/
```

#### Step B: Launch the BKFS Policy Server (`--delta-actions --no-center-crop`)

Generate a shared key once per session. Keep the server on localhost and run step C in the same shell so the client inherits the key. If you use separate terminals, supply the same `BKFS_ROBOTWIN_AUTHKEY` to both. Keep the value out of source control and logs.

```bash
export BKFS_ROBOTWIN_AUTHKEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"
python -m bkfs.benchmarks.robotwin.server \
  --checkpoint ./checkpoints/shijiesky_pi05_robotwin_59999_pt \
  --robotwin-root "$ROBOTWIN_ROOT" \
  --openpi-root "$OPENPI_ROOT" \
  --delta-actions \
  --no-center-crop \
  --port 9871 \
  --ready /tmp/bkfs_server_ready.json &
```

#### Step C: Run the 4-Task Pure Dual-Arm Suite (1,000 Matched Rollouts)

Wait for the server to print `READY` before starting the client.

```bash
python -m bkfs.benchmarks.robotwin.run_suite \
  --simroot "$ROBOTWIN_ROOT" \
  --tasks lift_pot,scan_object,place_cans_plasticbox,place_burger_fries \
  --methods unsteered,single_arm,posthoc_fullconv,bkfs,bkfs_t05 \
  --setting demo_randomized \
  --perception oracle \
  --episodes 50 \
  --port 9871 \
  --out-dir outputs/robotwin_shijiesky_50ep \
  --plot-out outputs/robotwin_shijiesky_50ep/summary.png
```

> Pass `--perception rgbd` for sensor-only head RGB-D localization (`lift_pot`, `handover_block`, `stack_blocks_two`, `grab_roller`, `click_bell`) with zero simulator `get_pose()` calls.

### 4. Dual-Mode Real-World Perception Module: `LingBot-Depth` + Zero-Shot `YOLO26s-seg` (`bkfs.perception`)

BKFS is perception-agnostic and only requires metric 3D target coordinates `(x, y, z)` in the robot base frame. On real RGB-D cameras (e.g., RealSense / Orbbec DaBai), raw stereo depth maps suffer from severe holes on **transparent plastic/glass cups** (52.4% holes in our lab benchmark) and **reflective stainless-steel surfaces**.

We provide a ready-to-use dual-mode perception module in [`bkfs/perception/`](bkfs/perception/) supporting instant switching between **`mode="lingbot_yolo26"`** (semantic mask fusion + automatic geometric fallback) and **`mode="lingbot"`** (pure 3D geometric cylinder clustering):

1. **Metric Depth Completion (`LingBot-Depth v0.5`):** Uses [**LingBot-Depth**](https://github.com/robbyant/lingbot-depth) ([`robbyant/lingbot-depth-pretrain-vitl-14-v0.5`](https://huggingface.co/robbyant/lingbot-depth-pretrain-vitl-14-v0.5) / [ModelScope](https://www.modelscope.cn/models/Robbyant/lingbot-depth-pretrain-vitl-14-v0.5)) to turn sparse raw stereo depth into 100% dense metric 3D point clouds (`64 ms` on RTX 4090).

![LingBot-Depth v0.5 Transparent Cup Metric Completion](docs/assets/real_robot/lingbot_depth_compare.png)

2. **Co-Located Zero-Shot `YOLO26s-seg` Instance Mask Fusion (Experimental, Clutter-Resistant):** [`bkfs/perception/lingbot_yolo_worker.py`](bkfs/perception/lingbot_yolo_worker.py) co-locates zero-shot COCO `yolo26s-seg` inside the same persistent GPU worker (**+4.9 ms**, `69 ms` total, **1.39 GB** combined VRAM), while [`localize_target_dual_mode`](bkfs/perception/dual_mode.py) filters out tall shakers/background clutter via 3D workspace + height bounds and trims 1–3 px silhouette background bleed along the camera ray—falling back automatically to pure 3D geometric clustering (`lingbot_geom_fallback`) if a frame is heavily occluded.

> **Experimental Status Transparency:** The physical $N=26$ real-robot trials in Section 0 were conducted with pure `LingBot-Depth v0.5` (`mode="lingbot"`). The dual-mode `lingbot_yolo26` fusion pipeline has been verified offline across 36 real head-camera frames covering all 9 tray grid positions (**9/9** across transparent ice cups and stainless-steel tumblers, **3.5 mm** mean center agreement vs. pure geometric clustering) and is included as an experimental module ahead of full closed-loop real-robot benchmarking.

![Zero-Shot YOLO26s-seg 6-Scene Real-Robot Cup Mask Validation](docs/assets/real_robot/yolo26_coco_contact_sheet.jpg)

```python
from bkfs.perception import DepthIntrinsics, LingBotYoloClient, localize_target_dual_mode

# Launch persistent co-located LingBot-Depth v0.5 + YOLO26s-seg GPU worker (1.39 GB VRAM)
client = LingBotYoloClient(
    lingbot_ckpt="robbyant/lingbot-depth-pretrain-vitl-14-v0.5",
    yolo_ckpt="yolo26s-seg.pt",   # set None to disable YOLO completely
    yolo_classes=(41,),           # COCO 41 = cup
)

# Per-frame toggle without restarting the worker (`use_yolo_seg=True` or `False`)
depth_mm, mask_map, yolo_objs, meta = client.infer(
    rgb_uint8, aligned_depth_m, intr, use_yolo_seg=True
)

# Dual-mode 3D localization with automatic geometric fallback on occlusion
res = localize_target_dual_mode(
    depth_mm, intr, t_base_cam,
    mode="lingbot_yolo26",        # or "lingbot" for pure 3D geometric clustering
    mask_id_map=mask_map,
    yolo_instances=yolo_objs,
)
if res.best is not None:
    target_xyz_m = tuple(res.best.center_base_m)  # pass directly into SteerSpec
```

### 5. Running the C++17 `-O3` vs. Triton 1-Kernel Latency Benchmark

```bash
python -m bkfs.benchmarks.bench_latency --trials 80 --out outputs/latency.json
```

---

## Roadmap

- [x] Generalized 6-DoF dual-arm URDF analytical FK / Jacobian / DGN (NumPy, PyTorch, C++17 `-O3`, Triton 1-Kernel)
- [x] Exact RTC frozen-prefix invariance (`0.0000 rad` seam error), mid-to-late flow window (`bkfs_t05`), and delta joint-action steering (`--delta-actions`)
- [x] **Physical 14-DoF Quanta X1 validation ($N=26$/method):** 9-grid OOD (up to 17 cm) + 4 dynamic mid-reach pushes across transparent ice cups (`13/13`) and unseen stainless-steel cups (`13/13`), achieving **26/26 (100%)** vs. `15/26` post-hoc IK ($p = 9.8 \times 10^{-4}$) & `2/26` unsteered
- [x] **Locked-protocol MuJoCo confirmatory ($N=260$), 3-seed diverse ($N=675$), action-expert backprop (`OOD-60`) & causal blocked-feedback (`OOD-90`) controls**
- [x] **2,050-rollout RoboTwin 2.0 dual-checkpoint benchmark:** Public `ShijieSKY/pi05-robotwin` (`43.5% → 60.5%`, 1,000 rollouts, $p_{\text{Holm}} \le 0.014$) + 10-task absolute-joint incl. **sensor-only `bkfs_t05` Live RGB-D (`55.3%`, $p = 0.020$ vs. oracle post-hoc IK, 1,050 rollouts)**
- [x] Co-located `LingBot-Depth v0.5` + zero-shot `YOLO26s-seg` dual-mode perception module ([`bkfs/perception/`](bkfs/perception/), `69 ms`, `1.39 GB` VRAM, automatic geometric fallback; offline 9/9 verified, closed-loop real-robot benchmark pending)
- [x] Interactive standalone 3D HTML explainers in English & Chinese ([`demo/index.html`](demo/index.html), [`demo/index_zh.html`](demo/index_zh.html))
- [ ] Optional 6-DoF SE(3) approach orientation constraints and obstacle-avoidance barrier terms (for lateral-grasp tall cylinders)

---

## License

Released under the [Apache 2.0 License](LICENSE).
