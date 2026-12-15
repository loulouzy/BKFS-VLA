# BKFS-VLA：冻结双臂 VLA 的亚毫秒级运动学流引导

**简体中文** | [English](README_en.md) | [中文 3D 演示](demo/index_zh.html) | [Interactive 3D Demo (EN)](demo/index.html)

**BKFS-VLA**（Bimanual Kinematic Flow Steering）是一个**零重新训练、零反向传播、亚毫秒级耗时**的推理时运动学引导框架，面向**冻结的 14 维关节空间流匹配 VLA 策略**（同时支持绝对关节与增量关节动作模型，如 OpenPI $\pi_{0.5}$）。

与“去噪完成后事后 IK 强行覆盖”或“穿过 300M 动作专家求梯度反传”不同，BKFS 在 rectified-flow 的 10 步 Euler 去噪循环**中后段（$t \le 0.5$）**，基于**解析 URDF 正运动学**、**闭式 $3\times 3$ 正定阻尼高斯-牛顿（DGN）**、**12 自由度双臂相对位置协同**以及**寄存器驻留单核 Triton GPU 求解器**，对每一步的 Tweedie 干净动作估计进行投影并改写流速度，让未受直接约束的维度（夹爪开合时机、手腕姿态等）在后续去噪步骤中自然协同适应。

![BKFS 核心方法总览](docs/assets/method_overview.png)

---

## 核心特性

- **零训练、零反传**：不改任何模型权重，不穿过动作专家求梯度（$K=1$ 整块去噪仅 **72.1 ms**、$K=4$ 额外显存 **28.3 MiB**，对比动作专家反传 **184–301 ms** 与 **916 MiB**，且同等能量下 OOD-60 成功率达 **68.3% vs. 21.7–30.0%**）。
- **实体 14-DoF Quanta X1 真机闭环全胜（$N=26$/方法，透明杯 + 未见不锈钢杯）**：全程纯头部 RGB-D 实时定位（零外部动捕/真值），将冻结 $\pi_{0.5}$ 的抓杯倒酒成功率从原策略 **7.7%（2/26）** 和事后 IK **57.7%（15/26）** 提升至 **100.0%（26/26）**——透明加冰杯 **13/13**（静态 9/9 + 中途动态推杯 4/4）与未见反光不锈钢杯 **13/13**（对事后 IK 精确 McNemar $p = 9.8 \times 10^{-4}$，对原策略 $p = 1.2 \times 10^{-7}$），实机 Triton DGN 中位耗时仅 **0.81 ms**。
- **锁定协议 MuJoCo 确证、3 种子多样性策略与因果阻断对照**：新鲜种子确证实验（$N=260$ OOD）达到 **78.8%** 倒酒 / **71.2%** 全双臂技能（$p_{\text{Holm}} \le 2.3 \times 10^{-8}$ 对比事后 IK `64.2%` 与末步 `63.5%`；纯脚本 FSM 在并发扭壶双臂技能上为 **0.0%**）。在 $\pm 8$ cm 空间多样化训练的 3 种子策略（$N=675$）上，BKFS 仍将 OOD-60 提至 **92.2%**（事后 IK `81.7%`，$p_{\text{Holm}} = 6.6 \times 10^{-5}$），并将碰倒率从 **31.7% 压降至 7.2%**。
- **累计 2,050 次配对闭环 RoboTwin 2.0 评测（2 个独立 $\pi_{0.5}$ 权重）**：覆盖 **6 个真实双臂任务**，包括公开 **50 任务增量权重 [`ShijieSKY/pi05-robotwin`](https://huggingface.co/ShijieSKY/pi05-robotwin)**（1,000 次，`43.5% → 60.5%`，$p_{\text{Holm}} \le 0.014$）以及 **10 任务绝对关节权重**（1,050 次，其中**零 `get_pose()` 无特权 `bkfs_t05` 头部 RGB-D** 达 **55.3%**，$p = 0.020$ 反超使用真值位姿的事后 IK `45.3%`）。
- **亚毫秒级 Triton 单核求解器 + 严格 RTC 兼容**：同口径环内墙钟增量仅 **+0.78–1.02 ms/chunk**（比 C++17 `-O3` 环内快 **1.65×–9.85×**，纯内核 `0.14–0.25 ms`），严格保持 RTC 冻结前缀 **0.0000 rad** 接缝误差，在真实 Aloha-AgileX URDF 上通用与专用核误差 `< 1.3e-6 rad`。

---

## 已验证基准结果

### 0. Quanta X1 实体双臂真机闭环实测（$N=26$/方法，透明杯 + 未见不锈钢杯）

在实体 14-DoF Quanta X1 双臂机器人上直接运行**冻结的 $\pi_{0.5}$ 调酒策略**，在 **32.5 × 21.5 cm 木托盘**内覆盖 **9 个静态网格方位**（相对标称中心 P5 偏移最高 **17.0 cm**）加 **4 向伸手途中动态推杯**，分别在**透明塑料加冰杯（$N=13$）**与训练从未见过的**反光不锈钢杯（$N=13$）**上完成配对评测（每方法 $N=26$，共 78 次真机实测；汇总数据见 [`results/real_robot_quanta_x1_n26.json`](results/real_robot_quanta_x1_n26.json)），全程纯头部 RGB-D 实时定位（`LingBot-Depth v0.5`，约 4 Hz 异步追杯，零外部动捕/真值）：

![Quanta X1 真机 N=26 协议、四角极限抓取、动态推杯与未见不锈钢杯迁移总览](docs/assets/real_robot/real_n26_teaser.jpg)

| 方法（真机冻结 $\pi_{0.5}$） | 透明塑料冰杯 ($N=13$：静态 / 动态) | 未见不锈钢杯 ($N=13$) | **合计抓杯倒酒 ($N=26$) [95% CI]** | 真机 Triton DGN (中位 / p95) | 端到端单块推理 |
|---|---:|---:|---:|---:|---:|
| Unsteered（纯 VLA 原策略） | 1/13 *(1/9, 0/4)* | 1/13 *(7.7%)* | 7.7% (2/26) [2.1, 24.1] | 0.00 / 0.00 ms | ~118 ms |
| Post-Hoc Full-Conv ($N=20$, Triton) | 8/13 *(8/9, 0/4)* | 7/13 *(53.8%)* | 57.7% (15/26) [38.9, 74.5] | **0.32 / 0.46 ms** | 121.7 ms |
| **BKFS（`bkfs_t05`，$t \le 0.5$, Triton）** | **13/13 *(9/9, 4/4)*** | **13/13 *(100%)*** | **100.0% (26/26) [87.1, 100.0]** | 0.81 / 1.06 ms | **118.5 ms** |

> 精确配对 McNemar（$N=26$）：**BKFS 对比 Post-Hoc IK $p = 9.8 \times 10^{-4}$（11 胜 0 负）**（透明杯 $p=0.0625$，5 胜 0 负；未见金属杯 $p=0.031$，6 胜 0 负）；**对比原策略 $p = 1.2 \times 10^{-7}$（24 胜 0 负）**。620 个实机块的 30 Hz 执行加速度能量仅 $0.00003\text{ rad}^2$。Post-Hoc IK 使用同一个 Triton GPU 求解器（仅 `0.32 ms`）却在全部 4 次动态推杯中失手（`0/4`），直接证明优势源于**去噪环内协同适应**而非算力。

- **真机四角极限偏移抓杯动图（2×2 四角，偏移 12.6–17.0 cm，透明冰块杯）：**

![真机 BKFS 四角极限偏移抓杯演示](docs/assets/real_robot/real_bkfs_grasp_2x2_corners.gif)

- **真机中途动态推杯实时恢复（约 12 cm 滑动，头部 RGB-D 实时重定位 → 自主抓取并完整倒水；4/4 vs. 事后 IK 0/4）：**

![真机 BKFS 动态推杯实时追杯抓取演示](docs/assets/real_robot/real_bkfs_dynamic_push.gif)

- **零样本跨材质迁移至未见反光不锈钢杯（同一冻结权重，13/13 vs. 事后 IK 7/13 & 原策略 1/13）：**

![真机 BKFS 未见反光不锈钢杯迁移实拍](docs/assets/real_robot/real_steel_cup_panel.png)

- **九宫格全部 9 方位同步视频与单方位 1× 原速片段：**
  - 九宫格全 9 方位同步视频：[`real_bkfs_grasp_3x3_grid.mp4`](docs/assets/real_robot/real_bkfs_grasp_3x3_grid.mp4)（1.5× 速，1.6 MB） · [标准 9 点托盘实验布点图](docs/assets/real_robot/tray_9grid_protocol.jpg) · [动态推杯 4 连拍](docs/assets/real_robot/real_dynamic_push_strip.png)
  - 单方位 1× 原速抓取片段：
    - [中途动态推杯 `(~12 cm)`](docs/assets/real_robot/clips/grasp_dynamic_push.mp4) ·
      [远左角 `(+9.3, +12.3 cm)`](docs/assets/real_robot/clips/grasp_far_left_15cm.mp4) ·
      [远中边 `(+10.9, -0.4 cm)`](docs/assets/real_robot/clips/grasp_far_center_11cm.mp4) ·
      [远右角 `(+9.4, -14.2 cm)`](docs/assets/real_robot/clips/grasp_far_right_17cm.mp4) ·
      [近左角 `(-8.0, +9.8 cm)`](docs/assets/real_robot/clips/grasp_near_left_13cm.mp4) ·
      [近右角 `(-0.3, -14.7 cm)`](docs/assets/real_robot/clips/grasp_near_right_15cm.mp4)

![真机 BKFS 托盘 9 方位抓杯关键帧总览](docs/assets/real_robot/real_bkfs_grasp_3x3_keyframes.png)

---

### 1. 官方一键复现公开双臂基准（[`ShijieSKY/pi05-robotwin`](https://huggingface.co/ShijieSKY/pi05-robotwin)，1,000 次 rollout）

使用 **HuggingFace 公开可下载的 50 任务增量关节 OpenPI $\pi_{0.5}$ 权重**（`checkpoints/59999`，训练于 `demo_clean`），在跨分布 `demo_randomized` 条件下对 **4 个强同步双臂任务 × 50 配对可行种子 × 5 方法 = 1,000 次闭环 rollout** 评测（逐回合数据见 [`results/robotwin_shijiesky_50ep_demo_randomized.json`](results/robotwin_shijiesky_50ep_demo_randomized.json)）：

![RoboTwin 2.0 双权重 2,050 次闭环评测总览](docs/assets/robotwin_dualckpt.png)

| 方法（公开冻结权重 `ShijieSKY/pi05-robotwin`） | `lift_pot` *(12-DoF)* | `scan_object` *(12-DoF)* | `place_cans_plasticbox` | `place_burger_fries` | **平均成功率 [95% Wilson CI]** | 相对 `bkfs_t05` $p_{\text{Holm}}$ (胜/负) | 相对 `bkfs` $p_{\text{Holm}}$ (胜/负) | Jerk ($\downarrow$) | 在线 DGN 耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unsteered（原策略） | 10.0% | 12.0% | 68.0% | 84.0% | 43.5% [36.8, 50.4] | $4.9\times 10^{-5}$ (49/15) | $4.9\times 10^{-5}$ (49/15) | **0.00028** | **0.00 ms** |
| Single-Arm（单臂消融） | 4.0% | 30.0% | 50.0% | 88.0% | 43.0% [36.3, 49.9] | $2.3\times 10^{-5}$ (48/13) | $3.3\times 10^{-5}$ (49/14) | 0.00349 | 1.39 ms |
| Post-Hoc Full-Conv ($N=20$) | 12.0% | 32.0% | 76.0% | 90.0% | 52.5% [45.6, 59.3] | **0.014** (27/11) | **0.011** (26/10) | 0.00661 | 7.88 ms |
| **BKFS 10 步全程（Triton 单核）** | **22.0%** | 44.0% | **88.0%** | 88.0% | **60.5% [53.6, 67.0]** | — | — | 0.00459 | 2.17 ms |
| **BKFS 中后期（`bkfs_t05`，$t \le 0.5$）** | 12.0% | **50.0%** | **88.0%** | **92.0%** | **60.5% [53.6, 67.0]** | — | — | 0.00461 | **1.11 ms** |

- **全基线 Holm–Bonferroni 统计显著（$n=200$ 配对回合）**：`bkfs` 与 `bkfs_t05` 均达 **60.5%**（对比原策略 +17.0 pp，$p_{\text{Holm}}=4.9\times 10^{-5}$；对比事后 IK +8.0 pp，$p_{\text{Holm}}=0.011 / 0.014$），Jerk 降低 **30%**，在线 DGN 耗时降低 **7.1×**（`1.11 ms` vs. `7.88 ms`）。

---

### 2. 绝对关节 $\pi_{0.5}$ 与无特权头部 RGB-D 基准（`demo_randomized`，1,050 次 rollout）

使用严格在 `demo_clean` 上训练的冻结 10 任务绝对关节 OpenPI $\pi_{0.5}$，在配对可行种子上评测 `50 回合 × 3 双臂任务 × 7 VLA 设置 = 1,050 rollouts`（逐回合结果见 [`results/robotwin_50ep_demo_randomized.json`](results/robotwin_50ep_demo_randomized.json)）：

| 方法（冻结绝对关节 $\pi_{0.5}$） | 感知模式 | `lift_pot` | `handover_block` | `stack_blocks_two` | **平均成功率 [95% Wilson CI]** | 相对原策略 $p_{\text{raw}}$ (胜/负) | Jerk ($\downarrow$) | 在线 DGN 耗时 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Unsteered（原策略） | `none` | 38.0% | 20.0% | 42.0% | 33.3% [26.3, 41.2] | — | **0.00106** | **0.00 ms** |
| Post-Hoc Full-Conv ($N=20$) | `oracle` | 46.0% | 24.0% | **66.0%** | 45.3% [37.6, 53.3] | 0.013 (33/15) | 0.01267 | 4.12 ms |
| Single-Arm（单臂消融） | `oracle` | 40.0% | 50.0% | 46.0% | 45.3% [37.6, 53.3] | 0.0079 (27/9) | 0.00686 | 1.19 ms |
| BKFS 全程（无特权 RGB-D，零 `get_pose`） | `rgbd` | 40.0% | 46.0% | 62.0% | 49.3% [41.4, 57.3] | $9.4\times 10^{-4}$ (37/13) | 0.00891 | 1.96 ms |
| BKFS 中后期（`bkfs_t05`，$t \le 0.5$） | `oracle` | **56.0%** | 46.0% | 56.0% | 52.7% [44.7, 60.5] | $2.0\times 10^{-4}$ (44/15) | 0.00892 | **0.97 ms** |
| BKFS 10 步全程（Triton 单核） | `oracle` | 50.0% | 50.0% | 62.0% | 54.0% [46.0, 61.8] | $2.2\times 10^{-5}$ (42/11) | 0.00907 | 1.83 ms |
| **BKFS 中后期（`bkfs_t05_rgbd`，零 `get_pose`）** | **`rgbd`** | 50.0% | **52.0%** | 64.0% | **55.3% [47.3, 63.1]** | **$1.3\times 10^{-5}$** (45/12) | 0.00903 | 1.04 ms |

- **无特权头部 RGB-D（`bkfs_t05_rgbd`）统计显著反超特权事后 IK**：完全不调用仿真器 `get_pose()`，即达 **55.3%**（相对原策略 +22.0 pp，$p=1.3\times 10^{-5}$；**相对特权事后 IK `45.3%` +10.0 pp，$p=0.020$，26 胜 11 负**；与特权全程 `54.0%` 统计持平，$p=0.856$），在线 DGN 仅 **1.04 ms**。

---

### 3. Quanta X1 MuJoCo 确证、3 种子多样性与机制对照实验

基于精确厂商 Quanta X1 URDF/Mesh（`0.0000 mm` FK 对齐、椭圆锥接触）验证。完整逐回合 JSON 已归档于 [`results/mujoco_confirmatory_ood_260ep.json`](results/mujoco_confirmatory_ood_260ep.json)、[`results/mujoco_diverse_3seed_675ep.json`](results/mujoco_diverse_3seed_675ep.json) 与 [`results/mujoco_mechanism_controls.json`](results/mujoco_mechanism_controls.json)：

![MuJoCo 3 种子多样性、新鲜种子确证与因果阻断对照](docs/assets/mujoco_comprehensive.png)

| 实验与方法 | 子分级表现 | **核心成功率 [95% CI]** | 碰倒率 ($\downarrow$) | 说明 / 统计检验 |
|---|---|---:|---:|---|
| **(A) 锁定协议新鲜种子确证（$N=260$：150 L2 + 110 L4）** | | | | |
| Post-Hoc Full-Conv ($N=20$) | L2 `70.0%` · L4 `56.4%` | 64.2% [58.2, 69.8] | 30.4% | 全双臂技能（含并发扭壶）：`56.5%` |
| Last-1 Step ($t=0.1$) | L2 `67.3%` · L4 `58.2%` | 63.5% [57.5, 69.1] | 31.2% | 全双臂技能（含并发扭壶）：`55.4%` |
| **BKFS（`bkfs_t05`，$t \le 0.5$）** | **L2 `83.3%` · L4 `72.7%`** | **78.8% [73.5, 83.4]** | **18.1%** | **全双臂技能 `71.2%`**（$p_{\text{Holm}} \le 2.3\times 10^{-8}$） |
| *纯脚本 FSM + 真值 IK* | *L2 `100.0%` · L4 `94.5%`* | *97.7% [95.1, 98.9]* | — | *全双臂技能（含并发扭壶）：**0.0% (0/260)*** |
| **(B) 3 种子空间多样化策略（$\pm 8$ cm 示教，$N=675$）** | | | | |
| Unsteered（原策略） | ID `86.7%` · L2 `41.1%` · L4 `53.3%` | 47.2±3.5% *(OOD-60)* | 31.7% | 3 独立种子（42/101/202）均值±标准差 |
| Post-Hoc Full-Conv ($N=20$) | ID `100%` · L2 `91.1%` · L4 `72.2%` | 81.7±5.0% *(OOD-60)* | 13.3% | 对比 BKFS $p_{\text{Holm}} = 6.6\times 10^{-5}$ |
| **BKFS（`bkfs_t05`，$t \le 0.5$）** | **ID `100%` · L2 `97.8%` · L4 `86.7%`** | **92.2±1.9% *(OOD-60)*** | **7.2%** | 即使在多样化策略上仍大幅提效降碰倒 |
| **(C) 5 级单点基准含实时 RGB-D（$N=115$）** | | | | |
| 原策略 / 单臂消融 / 事后 IK | — | `24.3%` / `61.7%` / `63.5%` | `20.9%` / `18.3%` / `26.1%` | — |
| **BKFS 实时 RGB-D (`t<=0.5`) / 真值** | L2 `63.3/76.7%` · L4 `56.7/60.0%` | **65.2% / 71.3%** | `22.6%` / `19.1%` | 纯 RGB-D 反超真值事后 IK |

#### 零反传 BKFS vs. 动作专家反传引导 & 因果阻断反馈对照

![零反传 BKFS 对比动作专家反传开销、同能量 OOD-60 与同口径环内加速](docs/assets/mechanism_and_backprop.png)

| 机制对照（RTX 4090） | 10 步去噪 ($K=1$) | 额外显存 ($K=4$) | 配对 OOD 成功率 [95% CI] | 核心结论 |
|---|---:|---:|---:|---|
| Unsteered 原策略（`OOD-60`） | 71.2 ms | 28.2 MiB | 3.3% [0.9, 11.4] | 对比 BKFS $p = 1.8\times 10^{-12}$ |
| 动作专家反传引导（$t \le 0.5$，5 步梯度） | 184.4 ms | 915.9 MiB | 21.7% [13.1, 33.6] | 慢 2.6×，多占 888 MiB 激活显存 |
| 动作专家反传引导（Full-10，10 步梯度） | 301.1 ms | 915.9 MiB | 30.0% [19.9, 42.5] | 慢 4.2×，多占 888 MiB 激活显存 |
| Post-Hoc 满收敛 IK（$N=20$） | 77.9 ms | 28.2 MiB | 58.3% [45.7, 69.9] | 无去噪环内协同反馈 |
| **BKFS（$t \le 0.5$，零反传）** | **72.1 ms** | **28.3 MiB** | **68.3% [55.8, 78.7]** | 同等能量定义，零神经网络反传 |
| *因果阻断对照（`OOD-90`）* | 事后 IK `53.3%` | 末步 `52.2%` | 阻断 `60.0%` → **完整 `63.3%`** | 夹爪/腕姿跨维协同在 L4 动态推杯贡献 **+6.7 pp** |

---

### 4. 同口径环内与 5 路独立求解耗时（RTX 4090）

原始数据见 [`results/inloop_cpp_vs_triton_rtx4090.json`](results/inloop_cpp_vs_triton_rtx4090.json)、[`results/latency_rtx4090.json`](results/latency_rtx4090.json) 与 [`results/aloha_urdf_latency_rtx4090.json`](results/aloha_urdf_latency_rtx4090.json)：

| 模式与批大小 ($N_{\text{free}}=44$) | 独立 10 步：C++17 vs. **Triton 单核** | 环内墙钟增量 $t \le 0.5$：C++17 vs. **Triton（加速）** | 环内墙钟增量 Full-10：C++17 vs. **Triton（加速）** |
|---|---:|---:|---:|
| 单臂抓杯 ($K=1$) | 0.390 vs. **0.148 ms (2.63×)** | +1.33 vs. **+0.78 ms (1.70×)** | +2.19 vs. **+1.81 ms (1.21×)** |
| 双臂倒酒 12-DoF ($K=1$) | 0.691 vs. **0.243 ms (2.84×)** | +1.68 vs. **+1.02 ms (1.65×)** | +3.09 vs. **+2.20 ms (1.41×)** |
| 单臂抓杯 ($K=4$) | 0.873 vs. **0.145 ms (6.03×)** | +1.42 vs. **+0.14 ms (9.85×)** | +4.16 vs. **+1.31 ms (3.18×)** |
| 双臂倒酒 12-DoF ($K=4$) | 1.542 vs. **0.244 ms (6.32×)** | +2.76 vs. **+0.85 ms (3.26×)** | +4.90 vs. **+1.52 ms (3.22×)** |

![5 路 DGN 求解耗时对比](docs/assets/latency_5way.png)

在真实 RoboTwin 2.0 `aloha-agilex` URDF 上，通用 `TritonGenericDualArmDGN` 与专用 `TritonAlohaDGN` 最大偏差仅 **`8.64e-7 rad`**（单臂）与 **`1.27e-6 rad`**（12-DoF 双臂相对），实测耗时 **`0.309–0.456 ms`**（对比 Eager PyTorch GPU `54.8–93.2 ms`）。

---

## 快速上手

### 1. 安装与纯 CPU 单元测试

```bash
git clone https://github.com/loulouzy/BKFS-VLA.git
cd BKFS-VLA
pip install -e ".[triton,dev]"

# 运行纯 CPU 单元测试（不依赖 GPU 或仿真器）
CUDA_VISIBLE_DEVICES="" pytest
```

### 2. 一键复现公开权重 `ShijieSKY/pi05-robotwin`（表 1）

#### 步骤 A：下载并转换 HuggingFace 公开权重（仅需 CPU，一次即可）

```bash
export OPENPI_ROOT=/path/to/openpi
export ROBOTWIN_ROOT=/path/to/RoboTwin

# 1. 下载公开 50 任务 RoboTwin pi0.5 权重（第 59,999 步）
hf download ShijieSKY/pi05-robotwin \
  --include "checkpoints/59999/*" \
  --local-dir ./checkpoints/shijiesky_pi05_robotwin_jax

# 2. 在 CPU 上将 OpenPI JAX 权重转换为 PyTorch safetensors
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu \
PYTHONPATH="$OPENPI_ROOT/src:$OPENPI_ROOT/packages/openpi-client/src" \
python "$OPENPI_ROOT/examples/convert_jax_model_to_pytorch.py" \
  --checkpoint_dir ./checkpoints/shijiesky_pi05_robotwin_jax/checkpoints/59999 \
  --config_name pi05_aloha_sim \
  --output_path ./checkpoints/shijiesky_pi05_robotwin_59999_pt

# 复制归一化统计文件
cp -r ./checkpoints/shijiesky_pi05_robotwin_jax/checkpoints/59999/assets \
      ./checkpoints/shijiesky_pi05_robotwin_59999_pt/
```

#### 步骤 B：启动 BKFS 引导服务（增量动作模式）

每次启动服务时生成一次共享密钥。保留默认的本机监听地址，在同一终端执行步骤 C，客户端会继承密钥。若使用不同终端，请为两端设置相同的 `BKFS_ROBOTWIN_AUTHKEY`，不要将密钥写入仓库或日志。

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

#### 步骤 C：运行 4 任务纯双臂配对评测（1,000 rollout）

等待服务端输出 `READY` 后再启动客户端。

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

> 追加 `--perception rgbd` 可启用零 `get_pose()` 的无特权头部 RGB-D 定位（支持 `lift_pot`、`handover_block`、`stack_blocks_two`、`grab_roller`、`click_bell`）。

### 3. 双模真机视觉感知模块：`LingBot-Depth` + 零样本 `YOLO26s-seg`（`bkfs.perception`）

BKFS 对上游视觉感知解耦，只需要机器人基座坐标系下的米制 3D 目标点 `(x, y, z)`。在真实 RGB-D 相机（如 RealSense、奥比中光 DaBai 等）部署时，原始双目深度面对**透明加冰塑料/玻璃杯**（实测空洞率达 `52.4%`）或**高反光不锈钢表面**会出现严重缺失。

仓库现已内置开箱即用的双模感知模块 [`bkfs/perception/`](bkfs/perception/)，支持在 **`mode="lingbot_yolo26"`**（语义掩码融合 + 漏检自动几何回退）与 **`mode="lingbot"`**（纯 3D 几何圆柱聚类）之间免重启即时切换：

1. **透明物体深度补全（`LingBot-Depth v0.5`）**：基于 [**LingBot-Depth**](https://github.com/robbyant/lingbot-depth)（[`robbyant/lingbot-depth-pretrain-vitl-14-v0.5`](https://huggingface.co/robbyant/lingbot-depth-pretrain-vitl-14-v0.5)，[ModelScope 镜像](https://www.modelscope.cn/models/Robbyant/lingbot-depth-pretrain-vitl-14-v0.5)），RTX 4090 单帧 `64 ms` 将空洞补全为 100% 稠密米制深度与清晰杯壁点云：

![LingBot-Depth v0.5 透明杯米制深度补全与点云对比](docs/assets/real_robot/lingbot_depth_compare.png)

2. **同进程零样本 `YOLO26s-seg` 实例掩码融合（实验性 · 强抗杂物）**：[`bkfs/perception/lingbot_yolo_worker.py`](bkfs/perception/lingbot_yolo_worker.py) 将零样本 COCO `yolo26s-seg` 合入同一个常驻 GPU worker（单帧仅增 **4.9 ms**、合计 `69 ms`、总显存 **1.39 GB**），配合 [`localize_target_dual_mode`](bkfs/perception/dual_mode.py) 的 3D 工作区、杯高上限过滤（$\le 14.5\text{ cm}$ 剔除高雪克壶）与视线前景深度带裁剪（消除 1–3 px 掩码边缘背景泄露）；若单帧强遮挡漏检，自动无缝回退至纯几何聚类（`lingbot_geom_fallback`）。

> **实验状态说明**：第 0 节的 Quanta X1 真机 $N=26$ 配对闭环实验均在纯 `LingBot-Depth v0.5`（`mode="lingbot"`）下完成。双模 `lingbot_yolo26` 融合管线已完成 36 帧真实头部相机离线验证（覆盖托盘 9 方位透明加冰杯 + 不锈钢杯 **9/9 命中**，与纯几何中心平均偏差 **3.5 mm**），现作为实验性可用模块合入仓库，后续将补充真机闭环对照实验。

![零样本 YOLO26s-seg 真机六场景实例掩码实测](docs/assets/real_robot/yolo26_coco_contact_sheet.jpg)

```python
from bkfs.perception import DepthIntrinsics, LingBotYoloClient, localize_target_dual_mode

# 启动同进程 LingBot-Depth v0.5 + YOLO26s-seg 常驻 GPU worker（总显存 1.39 GB）
client = LingBotYoloClient(
    lingbot_ckpt="robbyant/lingbot-depth-pretrain-vitl-14-v0.5",
    yolo_ckpt="yolo26s-seg.pt",   # 设为 None 可彻底关闭 YOLO
    yolo_classes=(41,),           # COCO 41 = cup
)

# 逐帧免重启切换是否启用 YOLO26 掩码（use_yolo_seg=True / False）
depth_mm, mask_map, yolo_objs, meta = client.infer(
    rgb_uint8, aligned_depth_m, intr, use_yolo_seg=True
)

# 双模 3D 定位（强遮挡漏检时自动回退纯 3D 几何聚类）
res = localize_target_dual_mode(
    depth_mm, intr, t_base_cam,
    mode="lingbot_yolo26",        # 或 "lingbot"（纯 3D 几何聚类）
    mask_id_map=mask_map,
    yolo_instances=yolo_objs,
)
if res.best is not None:
    target_xyz_m = tuple(res.best.center_base_m)  # 直接传入 SteerSpec
```

### 4. 运行 C++17 `-O3` vs. Triton 单核耗时基准

```bash
python -m bkfs.benchmarks.bench_latency --trials 80 --out outputs/latency.json
```

### 5. 查看 3D 交互式原理演示

直接用浏览器打开 [`demo/index_zh.html`](demo/index_zh.html)（中文版）或 [`demo/index.html`](demo/index.html)（English），即可体验可旋转缩放的 3D 双臂操作引导场景（支持拖拽移动目标杯子、对比未引导与 BKFS 轨迹）及 10 步去噪环动画（页面顶部支持一键中英文切换与深浅色切换）。

---

## 开源计划（Roadmap）

- [x] 通用 6-DoF 双臂 URDF 解析 FK / 雅可比 / DGN（NumPy、PyTorch、C++17 `-O3`、Triton 单核）
- [x] 严格 RTC 冻结前缀不变性（`0.0000 rad` 接缝误差）、中后期引导窗口（`bkfs_t05`）与增量关节动作支持（`--delta-actions`）
- [x] **实体 14-DoF Quanta X1 真机闭环验证（$N=26$/方法）**：覆盖透明加冰杯（`13/13`）与未见反光不锈钢杯（`13/13`）的 9 点网格 + 4 向动态推杯，总计 **26/26（100%）** 显著超越事后 IK（`15/26`，$p = 9.8\times 10^{-4}$）与原策略（`2/26`）
- [x] **锁定协议 MuJoCo 确证（$N=260$）、3 种子多样化策略（$N=675$）、动作专家反传对照（`OOD-60`）与因果阻断对照（`OOD-90`）**
- [x] **2,050 次 RoboTwin 2.0 双权重配对基准**：公开权重 [`ShijieSKY/pi05-robotwin`](https://huggingface.co/ShijieSKY/pi05-robotwin)（1,000 次，`43.5% → 60.5%`，$p_{\text{Holm}} \le 0.014$）+ 10 任务绝对关节含**无特权 `bkfs_t05` 头部 RGB-D（`55.3%`，$p = 0.020$ 反超特权事后 IK，1,050 次）**
- [x] 同进程 `LingBot-Depth v0.5` + 零样本 `YOLO26s-seg` 双模感知模块（[`bkfs/perception/`](bkfs/perception/)，`69 ms`、`1.39 GB` 显存、自动几何回退；离线 9/9 验证完成，待补充真机闭环对照实验）
- [x] 独立零构建中英文 3D 交互式演示页（[`demo/index_zh.html`](demo/index_zh.html)、[`demo/index.html`](demo/index.html)）
- [ ] 扩展 6-DoF SE(3) 进近姿态约束与避障势场项（覆盖水平侧抓细高柱体场景）

---

## 许可证

本项目基于 [Apache 2.0 License](LICENSE) 开源。
