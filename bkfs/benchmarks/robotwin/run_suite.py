"""Orchestrate multi-task RoboTwin 2.0 BKFS benchmarks and compute Wilson CI / McNemar stats."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from bkfs.stats import holm_bonferroni, paired_mcnemar_exact, wilson_ci

DEFAULT_TASKS = ("lift_pot", "handover_block", "stack_blocks_two")
DEFAULT_METHODS = ("unsteered", "posthoc_fullconv", "single_arm", "bkfs")

METHOD_META = {
    "unsteered": ("Unsteered Frozen VLA", "#969696"),
    "posthoc_fullconv": ("Post-Hoc Full-Conv (N=20)", "#E7298A"),
    "single_arm": ("Single-Arm Steering (Ablation)", "#D95F02"),
    "cairn_single_arm": ("Single-Arm Steering (Ablation)", "#D95F02"),
    "bkfs": ("BKFS (Triton 1-Kernel, Ours)", "#1B9E77"),
    "ours_bkfs": ("BKFS (Triton 1-Kernel, Ours)", "#1B9E77"),
    "bkfs_t05": ("BKFS Mid-Late (t<=0.5, Ours)", "#0072B2"),
    "ours_bkfs_t05": ("BKFS Mid-Late (t<=0.5, Ours)", "#0072B2"),
    "waypoint_only_ik": ("Waypoint-Only DGN IK (No VLA)", "#666666"),
}


def aggregate_summary(
    out_dir: Path,
    tasks: list[str],
    methods: list[str],
    *,
    setting: str,
    episodes: int,
    perception: str = "oracle",
    elapsed_s: float = 0.0,
) -> dict:
    """Aggregate per-task JSON results with 95% Wilson CIs and Holm-Bonferroni McNemar tests."""
    suffix = "_rgbd" if perception == "rgbd" else ""
    summary: dict = {
        "setting": setting,
        "perception": perception,
        "episodes_per_task": episodes,
        "total_elapsed_s": round(elapsed_s, 1),
        "tasks": {},
        "overall": {},
        "paired_mcnemar": {},
    }
    for task in tasks:
        res_p = out_dir / f"results_{task}_{setting}{suffix}.json"
        summary["tasks"][task] = json.loads(res_p.read_text())

    outcomes_by_method: dict[str, list[bool]] = {}
    for m in methods:
        srs, dgns, infs, jerks = [], [], [], []
        ok_tot, n_tot = 0, 0
        seq: list[bool] = []
        for t in tasks:
            rec = summary["tasks"][t]["methods"][m]
            sm = rec["summary"]
            srs.append(sm["success_rate"])
            dgns.append(sm["mean_dgn_ms"])
            infs.append(sm["mean_infer_ms"])
            jerks.append(sm["joint_accel_energy"])
            ok_tot += int(sm["successes"])
            n_tot += int(sm["completed"])
            seq.extend(bool(ep["success"]) for ep in rec["episodes"])
        outcomes_by_method[m] = seq
        lo, hi = wilson_ci(ok_tot, n_tot)
        summary["overall"][m] = {
            "total_successes": ok_tot,
            "total_episodes": n_tot,
            "mean_success_rate": round(100.0 * ok_tot / max(1, n_tot), 1),
            "wilson_ci95": [lo, hi],
            "mean_dgn_ms": round(float(np.mean(dgns)), 3),
            "mean_infer_ms": round(float(np.mean(infs)), 2),
            "mean_joint_accel": round(float(np.mean(jerks)), 5),
        }

    primary = next((m for m in ("bkfs_t05", "bkfs", "ours_bkfs") if m in outcomes_by_method), None)
    if primary is not None:
        baselines = [m for m in methods if m != primary]
        raw_tests = {b: paired_mcnemar_exact(outcomes_by_method[primary], outcomes_by_method[b]) for b in baselines}
        holm_p = holm_bonferroni([raw_tests[b]["p_raw"] for b in baselines])
        for b, hp in zip(baselines, holm_p):
            entry = dict(raw_tests[b])
            entry["p_holm"] = hp
            summary["paired_mcnemar"][f"{primary}_vs_{b}"] = entry

    return summary


def plot_robotwin_summary(summary: dict, out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tasks = list(summary["tasks"].keys())
    methods = list(summary["overall"].keys())
    if not tasks or not methods:
        return

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 220,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.0), gridspec_kw={"width_ratios": [2.2, 1.0]})
    ax = axes[0]
    x_labels = [t.replace("_", "\n") for t in tasks] + [f"Mean\n({len(tasks) * summary['episodes_per_task']} eps)"]
    x = np.arange(len(x_labels))
    w = min(0.20, 0.78 / max(1, len(methods)))

    for i, mkey in enumerate(methods):
        lbl, col = METHOD_META.get(mkey, (mkey, "#444444"))
        vals, err_lo, err_hi = [], [], []
        for t in tasks:
            sm = summary["tasks"][t]["methods"][mkey]["summary"]
            v = float(sm["success_rate"])
            lo, hi = wilson_ci(int(sm["successes"]), int(sm["completed"]))
            vals.append(v)
            err_lo.append(max(0.0, v - lo))
            err_hi.append(max(0.0, hi - v))
        ov = summary["overall"][mkey]
        mv = float(ov["mean_success_rate"])
        mlo, mhi = ov["wilson_ci95"]
        vals.append(mv)
        err_lo.append(max(0.0, mv - mlo))
        err_hi.append(max(0.0, mhi - mv))

        offset = (i - 0.5 * (len(methods) - 1)) * w
        bars = ax.bar(x + offset, vals, w, yerr=[err_lo, err_hi], capsize=2.5, label=lbl, color=col, error_kw={"lw": 0.9})
        if mkey in ("bkfs", "ours_bkfs", "bkfs_t05", "ours_bkfs_t05"):
            for bar, v, hi_e in zip(bars, vals, err_hi):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + hi_e + 1.5,
                    f"{v:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    fontweight="bold",
                    color=col,
                )

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Closed-Loop Success Rate (%)")
    ax.set_title(f"(a) RoboTwin 2.0 ({summary['setting']}, {summary['episodes_per_task']} Matched Seeds/Task, 95% Wilson CI)")
    ax.set_ylim(0, 105)
    ax.legend(loc="upper left", ncol=2, frameon=True, fontsize=7.6)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = axes[1]
    dgn_methods = [m for m in methods if m != "unsteered"]
    dx = np.arange(len(dgn_methods))
    dvals = [float(summary["overall"][m]["mean_dgn_ms"]) for m in dgn_methods]
    dcols = [METHOD_META.get(m, (m, "#444444"))[1] for m in dgn_methods]
    bars2 = ax2.bar(dx, dvals, 0.52, color=dcols)
    for bar, v in zip(bars2, dvals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.12, f"{v:.2f} ms", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.set_xticks(dx)
    ax2.set_xticklabels([m.replace("_", "\n") for m in dgn_methods])
    ax2.set_ylabel("Mean DGN Overhead / Chunk (ms)")
    ax2.set_title("(b) Live DGN Overhead")
    ax2.set_ylim(0, max(dvals or [1.0]) * 1.25 + 0.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Run or summarize a multi-task RoboTwin 2.0 BKFS suite")
    p.add_argument("--sim-python", type=Path, default=Path(sys.executable), help="Python interpreter in RoboTwin sim env")
    p.add_argument("--simroot", type=Path, default=None, help="Path to RoboTwin 2.0 checkout (or set ROBOTWIN_ROOT)")
    p.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    p.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    p.add_argument("--setting", default="demo_randomized", choices=["demo_clean", "demo_randomized"])
    p.add_argument("--perception", default="oracle", choices=["oracle", "rgbd"])
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--port", type=int, default=9871)
    p.add_argument("--parallel", action="store_true")
    p.add_argument("--summarize-only", action="store_true", help="Skip running simulations; aggregate existing JSONs only")
    p.add_argument("--out-dir", type=Path, default=Path("outputs/robotwin_50ep"))
    p.add_argument("--plot-out", type=Path, default=None)
    args = p.parse_args()

    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]

    t_start = time.monotonic()
    if not args.summarize_only:
        simroot_raw = args.simroot or os.environ.get("ROBOTWIN_ROOT")
        if not simroot_raw:
            raise SystemExit("Please pass --simroot or set ROBOTWIN_ROOT (or use --summarize-only).")
        simroot = Path(simroot_raw).expanduser().resolve()
        eval_script = Path(__file__).resolve().parent / "eval_client.py"
        sim_env = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")

        def _cmd(task: str) -> list[str]:
            return [
                str(args.sim_python),
                str(eval_script),
                "--simroot", str(simroot),
                "--task", task,
                "--setting", args.setting,
                "--perception", args.perception,
                "--methods", ",".join(methods),
                "--episodes", str(args.episodes),
                "--port", str(args.port),
                "--out-dir", str(out_dir),
            ]

        if args.parallel and len(tasks) > 1:
            procs = []
            for task in tasks:
                log_f = (out_dir / f"run_{task}_{args.setting}.log").open("w")
                procs.append((task, subprocess.Popen(_cmd(task), env=sim_env, stdout=log_f, stderr=subprocess.STDOUT), log_f))
            for task, proc, log_f in procs:
                rc = proc.wait()
                log_f.close()
                if rc != 0:
                    raise RuntimeError(f"Task {task} failed with exit code {rc}")
        else:
            for task in tasks:
                rc = subprocess.run(_cmd(task), env=sim_env).returncode
                if rc != 0:
                    raise RuntimeError(f"Task {task} failed with exit code {rc}")

    summary = aggregate_summary(
        out_dir,
        tasks,
        methods,
        setting=args.setting,
        episodes=args.episodes,
        perception=args.perception,
        elapsed_s=time.monotonic() - t_start,
    )
    suffix = "_rgbd" if args.perception == "rgbd" else ""
    sum_path = out_dir / f"robotwin_summary_{args.episodes}ep_{args.setting}{suffix}.json"
    sum_path.write_text(json.dumps(summary, indent=2) + "\n")
    if args.plot_out is not None:
        plot_robotwin_summary(summary, args.plot_out)

    print("\n=== ROBOTWIN 2.0 SUMMARY ===")
    for m in methods:
        ov = summary["overall"][m]
        ci = ov["wilson_ci95"]
        per_t = " | ".join(f"{t}={summary['tasks'][t]['methods'][m]['summary']['success_rate']:5.1f}%" for t in tasks)
        print(
            f"  {m:18s} | {per_t} | Mean={ov['mean_success_rate']:5.1f}% "
            f"[{ci[0]:.1f}, {ci[1]:.1f}] ({ov['total_successes']}/{ov['total_episodes']}) | dgn={ov['mean_dgn_ms']:.2f}ms"
        )
    if summary["paired_mcnemar"]:
        print("\n=== PAIRED EXACT MCNEMAR (HOLM-BONFERRONI) ===")
        for name, stat in summary["paired_mcnemar"].items():
            print(f"  {name:34s} | W/L={stat['wins']}/{stat['losses']} | p_raw={stat['p_raw']:.4g} | p_holm={stat['p_holm']:.4g}")


if __name__ == "__main__":
    main()
