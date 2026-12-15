"""Pure-CPU unit tests for Wilson CI, exact paired McNemar, and Holm-Bonferroni statistics."""
from __future__ import annotations

import json
from pathlib import Path

from bkfs.stats import holm_bonferroni, paired_mcnemar_exact, wilson_ci


def test_wilson_ci_bounds():
    lo, hi = wilson_ci(81, 150)
    assert abs(lo - 46.0) <= 0.1
    assert abs(hi - 61.8) <= 0.1
    assert wilson_ci(0, 0) == (0.0, 0.0)


def test_paired_mcnemar_and_holm_match_curated_robotwin_summary():
    repo = Path(__file__).resolve().parents[1]
    data = json.loads((repo / "results/robotwin_50ep_demo_randomized.json").read_text())
    bkfs_res = []
    unst_res = []
    for task in ("lift_pot", "handover_block", "stack_blocks_two"):
        bkfs_res.extend(ep["success"] for ep in data["tasks"][task]["methods"]["bkfs"]["episodes"])
        unst_res.extend(ep["success"] for ep in data["tasks"][task]["methods"]["unsteered"]["episodes"])

    mc = paired_mcnemar_exact(bkfs_res, unst_res)
    assert mc["wins"] == 42 and mc["losses"] == 11
    assert mc["p_raw"] < 1e-4

    adj = holm_bonferroni([mc["p_raw"], 0.041, 0.035])
    assert adj[0] < 1e-4
    assert 0.06 < adj[1] < 0.08
    assert 0.06 < adj[2] < 0.08
