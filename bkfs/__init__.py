"""BKFS-VLA: Bimanual Kinematic Flow Steering for frozen joint-space flow-matching VLAs."""
from __future__ import annotations

from .kinematics import (
    AlohaAgileXKinematics,
    ArmChainData,
    DualArmURDFKinematics,
    TorchDualArmKinematics,
)
from .stats import holm_bonferroni, paired_mcnemar_exact, wilson_ci
from .steering import (
    BKFSSteeringEngine,
    QuantileNormBridge,
    SteerSpec,
    flow_step_schedule,
    make_cosine_ramp,
    make_smooth_corridor,
)

__all__ = [
    "ArmChainData",
    "DualArmURDFKinematics",
    "AlohaAgileXKinematics",
    "TorchDualArmKinematics",
    "QuantileNormBridge",
    "SteerSpec",
    "BKFSSteeringEngine",
    "flow_step_schedule",
    "make_smooth_corridor",
    "make_cosine_ramp",
    "wilson_ci",
    "paired_mcnemar_exact",
    "holm_bonferroni",
]
__version__ = "0.1.0"
