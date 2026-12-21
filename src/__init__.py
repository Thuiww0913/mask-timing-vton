"""Inference-time mask timing and model-aware selective scheduling for diffusion VTON."""

__version__ = "1.0.0"

from .schedules import (
    CATVTON_SCHEDULES,
    IDMVTON_SCHEDULES,
    build_schedule,
    shared_prefix_length,
    switch_boundaries,
)
from .visual_trigger import (
    classify_transition_group,
    decide_schedule_from_predictions,
    decide_schedule_from_tags,
    forearm_long_sleeve_decision,
)
from .stats_bootstrap import (
    VITONHD_GROUP_COUNTS,
    fixed_random_draw_mask,
    paired_joint_counts,
    stratified_paired_bootstrap,
    uniform_expected_delta,
)

__all__ = [
    "__version__",
    "IDMVTON_SCHEDULES",
    "CATVTON_SCHEDULES",
    "build_schedule",
    "shared_prefix_length",
    "switch_boundaries",
    "classify_transition_group",
    "decide_schedule_from_tags",
    "decide_schedule_from_predictions",
    "forearm_long_sleeve_decision",
    "VITONHD_GROUP_COUNTS",
    "stratified_paired_bootstrap",
    "uniform_expected_delta",
    "fixed_random_draw_mask",
    "paired_joint_counts",
]
