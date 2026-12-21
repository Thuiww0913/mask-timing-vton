"""Step-indexed mask expansion schedules (Eq. 1 and Fig. 2b).

Each schedule is represented as a length-T string over ``{'O', 'R'}``, where:
- ``'O'`` supplies the original clothing-agnostic mask pair ``q(O)``.
- ``'R'`` supplies the expanded mask pair ``q(R)``.

Denoising calls are 1-indexed in sampling order (``t = 1, ..., T``), matching
Eq. (1): ``M_t(a, k) = R`` if ``a <= t < a + k`` else ``O``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ScheduleSpec:
    """Declarative specification for a contiguous mask-expansion window."""

    name: str
    total_steps: int
    start_step: int
    duration: int

    @property
    def sequence(self) -> str:
        return build_schedule(self.total_steps, self.start_step, self.duration)

    @property
    def end_step(self) -> int:
        if self.duration <= 0:
            return 0
        return self.start_step + self.duration - 1


def build_schedule(total_steps: int, start_step: int, duration: int) -> str:
    """Construct the length-T schedule string M_t(a, k) from Eq. (1).

    Parameters
    ----------
    total_steps:
        Total denoising calls T (30 for IDM-VTON, 50 for CatVTON).
    start_step:
        1-indexed start call ``a``. Ignored when ``duration == 0``.
    duration:
        Number of expanded calls ``k`` (``0 <= k <= total_steps``).
    """
    if total_steps <= 0:
        raise ValueError(f"total_steps must be positive, got {total_steps}")
    if not (0 <= duration <= total_steps):
        raise ValueError(f"duration must be in [0, {total_steps}], got {duration}")
    if duration == 0:
        return "O" * total_steps
    if not (1 <= start_step <= total_steps - duration + 1):
        raise ValueError(
            f"Window [{start_step}, {start_step + duration - 1}] exceeds 1..{total_steps}"
        )
    return "".join(
        "R" if start_step <= t < start_step + duration else "O"
        for t in range(1, total_steps + 1)
    )


def switch_boundaries(schedule: str) -> List[int]:
    """Return 1-indexed call numbers where the supplied mask changes."""
    if not schedule or set(schedule) - {"O", "R"}:
        raise ValueError("schedule must be a non-empty string over {'O', 'R'}")
    return [i + 1 for i in range(1, len(schedule)) if schedule[i] != schedule[i - 1]]


def shared_prefix_length(schedule_a: str, schedule_b: str) -> int:
    """Return the number of leading calls where two schedules coincide."""
    if len(schedule_a) != len(schedule_b):
        raise ValueError("schedules must have identical length")
    return next(
        (i for i, (a, b) in enumerate(zip(schedule_a, schedule_b)) if a != b),
        len(schedule_a),
    )


# Exact named schedules evaluated in the manuscript (Fig. 2b, Fig. 4, Fig. 5).
IDMVTON_SCHEDULES: Dict[str, ScheduleSpec] = {
    "Original": ScheduleSpec("Original", 30, 1, 0),
    "Early": ScheduleSpec("Early", 30, 1, 10),
    "Middle": ScheduleSpec("Middle", 30, 11, 10),
    "Late": ScheduleSpec("Late", 30, 21, 10),
    "Inner early": ScheduleSpec("Inner early", 30, 2, 10),
    "Inner late": ScheduleSpec("Inner late", 30, 20, 10),
    "Full": ScheduleSpec("Full", 30, 1, 30),
    # 10-step sliding windows (Fig. 4b)
    "Slide 1-10": ScheduleSpec("Slide 1-10", 30, 1, 10),
    "Slide 6-15": ScheduleSpec("Slide 6-15", 30, 6, 10),
    "Slide 11-20": ScheduleSpec("Slide 11-20", 30, 11, 10),
    "Slide 16-25": ScheduleSpec("Slide 16-25", 30, 16, 10),
    "Slide 21-30": ScheduleSpec("Slide 21-30", 30, 21, 10),
    # Initial-duration sweep k in {0, 5, 10, 15, 20, 30} (Fig. 4c)
    "Initial k=0": ScheduleSpec("Initial k=0", 30, 1, 0),
    "Initial k=5": ScheduleSpec("Initial k=5", 30, 1, 5),
    "Initial k=10": ScheduleSpec("Initial k=10", 30, 1, 10),
    "Initial k=15": ScheduleSpec("Initial k=15", 30, 1, 15),
    "Initial k=20": ScheduleSpec("Initial k=20", 30, 1, 20),
    "Initial k=30": ScheduleSpec("Initial k=30", 30, 1, 30),
}

CATVTON_SCHEDULES: Dict[str, ScheduleSpec] = {
    "Original": ScheduleSpec("Original", 50, 1, 0),
    "Early": ScheduleSpec("Early", 50, 1, 17),
    "Middle": ScheduleSpec("Middle", 50, 17, 17),
    "Late": ScheduleSpec("Late", 50, 34, 17),
    "Inner early": ScheduleSpec("Inner early", 50, 2, 17),
    "Inner late": ScheduleSpec("Inner late", 50, 33, 17),
    "Full": ScheduleSpec("Full", 50, 1, 50),
    # 17-step sliding windows (Fig. 5a)
    "Slide 1-17": ScheduleSpec("Slide 1-17", 50, 1, 17),
    "Slide 9-25": ScheduleSpec("Slide 9-25", 50, 9, 17),
    "Slide 17-33": ScheduleSpec("Slide 17-33", 50, 17, 17),
    "Slide 26-42": ScheduleSpec("Slide 26-42", 50, 26, 17),
    "Slide 34-50": ScheduleSpec("Slide 34-50", 50, 34, 17),
    # Initial-duration sweep k in {0, 8, 17, 25, 34, 50} (Fig. 5b)
    "Initial k=0": ScheduleSpec("Initial k=0", 50, 1, 0),
    "Initial k=8": ScheduleSpec("Initial k=8", 50, 1, 8),
    "Initial k=17": ScheduleSpec("Initial k=17", 50, 1, 17),
    "Initial k=25": ScheduleSpec("Initial k=25", 50, 1, 25),
    "Initial k=34": ScheduleSpec("Initial k=34", 50, 1, 34),
    "Initial k=50": ScheduleSpec("Initial k=50", 50, 1, 50),
}
