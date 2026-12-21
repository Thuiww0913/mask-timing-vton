"""Stratified population-weighted paired bootstrap estimator (Section 3.5, Eq. 5)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np

# Exact VITON-HD unpaired test group counts used as fixed population weights (Eq. 5).
VITONHD_GROUP_COUNTS: Dict[str, int] = {
    "shorten": 331,
    "lengthen": 334,
    "remaining": 1367,
}
VITONHD_TOTAL = sum(VITONHD_GROUP_COUNTS.values())  # 2032


@dataclass(frozen=True)
class BootstrapRow:
    """Summary statistics for one stratum or the population-weighted total."""

    stratum: str
    n: int
    mean_first: float
    delta: float
    ci_lo: float
    ci_hi: float


def stratified_paired_bootstrap(
    groups: Sequence[str],
    values_first: Sequence[float],
    values_second: Sequence[float],
    group_weights: Mapping[str, int] = VITONHD_GROUP_COUNTS,
    n_draws: int = 5000,
    seed: int = 18122026,
) -> Dict[str, BootstrapRow]:
    """Compute stratified population-weighted paired differences and 95% CIs (Eq. 5).

    Resamples paired request-level differences ``d_i = x_i - y_i`` with
    replacement within each stratum and combines stratum means using fixed
    population weights ``n_g / sum(n_g)``.
    """
    g_arr = np.asarray(groups, dtype=object)
    x_arr = np.asarray(values_first, dtype=np.float64)
    y_arr = np.asarray(values_second, dtype=np.float64)
    if not (len(g_arr) == len(x_arr) == len(y_arr)):
        raise ValueError("groups, values_first, and values_second must share length")

    total_weight = float(sum(group_weights.values()))
    rng = np.random.default_rng(seed)

    results: Dict[str, BootstrapRow] = {}
    weighted_draws = np.zeros(n_draws, dtype=np.float64)
    weighted_delta = 0.0
    weighted_first = 0.0
    total_valid = 0

    for name, weight in group_weights.items():
        keep = (g_arr == name) & np.isfinite(x_arr) & np.isfinite(y_arr)
        xv = x_arr[keep]
        diff = xv - y_arr[keep]
        n = int(len(diff))
        if n == 0:
            raise ValueError(f"No valid paired observations in stratum {name!r}")

        # Chunked drawing matches the memory-bounded bootstrap loop used in evaluation.
        chunk = 200
        parts = []
        remaining = n_draws
        while remaining > 0:
            step = min(chunk, remaining)
            parts.append(rng.choice(diff, size=(step, n), replace=True).mean(axis=1))
            remaining -= step
        draws = np.concatenate(parts)
        lo, hi = np.percentile(draws, [2.5, 97.5])
        results[name] = BootstrapRow(
            stratum=name,
            n=n,
            mean_first=float(xv.mean()),
            delta=float(diff.mean()),
            ci_lo=float(lo),
            ci_hi=float(hi),
        )

        w_frac = float(weight) / total_weight
        weighted_delta += w_frac * float(diff.mean())
        weighted_first += w_frac * float(xv.mean())
        weighted_draws += w_frac * draws
        total_valid += n

    w_lo, w_hi = np.percentile(weighted_draws, [2.5, 97.5])
    results["weighted"] = BootstrapRow(
        stratum="weighted",
        n=total_valid,
        mean_first=weighted_first,
        delta=weighted_delta,
        ci_lo=float(w_lo),
        ci_hi=float(w_hi),
    )
    return results


def uniform_expected_delta(
    always_early_delta: float, m_early: int, n_total: int = VITONHD_TOTAL
) -> float:
    """Expected paired change under uniform random activation of ``m_early`` requests."""
    if not (0 <= m_early <= n_total):
        raise ValueError(f"m_early={m_early} out of range [0, {n_total}]")
    return float(always_early_delta) * (float(m_early) / float(n_total))


def fixed_random_draw_mask(
    n_total: int, m_early: int, seed: int = 18122026
) -> np.ndarray:
    """Deterministic matched-frequency random draw mask (Table 3 & Table 4)."""
    if not (0 <= m_early <= n_total):
        raise ValueError(f"m_early={m_early} out of range [0, {n_total}]")
    mask = np.zeros(n_total, dtype=bool)
    chosen = np.random.default_rng(seed).choice(n_total, size=m_early, replace=False)
    mask[chosen] = True
    return mask


def paired_joint_counts(
    mae_delta: Sequence[float], sleeve_delta: Sequence[float]
) -> Dict[str, int]:
    """Count joint request-level preservation and sleeve outcomes (Table 2).

    ``mae_delta < 0`` denotes reduced lower-garment error (improved preservation).
    """
    dm = np.asarray(mae_delta, dtype=np.float64)
    ds = np.asarray(sleeve_delta, dtype=np.float64)
    keep = np.isfinite(dm) & np.isfinite(ds)
    dm = dm[keep]
    ds = ds[keep]

    mae_improved = dm < 0.0
    return {
        "n_common": int(len(dm)),
        "mae_down_sleeve_up": int((mae_improved & (ds > 0.0)).sum()),
        "mae_down_sleeve_same": int((mae_improved & (ds == 0.0)).sum()),
        "mae_down_sleeve_down": int((mae_improved & (ds < 0.0)).sum()),
        "other_mae": int((~mae_improved).sum()),
    }
