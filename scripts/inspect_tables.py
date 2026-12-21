#!/usr/bin/env python3
"""Print formatted summary tables and check key diagnostics on CPU.

Reads only the committed manifests (``manifests/``) and derived evaluation
tables (``results/``). Requires no GPU, dataset images, or model weights.
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFESTS = ROOT / "manifests"
RESULTS = ROOT / "results"


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check_manifests() -> None:
    v2032 = load_csv(MANIFESTS / "vitonhd_cohort.csv")
    v300 = load_csv(MANIFESTS / "vitonhd_stratified_300.csv")
    dc300 = load_csv(MANIFESTS / "dresscode_300_upper.csv")
    c_all = Counter(r["group"] for r in v2032)
    c_sub = Counter(r["group"] for r in v300)
    untagged = sum(int(r["incomplete"]) for r in v2032)
    assert len(v2032) == 2032 and c_all == {"shorten": 331, "lengthen": 334, "remaining": 1367}
    assert untagged == 309 and len(v300) == 300 and c_sub == {"shorten": 100, "lengthen": 100, "remaining": 100}
    assert len(dc300) == 300 and all(r["category"] == "upper" for r in dc300)
    print("Manifests verified: VITON-HD (2,032 full / 300 subset) and Dress Code (300 upper-body).")


def print_table1() -> None:
    rows = load_csv(RESULTS / "table1_paired_changes.csv")
    assert len(rows) == 8
    print("\n=== Table 1: Paired Mean Changes (Seed 42, 95% Bootstrap CIs) ===")
    print(f"{'System':<10} {'Contrast':<25} {'Lower MAE (x1e3)':>26} {'Sleeve (pp)':>24}")
    print("-" * 89)
    for r in rows:
        mae = f"{float(r['lower_mae_x1000']):+.2f} [{float(r['lower_mae_ci_lo_x1000']):+.2f}, {float(r['lower_mae_ci_hi_x1000']):+.2f}]"
        slv = f"{float(r['sleeve_pp']):+.2f} [{float(r['sleeve_ci_lo_pp']):+.2f}, {float(r['sleeve_ci_hi_pp']):+.2f}]"
        star = "*" if r["n_requests"] == "300" else ""
        print(f"{r['system']:<10} {r['contrast'] + star:<25} {mae:>26} {slv:>24}")


def print_table2() -> None:
    rows = load_csv(RESULTS / "table2_joint_outcomes.csv")
    assert len(rows) == 2
    print("\n=== Table 2: Joint Request-Level Outcomes (n = 1,721) ===")
    print(f"{'System':<10} {'MAE down & Slv up':>18} {'MAE down & Same':>16} {'MAE down & Slv down':>20} {'Other':>8}")
    print("-" * 76)
    for r in rows:
        total = (
            int(r["mae_down_sleeve_up"])
            + int(r["mae_down_sleeve_same"])
            + int(r["mae_down_sleeve_down"])
            + int(r["other_mae"])
        )
        assert total == int(r["n_common"]) == 1721
        print(
            f"{r['system']:<10} {int(r['mae_down_sleeve_up']):>18,d} "
            f"{int(r['mae_down_sleeve_same']):>16,d} {int(r['mae_down_sleeve_down']):>20,d} "
            f"{int(r['other_mae']):>8,d}"
        )


def print_table3() -> None:
    rows = load_csv(RESULTS / "table3_product_distribution.csv")
    assert len(rows) == 17
    print("\n=== Table 3: Product Similarity & Distribution Measures (n = 2,032) ===")
    print(f"{'System':<10} {'Schedule':<20} {'CLIP':>10} {'FID':>10} {'KID (x1e3)':>12}")
    print("-" * 66)
    for r in rows:
        print(
            f"{r['system']:<10} {r['schedule']:<20} "
            f"{float(r['clip_mean']):>10.5f} {float(r['fid']):>10.3f} {float(r['kid_x1000']):>12.3f}"
        )


def print_table4() -> None:
    rows = load_csv(RESULTS / "table4_selective_policies.csv")
    assert len(rows) == 15
    print("\n=== Table 4: Selective Expansion Policies Relative to Original (n = 2,032) ===")
    print(f"{'System':<10} {'Rule':<20} {'m':>6} {'Delta MAE':>12} {'Delta Sleeve (pp)':>18}")
    print("-" * 70)
    for r in rows:
        print(
            f"{r['system']:<10} {r['rule']:<20} {int(r['m_early']):>6,d} "
            f"{float(r['delta_lower_mae']):>+12.5f} {float(r['delta_sleeve_pp']):>+18.2f}"
        )


def check_key_diagnostics() -> None:
    # 1. CatVTON high-noise step sensitivity (k=8 accounts for 84.17%; shift past 8 reduces by 75.94%)
    curves = load_csv(RESULTS / "catvton_timing_curves_300.csv")
    lookup = {
        (r["curve"], r["schedule"], r["metric"], r["stratum"]): float(r["delta_vs_original"])
        for r in curves
    }
    d_early17 = lookup[("duration", "Early (1-17)", "product_clip", "weighted")]
    d_k8 = lookup[("duration", "Initial (k=8)", "product_clip", "weighted")]
    d_s9 = lookup[("sliding", "Window (9-25)", "product_clip", "weighted")]
    share_k8 = d_k8 / d_early17
    drop_past_8 = 1.0 - (d_s9 / d_early17)
    assert abs(share_k8 - 0.8417) < 0.002, share_k8
    assert abs(drop_past_8 - 0.7594) < 0.002, drop_past_8

    # 2. Spatial localization around waistband (n=296)
    waist = {
        (r["system"], r["group"], r["schedule"], r["region"]): r
        for r in load_csv(RESULTS / "waistband_localization_296.csv")
    }
    idm_w = int(waist[("IDM-VTON", "all", "Early", "waist_inside_O")]["nearer_full"])
    cat_w = int(waist[("CatVTON", "all", "Early", "waist_inside_O")]["nearer_full"])
    assert idm_w == 96 and cat_w == 215

    # 3. Dress Code 300 replication
    dc = {
        (r["first_schedule"], r["second_schedule"], r["metric"]): r
        for r in load_csv(RESULTS / "dresscode_300_paired.csv")
    }
    dc_mae = dc[("Early", "Late", "lower")]
    dc_clip = dc[("Early", "Late", "clip")]
    assert int(dc_mae["improved_count"]) == 226 and int(dc_mae["n"]) == 289
    assert int(dc_mae['joint_lower_gain_and_clip_drop']) == 147

    # 4. Runtime overhead on RTX 4090 D
    rt = {
        (r["system"], r["schedule"], r["summary"]): r
        for r in load_csv(RESULTS / "runtime_memory_rtx4090d.csv")
    }
    idm_pct = float(rt[("IDM-VTON", "Early", "mean")]["paired_pct_latency"])
    cat_pct = float(rt[("CatVTON", "Early", "mean")]["paired_pct_latency"])
    assert abs(idm_pct - 1.20) < 0.02 and abs(cat_pct - 0.65) < 0.02

    print("\n=== Key Cross-Checked Diagnostics ===")
    print(f"  CatVTON k=8 share of Early CLIP drop : {share_k8 * 100:.2f}% ({d_k8:+.5f} / {d_early17:+.5f})")
    print(f"  CatVTON CLIP drop reduction past s=8 : {drop_past_8 * 100:.2f}% ({d_s9:+.5f} vs {d_early17:+.5f})")
    print(f"  Waist nearer Full (n=296, Early)     : CatVTON {cat_w}/296 ({cat_w/296*100:.1f}%) vs IDM-VTON {idm_w}/296 ({idm_w/296*100:.1f}%)")
    print(f"  Dress Code (Early - Late, n=289/300) : MAE {float(dc_mae['mean']):+.5f} ({float(dc_mae['improved_rate']):.1%} improved), CLIP {float(dc_clip['mean']):+.5f}, joint conflict {dc_mae['joint_lower_gain_and_clip_drop']}/{dc_mae['joint_n']} ({int(dc_mae['joint_lower_gain_and_clip_drop'])/int(dc_mae['joint_n']):.1%})")
    print(f"  Generation latency overhead (4090 D) : IDM-VTON +{idm_pct:.2f}%, CatVTON +{cat_pct:.2f}%")
    print("\nAll table checks passed.")


def main() -> None:
    check_manifests()
    print_table1()
    print_table2()
    print_table3()
    print_table4()
    check_key_diagnostics()


if __name__ == "__main__":
    main()
