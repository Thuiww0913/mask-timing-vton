"""Unit tests for mask scheduling, mask builders, visual trigger, metrics, and statistics.

Runs completely on CPU without external model weights or dataset images.
"""

from __future__ import annotations

import csv
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.mask_builder import (
    build_dresscode_mask_pair,
    build_vitonhd_mask_pair,
    mask_to_pil,
    select_primary_person,
)
from src.metrics import (
    compute_arm_bands,
    compute_lower_garment_mae,
    compute_reference_bias,
    compute_sleeve_coverage,
    compute_source_garment_roi,
    compute_waistband_regions,
    pad_to_clip_canvas,
)
from src.paired_switching import apply_step_end_switch, is_dual_schedule
from src.schedules import (
    CATVTON_SCHEDULES,
    IDMVTON_SCHEDULES,
    build_schedule,
    shared_prefix_length,
    switch_boundaries,
)
from src.stats_bootstrap import (
    fixed_random_draw_mask,
    paired_joint_counts,
    stratified_paired_bootstrap,
    uniform_expected_delta,
)
from src.visual_trigger import (
    classify_transition_group,
    decide_schedule_from_predictions,
    decide_schedule_from_tags,
    forearm_long_sleeve_decision,
)


def _synthetic_pose(span: float = 200.0) -> dict[str, list[float]]:
    body = np.zeros((25, 3), dtype=np.float64)
    # Neck (1), RShoulder (2), RElbow (3), RWrist (4), LShoulder (5), LElbow (6), LWrist (7)
    cx = 384.0
    body[1] = [cx, 200.0, 0.9]
    body[2] = [cx - span / 2.0, 220.0, 0.9]
    body[3] = [cx - span / 2.0 - 20.0, 360.0, 0.9]
    body[4] = [cx - span / 2.0 - 30.0, 500.0, 0.9]
    body[5] = [cx + span / 2.0, 220.0, 0.9]
    body[6] = [cx + span / 2.0 + 20.0, 360.0, 0.9]
    body[7] = [cx + span / 2.0 + 30.0, 500.0, 0.9]
    return {"body": body.flatten().tolist(), "left": [], "right": []}


class TestSchedules(unittest.TestCase):
    def test_idm_named_schedules(self) -> None:
        self.assertEqual(IDMVTON_SCHEDULES["Original"].sequence, "O" * 30)
        self.assertEqual(IDMVTON_SCHEDULES["Early"].sequence, "R" * 10 + "O" * 20)
        self.assertEqual(IDMVTON_SCHEDULES["Middle"].sequence, "O" * 10 + "R" * 10 + "O" * 10)
        self.assertEqual(IDMVTON_SCHEDULES["Late"].sequence, "O" * 20 + "R" * 10)
        self.assertEqual(IDMVTON_SCHEDULES["Inner early"].sequence, "O" + "R" * 10 + "O" * 19)
        self.assertEqual(IDMVTON_SCHEDULES["Inner late"].sequence, "O" * 19 + "R" * 10 + "O")
        self.assertEqual(IDMVTON_SCHEDULES["Full"].sequence, "R" * 30)

        # Matched endpoints for inner windows
        for name in ("Inner early", "Inner late"):
            seq = IDMVTON_SCHEDULES[name].sequence
            self.assertEqual(seq[0], "O")
            self.assertEqual(seq[-1], "O")
            self.assertEqual(seq.count("R"), 10)
            self.assertEqual(len(switch_boundaries(seq)), 2)

    def test_catvton_named_schedules(self) -> None:
        self.assertEqual(CATVTON_SCHEDULES["Early"].sequence.count("R"), 17)
        self.assertEqual(CATVTON_SCHEDULES["Late"].sequence.count("R"), 17)
        self.assertEqual(switch_boundaries(CATVTON_SCHEDULES["Early"].sequence), [18])
        self.assertEqual(switch_boundaries(CATVTON_SCHEDULES["Late"].sequence), [34])
        self.assertEqual(switch_boundaries(CATVTON_SCHEDULES["Inner early"].sequence), [2, 19])
        self.assertEqual(switch_boundaries(CATVTON_SCHEDULES["Inner late"].sequence), [33, 50])
        self.assertEqual(
            shared_prefix_length(
                CATVTON_SCHEDULES["Original"].sequence,
                CATVTON_SCHEDULES["Late"].sequence,
            ),
            33,
        )

    def test_invalid_schedule_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_schedule(30, 25, 10)


class TestMaskBuilders(unittest.TestCase):
    def test_select_primary_person(self) -> None:
        weak = {"pose_keypoints_2d": [0.0, 0.0, 0.1] * 25}
        strong = {"pose_keypoints_2d": [100.0, 100.0, 0.9] * 25}
        chosen = select_primary_person({"people": [weak, strong]})
        self.assertEqual(len(chosen["body"]), 75)
        self.assertAlmostEqual(chosen["body"][2], 0.9)

    def test_vitonhd_mask_inclusion_and_expansion(self) -> None:
        h, w = 1024, 768
        orig = np.zeros((h, w), dtype=np.uint8)
        orig[220:540, 290:480] = 255
        lip = np.zeros((h, w), dtype=np.uint8)
        lip[220:520, 280:490] = 5  # LIP upper-clothes
        pose = _synthetic_pose(span=200.0)

        o, r = build_vitonhd_mask_pair(orig, lip, pose)
        self.assertFalse((o & ~r).any())
        self.assertGreater(int(r.sum()), int(o.sum()))
        pil = mask_to_pil(r)
        self.assertEqual(pil.size, (w, h))
        self.assertEqual(pil.mode, "L")

    def test_dresscode_mask_inclusion(self) -> None:
        h, w = 1024, 768
        orig = np.zeros((h, w), dtype=np.uint8)
        orig[250:550, 300:460] = 255
        atr = np.zeros((h, w), dtype=np.uint8)
        atr[240:560, 270:490] = 4  # upper clothes
        atr[280:520, 230:270] = 14  # left arm

        o, r = build_dresscode_mask_pair(orig, atr)
        self.assertFalse((o & ~r).any())
        self.assertFalse((np.isin(atr, (4, 7, 14, 15)) & ~r).any())
        self.assertGreater(int(r.sum()), int(o.sum()))


class TestPairedSwitching(unittest.TestCase):
    def test_step_end_callback_transitions(self) -> None:
        seq = IDMVTON_SCHEDULES["Inner early"].sequence  # O, R*10 (idx 1..10), O*19
        self.assertTrue(is_dual_schedule(seq, masks_identical=False))
        self.assertFalse(is_dual_schedule(seq, masks_identical=True))
        self.assertFalse(is_dual_schedule("O" * 30, masks_identical=False))

        pairs = {"O": ("mask_O", "lat_O"), "R": ("mask_R", "lat_R")}
        cur = {"mask": "mask_O", "masked_image_latents": "lat_O"}
        observed = []
        for idx in range(30):
            observed.append("O" if cur["mask"] == "mask_O" else "R")
            cur = apply_step_end_switch(seq, idx, cur, pairs, masks_identical=False)
        self.assertEqual("".join(observed), seq)


class TestVisualTriggerAndRules(unittest.TestCase):
    def test_tag_routing(self) -> None:
        self.assertEqual(classify_transition_group("Long Sleeve", "Short Sleeve"), "shorten")
        self.assertEqual(classify_transition_group("Sleeveless", "Long Sleeve"), "lengthen")
        self.assertEqual(classify_transition_group("Short Sleeve", "Sleeveless"), "remaining")
        self.assertEqual(classify_transition_group("Long Sleeve", None), "remaining")

        self.assertEqual(decide_schedule_from_tags("IDM-VTON", "Long Sleeve", "Short Sleeve"), "Early")
        self.assertEqual(decide_schedule_from_tags("CatVTON", "Long Sleeve", "Short Sleeve"), "Original")
        self.assertEqual(decide_schedule_from_tags("CatVTON", "Short Sleeve", "Long Sleeve"), "Early")
        self.assertEqual(decide_schedule_from_tags("IDM-VTON", "Short Sleeve", "Sleeveless"), "Original")

    def test_auto_prediction_routing(self) -> None:
        self.assertEqual(decide_schedule_from_predictions("IDM-VTON", True, False), "Early")
        self.assertEqual(decide_schedule_from_predictions("IDM-VTON", False, True), "Early")
        self.assertEqual(decide_schedule_from_predictions("IDM-VTON", True, True), "Original")

        self.assertEqual(decide_schedule_from_predictions("CatVTON", True, False), "Original")
        self.assertEqual(decide_schedule_from_predictions("CatVTON", False, True), "Early")
        self.assertEqual(decide_schedule_from_predictions("CatVTON", False, False), "Original")

    def test_forearm_midpoint_decision(self) -> None:
        fore = np.zeros((10, 10), dtype=bool)
        fore[2:6, 2:6] = True  # 16 px
        atr = np.full((10, 10), 14, dtype=np.uint8)  # exposed arm
        atr[2:4, 2:6] = 4  # 8 upper-clothes px -> exact 0.5 midpoint
        is_long, num, den = forearm_long_sleeve_decision(atr, fore)
        self.assertTrue(is_long)
        self.assertEqual((num, den), (8, 16))

        atr[2, 2] = 14  # 7 / 16 < 0.5
        is_long2, num2, den2 = forearm_long_sleeve_decision(atr, fore)
        self.assertFalse(is_long2)
        self.assertEqual((num2, den2), (7, 16))

        empty_atr = np.zeros((10, 10), dtype=np.uint8)
        is_long3, num3, den3 = forearm_long_sleeve_decision(empty_atr, fore)
        self.assertIsNone(is_long3)
        self.assertEqual((num3, den3), (0, 0))


class TestMetricsAndStats(unittest.TestCase):
    def test_regional_metrics_and_waistband(self) -> None:
        h, w = 1024, 768
        src_atr = np.zeros((h, w), dtype=np.uint8)
        src_atr[550:900, 260:500] = 6  # trousers
        src_atr[240:540, 260:500] = 4  # upper clothes
        src_atr[350:520, 220:280] = 14  # arm

        src_rgb = np.full((h, w, 3), 100, dtype=np.uint8)
        out_o = np.full((h, w, 3), 100, dtype=np.uint8)
        out_r = np.full((h, w, 3), 200, dtype=np.uint8)
        out_early = out_o.copy()

        mask_o = np.zeros((h, w), dtype=bool)
        mask_o[200:600, 240:520] = True
        mask_r = np.zeros((h, w), dtype=bool)
        mask_r[200:750, 220:540] = True

        waist, added, y0 = compute_waistband_regions(src_atr, mask_o, mask_r)
        self.assertIsNotNone(y0)
        self.assertTrue(waist.any())
        self.assertTrue(added.any())
        self.assertFalse((waist & added).any())

        # Make Early match Full inside waist while keeping Original in added lower region
        out_early[waist] = 190
        bias_w = compute_reference_bias(out_early, out_o, out_r, waist)
        bias_a = compute_reference_bias(out_early, out_o, out_r, added)
        self.assertIsNotNone(bias_w)
        self.assertIsNotNone(bias_a)
        assert bias_w is not None and bias_a is not None
        self.assertGreater(bias_w[0], 0.0)  # closer to Full at waist
        self.assertLess(bias_a[0], 0.0)  # closer to Original in added lower region

        mae_o = compute_lower_garment_mae(src_rgb, out_o, src_atr)
        mae_r = compute_lower_garment_mae(src_rgb, out_r, src_atr)
        self.assertAlmostEqual(mae_o or 0.0, 0.0)
        self.assertAlmostEqual(mae_r or 0.0, 100.0 / 255.0, places=5)

    def test_sleeve_coverage_and_roi(self) -> None:
        h, w = 1024, 768
        pose = _synthetic_pose(span=200.0)
        upper_arm, forearm, _ = compute_arm_bands(pose, (h, w))
        self.assertTrue(upper_arm.any() and forearm.any())

        src_atr = np.zeros((h, w), dtype=np.uint8)
        src_atr[upper_arm | forearm] = 14
        out_atr = np.zeros((h, w), dtype=np.uint8)
        out_atr[upper_arm | forearm] = 4

        cov_long = compute_sleeve_coverage(out_atr, src_atr, pose, "Long Sleeve")
        cov_short = compute_sleeve_coverage(out_atr, src_atr, pose, "Short Sleeve")
        self.assertAlmostEqual(cov_long or 0.0, 1.0)
        self.assertAlmostEqual(cov_short or 0.0, 0.0)

        parse_small = np.zeros((512, 384), dtype=np.uint8)
        self.assertEqual(compute_source_garment_roi(parse_small), (90, 130, 294, 335))
        parse_small[100:300, 120:260] = 5
        roi = compute_source_garment_roi(parse_small)
        self.assertLess(roi[0], roi[2])
        self.assertLess(roi[1], roi[3])

        canvas = pad_to_clip_canvas(Image.new("RGB", (100, 200), (10, 20, 30)))
        self.assertEqual(canvas.size, (224, 224))

    def test_stratified_bootstrap_and_uniform_baselines(self) -> None:
        groups = ["shorten"] * 10 + ["lengthen"] * 10 + ["remaining"] * 10
        y = np.zeros(30)
        x = np.array([1.0] * 10 + [2.0] * 10 + [0.0] * 10)
        res = stratified_paired_bootstrap(groups, x, y, n_draws=1000, seed=18122026)
        expected = (331 * 1.0 + 334 * 2.0 + 1367 * 0.0) / 2032.0
        self.assertAlmostEqual(res["weighted"].delta, expected, places=12)

        self.assertAlmostEqual(uniform_expected_delta(1.42, 665, 2032), 1.42 * 665 / 2032)
        mask = fixed_random_draw_mask(2032, 914, seed=18122026)
        self.assertEqual(int(mask.sum()), 914)

        joint = paired_joint_counts([-0.01, -0.02, -0.03, 0.01], [0.5, 0.0, -0.5, 0.2])
        self.assertEqual(
            joint,
            {
                "n_common": 4,
                "mae_down_sleeve_up": 1,
                "mae_down_sleeve_same": 1,
                "mae_down_sleeve_down": 1,
                "other_mae": 1,
            },
        )


class TestCommittedArtifacts(unittest.TestCase):
    def test_table4_uniform_consistency(self) -> None:
        with (REPO_ROOT / "results/table4_selective_policies.csv").open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        by_key = {(r["system"], r["rule"]): r for r in rows}
        for system, m in [("IDM-VTON", 665), ("IDM-VTON", 914), ("CatVTON", 665), ("CatVTON", 334), ("CatVTON", 523)]:
            always_mae = float(by_key[(system, "Always Early")]["delta_lower_mae"])
            always_slv = float(by_key[(system, "Always Early")]["delta_sleeve_pp"])
            unif = by_key[(system, f"Uniform (m={m})")]
            self.assertAlmostEqual(
                float(unif["delta_lower_mae"]),
                uniform_expected_delta(always_mae, m, 2032),
                places=4,
            )
            self.assertAlmostEqual(
                float(unif["delta_sleeve_pp"]),
                uniform_expected_delta(always_slv, m, 2032),
                places=1,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
