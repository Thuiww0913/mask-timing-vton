"""Mask pair construction (O, R) for VITON-HD and Dress Code (Section 3.1 & 3.3).

Both builders enforce strict spatial inclusion ``O <= R`` so that the added
region ``R \\ O`` is always well-defined and shared across compared pipelines.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - optional fallback for minimal CPU tests
    cv2 = None

# LIP taxonomy upper-clothing labels used in VITON-HD image-parse-v3.
LIP_UPPER_LABELS = (5, 6, 7)

# SCHP-ATR taxonomy upper-clothing and arm labels used in Dress Code expansion.
ATR_UPPER_LABELS = (4, 7)
ATR_ARM_LABELS = (14, 15)


def select_primary_person(openpose_doc: Mapping[str, Any]) -> Dict[str, list[float]]:
    """Select the OpenPose detection with highest summed confidence at body points 1..7."""
    candidates = openpose_doc.get("people", [])
    if candidates:
        chosen = max(
            candidates,
            key=lambda q: sum(q["pose_keypoints_2d"][3 * j + 2] for j in range(1, 8)),
        )
    else:
        chosen = {}

    out: Dict[str, list[float]] = {}
    for key_out, key_in in (
        ("body", "pose_keypoints_2d"),
        ("left", "hand_left_keypoints_2d"),
        ("right", "hand_right_keypoints_2d"),
    ):
        vals = list(chosen.get(key_in, []))
        expected_len = 75 if key_out == "body" else 63
        if len(vals) not in (0, expected_len):
            raise ValueError(f"Unexpected {key_in} length: {len(vals)}")
        if not all(math.isfinite(v) for v in vals) or not all(v >= 0 for v in vals[2::3]):
            raise ValueError(f"Invalid keypoint values in {key_in}")
        out[key_out] = vals
    return out


def _draw_convex_hull(canvas: np.ndarray, points: np.ndarray) -> None:
    if cv2 is not None:
        cv2.fillConvexPoly(canvas, cv2.convexHull(points), 255)
        return
    # Pure-Python monotonic chain fallback when OpenCV is absent.
    pts = sorted({(int(x), int(y)) for x, y in points})
    if len(pts) < 3:
        return

    def cross(o: Tuple[int, int], a: Tuple[int, int], b: Tuple[int, int]) -> int:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[Tuple[int, int]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[Tuple[int, int]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    img = Image.fromarray(canvas, mode="L")
    ImageDraw.Draw(img).polygon(hull, fill=255)
    canvas[:, :] = np.asarray(img)


def _draw_line(
    canvas: np.ndarray, pt1: Tuple[int, int], pt2: Tuple[int, int], thickness: int
) -> None:
    if cv2 is not None:
        cv2.line(canvas, pt1, pt2, 255, thickness)
        return
    img = Image.fromarray(canvas, mode="L")
    ImageDraw.Draw(img).line([pt1, pt2], fill=255, width=thickness)
    canvas[:, :] = np.asarray(img)


def build_vitonhd_mask_pair(
    original_mask: Image.Image | np.ndarray,
    lip_parse: Image.Image | np.ndarray,
    pose: Mapping[str, Sequence[float]],
    confidence_threshold: float = 0.16,
    span_bounds: Tuple[float, float] = (125.0, 420.0),
    fallback_span: float = 230.0,
    forearm_ext_ratio: float = 0.22,
    pad_ratio: float = 0.055,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct the paired masks ``(O, R)`` for a 768x1024 VITON-HD source image.

    Follows Section 3.1 ("Mask construction"):
    - ``O`` thresholds the supplied clothing-agnostic mask above 127.
    - Upper-clothing pixels use LIP labels ``{5, 6, 7}``.
    - Hand anchors use the convex hull when at least 4 valid hand landmarks are
      present (confidence >= 0.16 and inside the frame), otherwise extending the
      elbow-to-wrist forearm segment past the wrist by ``0.22 * s`` where ``s``
      is the shoulder span clipped to ``[125, 420]`` px (fallback ``230`` px).
    - The bounding box of upper clothing and hand anchors is padded by
      ``floor(0.055 * s)`` px on each side, clipped to frame bounds, and unioned
      with ``O``.
    """
    if isinstance(original_mask, Image.Image):
        o = np.asarray(original_mask.convert("L")) > 127
    else:
        arr = np.asarray(original_mask)
        o = arr if arr.dtype == bool else arr > 127

    src = np.asarray(lip_parse)
    if src.shape != o.shape:
        raise ValueError(f"Parse shape {src.shape} does not match mask shape {o.shape}")
    if src.size and int(src.max()) > 19:
        raise ValueError(f"Expected LIP parse labels in [0, 19], got max={int(src.max())}")

    height, width = o.shape
    body = np.asarray(pose.get("body", []), dtype=np.float64).reshape(-1, 3)
    if len(body) != 25:
        body = np.zeros((25, 3), dtype=np.float64)

    def is_valid(pt: np.ndarray) -> bool:
        return bool(
            pt[2] >= confidence_threshold and 0 <= pt[0] < width and 0 <= pt[1] < height
        )

    def to_xy(pt: np.ndarray) -> Tuple[int, int]:
        return (int(np.rint(pt[0])), int(np.rint(pt[1])))

    if is_valid(body[2]) and is_valid(body[5]):
        span = float(
            np.clip(
                np.linalg.norm(body[2, :2] - body[5, :2]),
                span_bounds[0],
                span_bounds[1],
            )
        )
    else:
        span = float(fallback_span)

    hand_canvas = np.zeros(o.shape, dtype=np.uint8)
    for elbow_idx, wrist_idx, side in ((3, 4, "right"), (6, 7, "left")):
        elbow = body[elbow_idx]
        wrist = body[wrist_idx]
        hand_pts = np.asarray(pose.get(side, []), dtype=np.float64).reshape(-1, 3)
        if len(hand_pts) and is_valid(hand_pts[0]):
            wrist = hand_pts[0]
        valid_pts = np.asarray([to_xy(p) for p in hand_pts if is_valid(p)], dtype=np.int32)
        if len(valid_pts) >= 4:
            _draw_convex_hull(hand_canvas, valid_pts)
        elif is_valid(wrist) and is_valid(elbow):
            vec = wrist[:2] - elbow[:2]
            end = wrist[:2] + vec / max(float(np.linalg.norm(vec)), 1.0) * span * forearm_ext_ratio
            _draw_line(
                hand_canvas,
                to_xy(wrist),
                to_xy(end),
                max(9, int(0.12 * span)),
            )

    r = o.copy()
    ys, xs = np.where(np.isin(src, LIP_UPPER_LABELS) | (hand_canvas > 0))
    if len(xs):
        pad = int(pad_ratio * span)
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(height, int(ys.max()) + pad + 1)
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(width, int(xs.max()) + pad + 1)
        r[y0:y1, x0:x1] = True

    if (o & ~r).any():
        raise AssertionError("Mask inclusion violated: O is not a subset of R")
    return o, r


def build_dresscode_mask_pair(
    original_mask: Image.Image | np.ndarray,
    atr_parse: Image.Image | np.ndarray,
    pad_ratio: float = 0.055,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct ``(O, R)`` for a Dress Code upper-body image from SCHP-ATR labels.

    Follows Section 3.3: forms the axis-aligned bounding box around ATR upper
    clothing ``{4, 7}`` union arms ``{14, 15}``, pads by
    ``max(1, int(0.055 * box_width))`` on each side, and takes the union with
    ``O = (mask > 127)``.
    """
    if isinstance(original_mask, Image.Image):
        o = np.asarray(original_mask.convert("L")) > 127
    else:
        arr = np.asarray(original_mask)
        o = arr if arr.dtype == bool else arr > 127

    labels = np.asarray(atr_parse)
    if labels.shape != o.shape:
        raise ValueError(f"ATR shape {labels.shape} does not match mask shape {o.shape}")

    height, width = o.shape
    upper_and_arms = np.isin(labels, ATR_UPPER_LABELS) | np.isin(labels, ATR_ARM_LABELS)
    ys, xs = np.where(upper_and_arms)
    if len(xs) == 0:
        raise ValueError("Empty SCHP-ATR upper-clothing and arm union")

    box_width = int(xs.max()) - int(xs.min()) + 1
    pad = max(1, int(pad_ratio * box_width))
    r = o.copy()
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(height, int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(width, int(xs.max()) + pad + 1)
    r[y0:y1, x0:x1] = True

    if ((o | upper_and_arms) & ~r).any():
        raise AssertionError("Mask inclusion violated for Dress Code expansion")
    return o, r


def mask_to_pil(mask_bool: np.ndarray) -> Image.Image:
    """Convert a boolean mask array to an 8-bit grayscale PIL image (0 / 255)."""
    return Image.fromarray(mask_bool.astype(np.uint8) * 255, mode="L")
