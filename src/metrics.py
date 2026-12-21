"""Regional preservation, sleeve coverage, product CLIP, and waistband metrics.

Implements the exact definitions from Sections 3.4 and 5.1:
- Lower-garment MAE ``d_L(Y, X)`` (Eq. 3) on source SCHP-ATR labels ``{5, 6}``.
- Directed sleeve coverage ``C(Y)`` (Eq. 4) on OpenPose arm bands intersected
  with source ATR arm and upper-clothing pixels.
- Fixed source-quantile crop and pooled CLIP ViT-L/14 product cosine similarity.
- Spatial localization around the waistband ``W`` and added lower region ``A``
  with nearest-reference bias ``b_J(Y) = d_J(Y, Y_O) - d_J(Y, Y_R)`` (Eq. 6).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None

SCHP_ATR_ONNX_SHA256 = (
    "04c7d1d070d0e0ae943d86b18cb5aaaea9e278d97462e9cfb270cbbe4cd977f4"
)

ATR_UPPER_LABELS = (4, 7)
ATR_LOWER_LABELS = (5, 6)
ATR_ARM_LABELS = (14, 15)
SUPPORTED_SLEEVE_TARGETS = frozenset({"Long Sleeve", "Short Sleeve", "Sleeveless"})


def _to_rgb_array(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"))
    return np.asarray(image)


def region_mae(
    image_a: Image.Image | np.ndarray,
    image_b: Image.Image | np.ndarray,
    region: np.ndarray,
) -> Optional[float]:
    """Compute channel-averaged RGB [0, 1] MAE ``d_J(Y, Z)`` from Eq. (3)."""
    mask = np.asarray(region, dtype=bool)
    if not mask.any():
        return None
    a = _to_rgb_array(image_a).astype(np.float32)
    b = _to_rgb_array(image_b).astype(np.float32)
    if a.shape != b.shape or a.shape[:2] != mask.shape:
        raise ValueError("Image and region shapes must match")
    diff = np.abs(a - b).mean(axis=-1) / 255.0
    return float(diff[mask].mean())


def compute_lower_garment_mae(
    source_rgb: Image.Image | np.ndarray,
    output_rgb: Image.Image | np.ndarray,
    source_atr: np.ndarray,
) -> Optional[float]:
    """Compute lower-garment preservation error ``d_L(Y, X)`` on ATR labels (5, 6)."""
    lower_region = np.isin(source_atr, ATR_LOWER_LABELS)
    return region_mae(output_rgb, source_rgb, lower_region)


def compute_arm_bands(
    pose: Mapping[str, Sequence[float]],
    shape: Tuple[int, int],
    confidence_threshold: float = 0.16,
    fallback_span: float = 230.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build upper-arm, forearm, and wrist bands from OpenPose 25-point body landmarks.

    Matches Section 3.4:
    - Upper-arm band: 30%--80% of shoulder-to-elbow segment.
    - Forearm band: 42%--90% of elbow-to-wrist segment.
    - Wrist band: 86%--115% of elbow-to-wrist segment.
    - Band thickness: ``clip(0.13 * shoulder_span, 10, 55)`` px.
    """
    joints = np.asarray(pose.get("body", []), dtype=np.float64).reshape(-1, 3)
    zones = [np.zeros(shape, dtype=np.uint8) for _ in range(3)]
    if len(joints) != 25:
        return (zones[0] > 0, zones[1] > 0, zones[2] > 0)

    if min(joints[2, 2], joints[5, 2]) >= confidence_threshold:
        span = float(np.linalg.norm(joints[2, :2] - joints[5, :2]))
    else:
        span = float(fallback_span)
    thickness = int(np.clip(0.13 * span, 10, 55))

    intervals = ((0.30, 0.80), (0.42, 0.90), (0.86, 1.15))
    for shoulder, elbow, wrist in ((2, 3, 4), (5, 6, 7)):
        for zone_idx, (lo_idx, hi_idx) in enumerate(
            ((shoulder, elbow), (elbow, wrist), (elbow, wrist))
        ):
            a, b = joints[lo_idx], joints[hi_idx]
            if min(a[2], b[2]) < confidence_threshold:
                continue
            t0, t1 = intervals[zone_idx]
            p0 = tuple(np.rint(a[:2] * (1.0 - t0) + b[:2] * t0).astype(int))
            p1 = tuple(np.rint(a[:2] * (1.0 - t1) + b[:2] * t1).astype(int))
            if cv2 is not None:
                cv2.line(zones[zone_idx], p0, p1, 1, thickness)
            else:
                img = Image.fromarray(zones[zone_idx], mode="L")
                ImageDraw.Draw(img).line([p0, p1], fill=1, width=thickness)
                zones[zone_idx] = np.asarray(img)
    return (zones[0] > 0, zones[1] > 0, zones[2] > 0)


def compute_sleeve_coverage(
    output_atr: np.ndarray,
    source_atr: np.ndarray,
    pose: Mapping[str, Sequence[float]],
    target_sleeve: Optional[str],
) -> Optional[float]:
    """Compute directed sleeve coverage ``C(Y)`` in [0, 1] from Eq. (4).

    - Short Sleeve targets evaluate the forearm band only.
    - Long Sleeve and Sleeveless targets evaluate upper-arm union forearm bands.
    - Desired output class ``B_G`` is upper clothing ``{4, 7}`` for Long Sleeve
      and exposed arms ``{14, 15}`` for Short Sleeve or Sleeveless.
    """
    if target_sleeve not in SUPPORTED_SLEEVE_TARGETS:
        return None
    upper_arm, forearm, _ = compute_arm_bands(pose, source_atr.shape)
    band = forearm if target_sleeve == "Short Sleeve" else (upper_arm | forearm)
    support = band & np.isin(source_atr, ATR_ARM_LABELS + ATR_UPPER_LABELS)
    if not support.any():
        return None
    desired = ATR_UPPER_LABELS if target_sleeve == "Long Sleeve" else ATR_ARM_LABELS
    hits = np.isin(output_atr, desired)
    return float(hits[support].mean())


def compute_source_garment_roi(
    parse_384x512: np.ndarray,
    foreground_labels: Sequence[int] = (5, 6, 7),
    fallback_box: Tuple[int, int, int, int] = (90, 130, 294, 335),
) -> Tuple[int, int, int, int]:
    """Compute the fixed source-quantile garment crop on a 384x512 map (Section 3.4).

    Spans the 13th--87th horizontal percentiles and 6th--89th vertical percentiles
    of source garment pixels, falling back to ``(90, 130, 294, 335)`` if fewer
    than 100 foreground pixels are present.
    """
    ys, xs = np.where(np.isin(parse_384x512, foreground_labels))
    if len(xs) < 100:
        return fallback_box
    return (
        int(np.quantile(xs, 0.13)),
        int(np.quantile(ys, 0.06)),
        int(np.quantile(xs, 0.87)) + 1,
        int(np.quantile(ys, 0.89)) + 1,
    )


def pad_to_clip_canvas(
    image: Image.Image, size: int = 224, fill: Tuple[int, int, int] = (127, 127, 127)
) -> Image.Image:
    """Aspect-preserving thumbnail centered on a gray 224x224 canvas (Section 3.4)."""
    canvas = Image.new("RGB", (size, size), fill)
    thumb = image.convert("RGB").copy()
    thumb.thumbnail((size, size), Image.Resampling.BICUBIC)
    canvas.paste(thumb, ((size - thumb.width) // 2, (size - thumb.height) // 2))
    return canvas


def compute_waistband_regions(
    source_atr: np.ndarray,
    mask_o: np.ndarray,
    mask_r: np.ndarray,
    half_band_px: int = 64,
) -> Tuple[np.ndarray, np.ndarray, Optional[float]]:
    """Construct the inner waist band ``W`` and added lower region ``A`` (Section 5.1).

    - ``L``: source lower garment (ATR labels ``{5, 6}``).
    - ``A = L & (R \\ O)``: lower garment pixels inside the added expansion zone.
    - ``y_0``: 5th percentile of row indices containing any pixel of ``L``.
    - ``W = {p in O : |y_p - y_0| <= 64}``.
    """
    lower = np.isin(source_atr, ATR_LOWER_LABELS)
    o = np.asarray(mask_o, dtype=bool)
    r = np.asarray(mask_r, dtype=bool)
    added_lower = lower & r & (~o)

    rows_with_lower = np.where(lower.any(axis=1))[0]
    if len(rows_with_lower) == 0:
        return np.zeros_like(o, dtype=bool), added_lower, None

    y0 = float(np.percentile(rows_with_lower, 5))
    row_grid = np.arange(o.shape[0])[:, None]
    waist_band = o & (np.abs(row_grid - y0) <= half_band_px)
    return waist_band, added_lower, y0


def compute_reference_bias(
    output_rgb: Image.Image | np.ndarray,
    ref_original_rgb: Image.Image | np.ndarray,
    ref_full_rgb: Image.Image | np.ndarray,
    region: np.ndarray,
) -> Optional[Tuple[float, float, float, float]]:
    """Compute ``(b_J, d_O, d_R, d_OR)`` from Eq. (6): ``b_J = d_J(Y, Y_O) - d_J(Y, Y_R)``.

    A positive ``b_J`` indicates the output ``Y`` is closer to ``Full`` (``Y_R``)
    than to ``Original`` (``Y_O``) inside ``region``.
    """
    d_o = region_mae(output_rgb, ref_original_rgb, region)
    d_r = region_mae(output_rgb, ref_full_rgb, region)
    d_or = region_mae(ref_original_rgb, ref_full_rgb, region)
    if d_o is None or d_r is None or d_or is None:
        return None
    return (d_o - d_r, d_o, d_r, d_or)


def load_schp_atr_session(
    onnx_path: str | Path,
    verify_sha256: bool = True,
    intra_threads: int = 4,
):
    """Load the frozen SCHP-ATR ONNX Runtime CPU session."""
    onnx_path = Path(onnx_path)
    if verify_sha256:
        with onnx_path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != SCHP_ATR_ONNX_SHA256:
            raise ValueError(
                f"SCHP-ATR SHA-256 mismatch: {digest} != {SCHP_ATR_ONNX_SHA256}"
            )
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])


def segment_schp_atr(session, image: Image.Image) -> np.ndarray:
    """Run SCHP-ATR parsing with inverse-affine logit warping prior to argmax."""
    if cv2 is None:
        raise ImportError("OpenCV (cv2) is required for SCHP-ATR affine preprocessing")
    import torch

    bgr = _to_rgb_array(image)[:, :, ::-1]
    h, w = bgr.shape[:2]
    scale = 511.0 / max(h - 1, w - 1)
    mat = np.array(
        [
            [scale, 0.0, 255.5 - scale * (w - 1) / 2.0],
            [0.0, scale, 255.5 - scale * (h - 1) / 2.0],
        ],
        dtype=np.float32,
    )
    warped = cv2.warpAffine(bgr, mat, (512, 512)).astype(np.float32) / 255.0
    warped = (warped - np.array([0.406, 0.456, 0.485], np.float32)) / np.array(
        [0.225, 0.224, 0.229], np.float32
    )
    logits = session.run(
        [session.get_outputs()[1].name],
        {session.get_inputs()[0].name: warped.transpose(2, 0, 1)[None].copy()},
    )[0]
    if logits.shape[1] != 18:
        raise ValueError(f"Expected 18 ATR channels, got {logits.shape}")
    upsampled = torch.nn.functional.interpolate(
        torch.from_numpy(logits), (512, 512), mode="bilinear", align_corners=True
    )[0].numpy()

    inv = cv2.invertAffineTransform(mat)
    best = np.full((h, w), -np.inf, dtype=np.float32)
    labels = np.zeros((h, w), dtype=np.uint8)
    for cls_idx, channel in enumerate(upsampled):
        score = cv2.warpAffine(channel, inv, (w, h))
        win = score > best
        labels[win] = cls_idx
        best[win] = score[win]
    return labels


class CLIPProductSimilarityScorer:
    """Normalized pooled CLIP ViT-L/14 product similarity scorer (Section 3.4)."""

    CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
    CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

    def __init__(self, vision_model, device: str = "cpu") -> None:
        self.model = vision_model.to(device).eval()
        self.device = device

    def embed(self, image: Image.Image) -> np.ndarray:
        """Compute L2-normalized pooled CLIP visual embedding on a 224x224 gray canvas."""
        import torch
        import torch.nn.functional as F

        canvas = pad_to_clip_canvas(image, size=224)
        x = torch.from_numpy(np.asarray(canvas).copy()).permute(2, 0, 1)[None].float() / 255.0
        mean = torch.tensor(self.CLIP_MEAN, dtype=torch.float32)[None, :, None, None]
        std = torch.tensor(self.CLIP_STD, dtype=torch.float32)[None, :, None, None]
        x = ((x - mean) / std).to(self.device)
        with torch.inference_mode():
            feat = F.normalize(self.model(pixel_values=x).pooler_output, dim=-1)[0]
        return feat.cpu().numpy()

    def score_output(
        self,
        output_image: Image.Image,
        catalog_crop: Image.Image,
        source_roi_384x512: Tuple[int, int, int, int],
    ) -> float:
        """Score cosine similarity between fixed output crop and catalog crop."""
        resized = output_image.convert("RGB").resize((384, 512), Image.Resampling.LANCZOS)
        out_emb = self.embed(resized.crop(source_roi_384x512))
        cat_emb = self.embed(catalog_crop)
        import torch
        return float(torch.from_numpy(cat_emb) @ torch.from_numpy(out_emb))

PRODUCT_CKPT_SHA256 = (
    "804ea5438250364525d370d47c12c41943ff70ff6642904a4d1acaaf45b8dd41"
)


def load_product_scorer(
    source: str | Path = "openai/clip-vit-large-patch14",
    device: str = "cpu",
    verify_sha256: bool = True,
) -> CLIPProductSimilarityScorer:
    """Load the frozen 1024-D pooled CLIP ViT-L/14 vision encoder for product similarity.

    Accepts either:
    - A HuggingFace model identifier or local Transformers directory
      (default ``'openai/clip-vit-large-patch14'``); or
    - A local ``.ckpt`` file containing ``cond_stage_model.transformer.*`` weights
      (the archived evaluation checkpoint with SHA-256 ``PRODUCT_CKPT_SHA256``).
    """
    import torch
    from transformers import CLIPVisionConfig, CLIPVisionModel

    src_path = Path(source)
    if src_path.is_file() and src_path.suffix == ".ckpt":
        if verify_sha256:
            with src_path.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            if digest != PRODUCT_CKPT_SHA256:
                raise ValueError(
                    f"Product encoder SHA-256 mismatch: {digest} != {PRODUCT_CKPT_SHA256}"
                )
        cfg = CLIPVisionConfig(
            hidden_size=1024,
            intermediate_size=4096,
            num_hidden_layers=24,
            num_attention_heads=16,
            patch_size=14,
            image_size=224,
            projection_dim=768,
            hidden_act="quick_gelu",
        )
        model = CLIPVisionModel(cfg)
        state = torch.load(src_path, map_location="cpu", mmap=True, weights_only=True)[
            "state_dict"
        ]
        prefix = "cond_stage_model.transformer."
        weights = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
        weights.pop("vision_model.embeddings.position_ids", None)
        model.load_state_dict(weights, strict=True)
        return CLIPProductSimilarityScorer(model, device)

    model = CLIPVisionModel.from_pretrained(str(source))
    return CLIPProductSimilarityScorer(model, device)
