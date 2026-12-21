"""Model-aware selective scheduling rules and zero-training visual trigger (Section 6.1).

Supports both metadata-driven policies (``Tag`` and ``Lengthening-only``) and
the zero-training tag-free ``Auto`` trigger combining:
1. Frozen SCHP-ATR forearm coverage at the fixed midpoint threshold 0.5
   (falling back to CLIP zero-shot classification on the fixed source crop when
   forearm support is empty).
2. Frozen OpenAI CLIP ViT-L/14 zero-shot classification on the catalog garment
   foreground crop using four fixed prompts (no test-set threshold tuning).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
from PIL import Image

# Exact verified SHA-256 of OpenAI CLIP ViT-L/14 weights used in Section 6.1.
OPENAI_VIT_L_14_SHA256 = (
    "b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836"
)

# Four fixed prompts for zero-shot sleeve classification (first 2 = long, last 2 = non-long).
FIXED_SLEEVE_PROMPTS: Tuple[str, str, str, str] = (
    "a photo of a long-sleeve top",
    "a long-sleeved shirt or sweater",
    "a photo of a short-sleeve top",
    "a photo of a sleeveless top",
)

SHORT_SLEEVE_TAGS = frozenset({"Short Sleeve", "Sleeveless"})
ATR_UPPER_LABELS = (4, 7)
ATR_ARM_LABELS = (14, 15)


def classify_transition_group(
    source_sleeve: Optional[str], target_sleeve: Optional[str]
) -> str:
    """Map catalog sleeve tags to ``shorten``, ``lengthen``, or ``remaining``."""
    if source_sleeve == "Long Sleeve" and target_sleeve in SHORT_SLEEVE_TAGS:
        return "shorten"
    if source_sleeve in SHORT_SLEEVE_TAGS and target_sleeve == "Long Sleeve":
        return "lengthen"
    return "remaining"


def decide_schedule_from_tags(
    system: str,
    source_sleeve: Optional[str],
    target_sleeve: Optional[str],
    policy: str = "recommended",
) -> str:
    """Return ``'Early'`` or ``'Original'`` under catalog-tag selective policies.

    Parameters
    ----------
    system:
        ``'IDM-VTON'`` (or ``'idm'``) or ``'CatVTON'`` (or ``'cat'``).
    policy:
        - ``'Tag'``: expand on both ``shorten`` and ``lengthen``.
        - ``'Lengthening-only'``: expand only on ``lengthen``.
        - ``'recommended'``: ``Tag`` for IDM-VTON, ``Lengthening-only`` for CatVTON.
    """
    sys_key = system.lower().replace("-", "")
    if sys_key not in {"idm", "idmvton", "cat", "catvton"}:
        raise ValueError(f"Unsupported system: {system!r}")
    group = classify_transition_group(source_sleeve, target_sleeve)

    if policy == "recommended":
        effective = "Tag" if sys_key.startswith("idm") else "Lengthening-only"
    else:
        effective = policy

    if effective == "Tag":
        return "Early" if group in ("shorten", "lengthen") else "Original"
    if effective == "Lengthening-only":
        return "Early" if group == "lengthen" else "Original"
    raise ValueError(f"Unknown tag policy: {policy!r}")


def decide_schedule_from_predictions(
    system: str, source_long: bool, target_long: bool
) -> str:
    """Apply the model-aware selective rule to binary long-sleeve predictions.

    - IDM-VTON (``Auto``): trigger ``Early`` whenever ``source_long != target_long``.
    - CatVTON (``Auto-Lengthening``): trigger ``Early`` only on ``(not source_long) and target_long``.
    """
    sys_key = system.lower().replace("-", "")
    if sys_key in {"idm", "idmvton"}:
        return "Early" if (source_long != target_long) else "Original"
    if sys_key in {"cat", "catvton"}:
        return "Early" if ((not source_long) and target_long) else "Original"
    raise ValueError(f"Unsupported system: {system!r}")


def forearm_long_sleeve_decision(
    atr_labels: np.ndarray, forearm_band: np.ndarray
) -> Tuple[Optional[bool], int, int]:
    """Classify source sleeve length from frozen SCHP-ATR forearm coverage.

    Computes ``num / den`` where:
    - ``num`` counts pixels in ``forearm_band`` labeled upper clothing ``{4, 7}``,
    - ``den`` counts pixels in ``forearm_band`` labeled upper clothing or arms ``{4, 7, 14, 15}``.

    Returns ``(is_long, num, den)`` using the exact midpoint rule ``2 * num >= den``.
    When ``den == 0``, ``is_long`` is ``None``, signaling fallback to zero-shot CLIP
    on the fixed source garment crop.
    """
    fore = np.asarray(forearm_band, dtype=bool)
    lab = np.asarray(atr_labels)
    if fore.shape != lab.shape:
        raise ValueError(f"Shape mismatch: forearm_band {fore.shape} vs atr_labels {lab.shape}")
    num = int((fore & np.isin(lab, ATR_UPPER_LABELS)).sum())
    den = int((fore & np.isin(lab, ATR_UPPER_LABELS + ATR_ARM_LABELS)).sum())
    if den == 0:
        return None, 0, 0
    return (2 * num >= den), num, den


def crop_catalog_foreground(
    cloth_image: Image.Image, cloth_mask: Optional[Image.Image] = None
) -> Image.Image:
    """Crop the catalog garment to its foreground mask bounding box (Section 6.1)."""
    rgb = cloth_image.convert("RGB")
    if cloth_mask is None:
        return rgb
    binary = cloth_mask.convert("L").point(lambda v: 255 if v > 127 else 0)
    bbox = binary.getbbox()
    return rgb.crop(bbox) if bbox is not None else rgb


class CLIPZeroShotSleeveClassifier:
    """Frozen OpenAI CLIP ViT-L/14 four-prompt zero-shot sleeve classifier."""

    def __init__(
        self,
        weights_path: str | Path,
        device: str = "cpu",
        verify_sha256: bool = True,
        prompts: Sequence[str] = FIXED_SLEEVE_PROMPTS,
    ) -> None:
        if len(prompts) != 4:
            raise ValueError("Expected exactly 4 prompts (2 long-sleeve, 2 non-long)")
        weights_path = Path(weights_path)
        if verify_sha256:
            with weights_path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            if digest != OPENAI_VIT_L_14_SHA256:
                raise ValueError(
                    f"ViT-L/14 SHA-256 mismatch: {digest} != {OPENAI_VIT_L_14_SHA256}"
                )

        import torch
        from open_clip.openai import load_openai_model
        from open_clip.tokenizer import tokenize
        from open_clip.transform import image_transform
        from torch.nn.functional import normalize

        self.device = device
        self.model = load_openai_model(
            str(weights_path), precision="fp32", device=device
        ).eval()
        self.transform = image_transform(
            224,
            is_train=False,
            mean=self.model.visual.image_mean,
            std=self.model.visual.image_std,
            resize_mode="shortest",
            interpolation="bicubic",
        )
        with torch.inference_mode():
            tokens = tokenize(list(prompts)).to(device)
            text_vec = normalize(self.model.encode_text(tokens), dim=1)
            # Class 0: mean of first 2 prompts (long-sleeve); Class 1: last 2 (non-long).
            self.prototypes = normalize(text_vec.reshape(2, 2, -1).mean(dim=1), dim=1)

    def predict(self, image: Image.Image) -> Tuple[bool, Tuple[float, float]]:
        """Predict whether ``image`` depicts a long-sleeve top.

        Returns ``(is_long, (cos_long, cos_non_long))``.
        """
        import torch
        from torch.nn.functional import normalize

        with torch.inference_mode():
            x = self.transform(image.convert("RGB"))[None].to(self.device)
            vec = normalize(self.model.encode_image(x), dim=1)
            scores = (vec @ self.prototypes.T).squeeze(0).cpu().tolist()
        return bool(scores[0] > scores[1]), (float(scores[0]), float(scores[1]))
