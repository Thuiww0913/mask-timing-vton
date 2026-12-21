"""Reference integration for a single request with externally initialized pipelines."""
import random

import numpy as np
from PIL import Image

from .paired_switching import IDMVTONMaskScheduler, CatVTONMaskScheduler
from .schedules import IDMVTON_SCHEDULES, CATVTON_SCHEDULES
from .visual_trigger import crop_catalog_foreground, forearm_long_sleeve_decision
from .metrics import compute_arm_bands


def visual_classes(person, product, product_mask, pose, source_atr, roi, classifier):
    """Return two Boolean predictions and whether the source used CLIP fallback."""
    fore = compute_arm_bands(pose, source_atr.shape)[1]
    source, _, _ = forearm_long_sleeve_decision(source_atr, fore)
    fallback = source is None
    if fallback:
        crop = person.convert("RGB").resize((384,512),Image.Resampling.LANCZOS).crop(roi)
        source = classifier.predict(crop)[0]
    target = classifier.predict(crop_catalog_foreground(product, product_mask))[0]
    return bool(source), bool(target), fallback


def validate(person, garment, masks):
    if any(im.size != (768,1024) for im in (person, garment, masks["O"], masks["R"])):
        raise ValueError("Use native 768 by 1024 images and masks")
    for im in (masks["O"], masks["R"]):
        if im.mode != "L" or not np.isin(np.asarray(im), (0,255)).all():
            raise ValueError("Masks must be L-mode PIL images with values 0 or 255")
    if np.any(np.asarray(masks["O"]) > np.asarray(masks["R"])):
        raise ValueError("O must be contained in R")


def run_idm(pipe, person, garment, masks, pose_rgb, tag, schedule, seed=42):
    """Use the official IDM-VTON pipeline interface with prepared image conditions."""
    import torch
    from torchvision.transforms.functional import to_tensor

    validate(person,garment,masks)
    if pose_rgb.size != person.size:
        raise ValueError("Supply an aligned DensePose rendering")
    seq = IDMVTON_SCHEDULES[schedule].sequence
    neg = ["monochrome, lowres, bad anatomy, worst quality, low quality"]
    def norm(image):
        return (to_tensor(image.convert("RGB"))[None]*2-1).cuda()
    person, garment = person.convert("RGB"), garment.convert("RGB")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    same = np.array_equal(np.asarray(masks["O"]), np.asarray(masks["R"]))
    router = IDMVTONMaskScheduler(pipe,person,masks,seq,masks_identical=same)
    generator = torch.Generator("cuda").manual_seed(seed)
    with torch.inference_mode(), torch.autocast("cuda",torch.float16):
        pos, negative, pooled, pooled_neg = pipe.encode_prompt(
            ["model is wearing a "+tag],do_classifier_free_guidance=True,negative_prompt=neg)
        cloth_text = pipe.encode_prompt(
            ["a photo of "+tag],do_classifier_free_guidance=False,negative_prompt=neg)[0]
        result = router(prompt_embeds=pos,negative_prompt_embeds=negative,
                        pooled_prompt_embeds=pooled,negative_pooled_prompt_embeds=pooled_neg,
                        text_embeds_cloth=cloth_text,pose_img=norm(pose_rgb),cloth=norm(garment),
                        generator=generator,strength=1.,guidance_scale=2.,
                        ip_adapter_image=pipe.feature_extractor(images=garment,return_tensors="pt").pixel_values)
    return result[0][0]


def run_cat(pipe, person, garment, masks, schedule, cat_utils, seed=42):
    """cat_utils provides the original CatVTON image preparation and VAE helpers."""
    import torch

    validate(person,garment,masks)
    seq = CATVTON_SCHEDULES[schedule].sequence
    router = CatVTONMaskScheduler(pipe, cat_utils.prepare_image,
                                  cat_utils.prepare_mask_image, cat_utils.compute_vae_encodings)
    # The upstream VAE also samples from the global stream. Run in a dedicated worker.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    image, _ = router.generate(person.convert("RGB"),garment.convert("RGB"),masks,seq,
                               torch.Generator("cuda").manual_seed(seed))
    return image

