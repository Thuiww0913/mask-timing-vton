"""Cached paired latent mask switching for IDM-VTON and CatVTON (Eq. 2).

At each denoising call ``t``, the model receives a synchronized condition pair
``q(M) = (D(M), V(X * (1 - M)))`` where ``D`` resizes the binary mask to latent
resolution and ``V`` encodes the masked source person with the pipeline's VAE.
The alternate condition uses an independent copy of the RNG state. The caller
continues a single denoising trajectory and decodes the final latent directly.
"""

from __future__ import annotations

from contextlib import ExitStack
from typing import Any, Dict, List, Mapping, Optional, Tuple
from unittest.mock import patch

from PIL import Image


def is_dual_schedule(schedule: str, masks_identical: bool = False) -> bool:
    """Return True when the schedule requires encoding both O and R."""
    return (not masks_identical) and (len(set(schedule)) == 2)


def apply_step_end_switch(
    schedule: str,
    step_index: int,
    callback_outputs: Dict[str, Any],
    cached_pairs: Mapping[str, Tuple[Any, Any]],
    masks_identical: bool = False,
) -> Dict[str, Any]:
    """Update ``mask`` and ``masked_image_latents`` when the next step switches mask.

    Used inside ``callback_on_step_end`` of Diffusers-based pipelines such as
    IDM-VTON (Section 3.1).
    """
    total = len(schedule)
    if not (0 <= step_index < total):
        raise ValueError(f"step_index {step_index} out of bounds for length {total}")
    if (not masks_identical) and step_index < total - 1:
        if schedule[step_index] != schedule[step_index + 1]:
            next_mask, next_masked_latents = cached_pairs[schedule[step_index + 1]]
            callback_outputs["mask"] = next_mask
            callback_outputs["masked_image_latents"] = next_masked_latents
    return callback_outputs


class IDMVTONMaskScheduler:
    """Reference cached paired mask switcher for IDM-VTON (T=30 DDPM steps).

    Wraps an existing ``TryonPipeline`` instance without altering weights,
    GarmentNet features, IP-Adapter embeddings, text prompt embeddings, or
    DensePose conditioning.
    """

    def __init__(
        self,
        pipe: Any,
        person_image: Image.Image,
        masks: Mapping[str, Image.Image],
        schedule: str,
        height: int = 1024,
        width: int = 768,
        masks_identical: bool = False,
    ) -> None:
        if set(schedule) - {"O", "R"} or not schedule:
            raise ValueError("schedule must be non-empty over {'O', 'R'}")
        self.pipe = pipe
        self.person_image = person_image
        self.masks = masks
        self.schedule = schedule
        self.height = height
        self.width = width
        self.masks_identical = masks_identical
        self.calls = 0
        self.cached_pairs: Dict[str, Tuple[Any, Any]] = {}

        alt_key = "R" if schedule[0] == "O" else "O"
        self._first_key = schedule[0]
        self._alt_key = alt_key

        from torchvision.transforms.functional import to_tensor

        self._person_tensor = pipe.image_processor.preprocess(
            to_tensor(person_image)[None], height=height, width=width
        ).float()
        self._alt_mask_tensor = pipe.mask_processor.preprocess(
            to_tensor(masks[alt_key])[None], height=height, width=width
        )
        self._native_prepare = pipe.prepare_mask_latents

    def _prepare_both_pairs(
        self,
        mask: Any,
        masked_image: Any,
        batch_size: int,
        height: int,
        width: int,
        dtype: Any,
        device: Any,
        generator: Any,
        do_classifier_free_guidance: bool,
    ) -> Tuple[Any, Any]:
        import torch

        if is_dual_schedule(self.schedule, self.masks_identical):
            # Clone the generator state so encoding the alternate masked person
            # never advances the RNG state seen by subsequent denoising calls.
            cloned = torch.Generator(device=generator.device).set_state(
                generator.get_state()
            )
            alt_pair = self._native_prepare(
                self._alt_mask_tensor,
                self._person_tensor * (self._alt_mask_tensor < 0.5),
                batch_size,
                height,
                width,
                dtype,
                device,
                cloned,
                do_classifier_free_guidance,
            )
            first_pair = self._native_prepare(
                mask,
                masked_image,
                batch_size,
                height,
                width,
                dtype,
                device,
                generator,
                do_classifier_free_guidance,
            )
            self.cached_pairs = {
                self._first_key: first_pair,
                self._alt_key: alt_pair,
            }
            return first_pair

        first_pair = self._native_prepare(
            mask,
            masked_image,
            batch_size,
            height,
            width,
            dtype,
            device,
            generator,
            do_classifier_free_guidance,
        )
        self.cached_pairs = {self._first_key: first_pair}
        return first_pair

    def __call__(self, **pipe_kwargs: Any) -> Any:
        from torchvision.transforms.functional import to_tensor
        if "callback_on_step_end" in pipe_kwargs:
            raise ValueError("The scheduler owns the pipeline callback.")
        if pipe_kwargs.get("num_inference_steps", len(self.schedule)) != len(self.schedule):
            raise ValueError("Schedule length and step count must match")
        if pipe_kwargs.get("generator") is None:
            raise ValueError("Supply a seeded torch.Generator for the masked person VAE")
        for key, size in [("height", self.height), ("width", self.width)]:
            if pipe_kwargs.get(key, size) != size:
                raise ValueError("Resolution does not match mask preparation")
            pipe_kwargs[key] = size
        pipe_kwargs.update(image=to_tensor(self.person_image)[None],
                           mask_image=to_tensor(self.masks[self._first_key])[None],
                           num_inference_steps=len(self.schedule))
        self.calls = 0

        def on_step_end(pipe: Any, step_idx: int, timestep: Any, outputs: Dict[str, Any]) -> Dict[str, Any]:
            self.calls += 1
            return apply_step_end_switch(
                self.schedule,
                step_idx,
                outputs,
                self.cached_pairs,
                self.masks_identical,
            )

        with ExitStack() as stack:
            stack.enter_context(
                patch.object(self.pipe, "prepare_mask_latents", self._prepare_both_pairs)
            )
            result = self.pipe(**pipe_kwargs, callback_on_step_end=on_step_end)
        if self.calls != len(self.schedule):
            raise RuntimeError("Unexpected number of denoising callbacks")
        return result


class CatVTONMaskScheduler:
    """Reference cached paired mask switcher for height-concatenated CatVTON (T=50).

    CatVTON stacks the person and product halves vertically in the 9-channel
    U-Net input tensor ``(2, 9, 256, 96)``:
    - channels ``0:4``: noisy sample latents;
    - channels ``4:9, :128``: person-half latent mask (1 ch) + masked-person VAE latent (4 ch);
    - channels ``4:9, 128:``: product-half zero mask (1 ch) + catalog garment VAE latent (4 ch).

    This wrapper precomputes the alternate person-half condition under
    ``torch.random.fork_rng`` and installs a U-Net forward pre-hook that swaps
    only ``x[:, 4:9, :128]`` on switched steps while leaving ``x[:, 4:9, 128:]``
    strictly untouched.
    """

    def __init__(
        self,
        pipe: Any,
        prepare_image_fn: Any,
        prepare_mask_image_fn: Any,
        compute_vae_encodings_fn: Any,
    ) -> None:
        self.pipe = pipe
        self.prepare_image = prepare_image_fn
        self.prepare_mask_image = prepare_mask_image_fn
        self.compute_vae_encodings = compute_vae_encodings_fn

    def _encode_person_pair(
        self,
        person_image: Image.Image,
        cloth_image: Image.Image,
        mask_image: Image.Image,
        width: int,
        height: int,
    ) -> Any:
        import torch

        raw, _, mask = self.pipe.check_inputs(person_image, cloth_image, mask_image, width, height)
        raw = self.prepare_image(raw).to(self.pipe.device, self.pipe.weight_dtype)
        mask = self.prepare_mask_image(mask).to(self.pipe.device, self.pipe.weight_dtype)
        devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=devices):
            masked_latent = self.compute_vae_encodings(raw * (mask < 0.5), self.pipe.vae)
        resized_mask = torch.nn.functional.interpolate(
            mask, size=masked_latent.shape[-2:], mode="nearest"
        )
        return torch.cat([resized_mask, masked_latent], dim=1)

    def generate(
        self,
        person_image: Image.Image,
        cloth_image: Image.Image,
        masks: Mapping[str, Image.Image],
        schedule: str,
        generator: Any,
        height: int = 1024,
        width: int = 768,
        num_inference_steps: int = 50,
        guidance_scale: float = 2.5,
        eta: float = 1.0,
    ) -> Tuple[Image.Image, Dict[str, Any]]:
        import torch

        if len(schedule) != num_inference_steps or set(schedule) - {"O", "R"}:
            raise ValueError(
                f"Expected schedule of length {num_inference_steps} over {{'O', 'R'}}"
            )

        observed_steps: List[str] = []
        first_person: List[Any] = []
        product_ref: List[Any] = []

        alt_pair: Optional[Any] = None
        if len(set(schedule)) == 2:
            alt_key = "O" if schedule[0] == "R" else "R"
            with torch.inference_mode():
                alt_pair = self._encode_person_pair(
                    person_image, cloth_image, masks[alt_key], width=width, height=height
                )

        half_h = height // 8  # 128 at 1024px height

        def pre_hook(_module: Any, args: Tuple[Any, ...]) -> None:
            x = args[0]
            step_idx = len(observed_steps)
            if step_idx >= len(schedule) or x.ndim != 4 or x.shape[1:] != (9, 2 * half_h, width // 8):
                raise RuntimeError("Unexpected CatVTON call count or tensor layout")
            person_half = x[:, 4:9, :half_h]
            product_half = x[:, 4:9, half_h:]
            if step_idx == 0:
                first_person.append(person_half[:1].clone())
                product_ref.append(product_half.clone())
                if product_ref[0][:, 0].any():
                    raise AssertionError("Expected zero mask in CatVTON product half")
            target = first_person[0] if schedule[step_idx] == schedule[0] else alt_pair
            if schedule[step_idx] != schedule[0]:
                person_half.copy_(target.expand_as(person_half))
            if not torch.equal(person_half, target.expand_as(person_half)):
                raise AssertionError("Unexpected person conditioning")
            if not torch.equal(product_ref[0], product_half):
                raise AssertionError("CatVTON product half changed during switching")
            observed_steps.append(schedule[step_idx])

        handle = self.pipe.unet.register_forward_pre_hook(pre_hook)
        try:
            with torch.inference_mode():
                image = self.pipe(
                    person_image,
                    cloth_image,
                    masks[schedule[0]],
                    generator=generator,
                    height=height,
                    width=width,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    eta=eta,
                )[0]
        finally:
            handle.remove()

        observed = "".join(observed_steps)
        if observed != schedule:
            raise AssertionError(f"Observed schedule {observed!r} != expected {schedule!r}")
        info = {
            "observed": observed,
            "switches": [
                i + 1
                for i in range(1, num_inference_steps)
                if observed_steps[i] != observed_steps[i - 1]
            ],
        }
        return image, info
