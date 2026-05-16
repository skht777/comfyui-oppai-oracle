"""ComfyUI node entrypoint for OppaiOracle.

Keeps no model state on `self` — see CLAUDE.md "Caching".
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from . import inference


class OppaiOracleTagger:
    @classmethod
    def INPUT_TYPES(cls):
        # `device` is kept last so the runtime knob sits at the bottom of
        # the widget stack.
        return {
            "required": {
                "image": ("IMAGE",),
                "variant": (list(inference.VARIANTS.keys()), {"default": "V1.1"}),
                "threshold": ("FLOAT", {
                    "default": 0.65, "min": 0.0, "max": 1.0, "step": 0.01,
                }),
                "exclude_tags": ("STRING", {"default": "", "multiline": False}),
                "replace_underscore": ("BOOLEAN", {"default": True}),
                "device": (["Auto", "CPU", "CUDA"], {"default": "Auto"}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("tags", "rating")
    FUNCTION = "tag"
    CATEGORY = "OppaiOracle"

    def tag(self, image, variant, threshold, exclude_tags,
            replace_underscore, device):
        exclude = {t.strip() for t in exclude_tags.split(",") if t.strip()}
        arr = image.cpu().numpy() if hasattr(image, "cpu") else np.asarray(image)
        if arr.ndim == 3:
            arr = arr[None, ...]
        tag_csvs: list[str] = []
        ratings: list[str] = []
        for i in range(arr.shape[0]):
            np_img = (np.clip(arr[i], 0.0, 1.0) * 255.0).astype(np.uint8)
            pil = Image.fromarray(np_img)
            tags_csv, rating, _ = inference.predict(
                pil, variant, float(threshold), exclude, device,
            )
            if replace_underscore:
                tags_csv = tags_csv.replace("_", " ")
            tag_csvs.append(tags_csv)
            ratings.append(rating)
        return ("\n".join(tag_csvs), "\n".join(ratings))
