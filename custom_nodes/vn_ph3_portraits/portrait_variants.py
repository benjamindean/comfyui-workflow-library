"""Save complete portraits as a five-frame take."""

import numpy as np
from PIL import Image, ImageDraw

from nodes import PreviewImage

from .contextual_faces import as_bytes, as_image
from .feature_textures import save_take


STATES = ("eyes_open", "eyes_closed", "mouth_closed", "mouth_half_open", "mouth_open")


def comparison_sheet(reference, portraits, size):
    frames = {"reference": reference, **portraits}
    label_height = 22
    columns = 4 if "mouth_default" in portraits else 3
    rows = (len(frames) + columns - 1) // columns
    sheet = Image.new("RGB", (size * columns, (size + label_height) * rows), "#333333")
    draw = ImageDraw.Draw(sheet)
    for index, (name, original) in enumerate(frames.items()):
        image = original.copy()
        image.thumbnail((size, size), Image.Resampling.LANCZOS)
        x, y = index % columns * size, index // columns * (size + label_height)
        sheet.paste(image, (x + (size - image.width) // 2, y + label_height), image.getchannel("A"))
        draw.text((x + 8, y + 4), name.replace("_", " "), fill="white")
    return sheet


class VNPH3SavePortraitVariants:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "reference": ("IMAGE",),
                **{name: ("IMAGE",) for name in STATES},
                "output_prefix": ("STRING", {"default": "PH3_Portraits/FullPortraitVariants"}),
                "preview_size": ("INT", {"default": 250, "min": 96, "max": 720}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "VN / P-H3 Portraits"

    def save(self, reference, output_prefix, preview_size, prompt=None, extra_pnginfo=None, **variants):
        source = Image.fromarray(as_bytes(reference, 3)).convert("RGBA")
        portraits = {}
        for name in STATES:
            frame = Image.fromarray(as_bytes(variants[name], 4))
            if frame.size != source.size:
                frame = frame.resize(source.size, Image.Resampling.LANCZOS)
            low, high = frame.getchannel("A").getextrema()
            if low > 16 or high < 239:
                raise ValueError(f"Background removal for {name} did not produce a usable transparent portrait.")
            portraits[name] = frame
        result = save_take(
            portraits, output_prefix, {"vn_portrait_variants": {"kind": "full_portrait", "size": source.size}},
            prompt, extra_pnginfo,
        )
        preview = comparison_sheet(source, portraits, preview_size)
        result["ui"]["images"] += PreviewImage().save_images(as_image(np.asarray(preview)))["ui"]["images"]
        return result
