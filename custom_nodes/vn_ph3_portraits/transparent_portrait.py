"""White-background portrait export, with alpha-aware resizing and no inference."""

import numpy as np
import torch
from PIL import Image

from .sprite_ops import white_matte


class VNPH3TransparentPortrait:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "width": ("INT", {"default": 250, "min": 1, "max": 4096}),
            "height": ("INT", {"default": 250, "min": 1, "max": 4096}),
            "white_tolerance": ("INT", {"default": 18, "min": 0, "max": 100}),
            "resize_filter": (["lanczos", "nearest"],),
        }}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("transparent_portrait",)
    FUNCTION = "convert"
    CATEGORY = "VN / P-H3 Portraits"
    DESCRIPTION = "Remove near-white background connected to the image border, then fit the full canvas inside the requested transparent PNG size. No automatic character crop. Enclosed white details remain visible; enclosed background gaps may need manual cleanup."

    def convert(self, image, width, height, white_tolerance, resize_filter):
        if image.ndim != 4 or image.shape[-1] not in (3, 4) or image.shape[0] < 1:
            raise ValueError("Expected one or more RGB/RGBA images.")
        if not 1 <= width <= 4096 or not 1 <= height <= 4096:
            raise ValueError("Output dimensions must be between 1 and 4096.")
        if not 0 <= white_tolerance <= 100:
            raise ValueError("White tolerance must be between 0 and 100.")
        filters = {"lanczos": Image.Resampling.LANCZOS, "nearest": Image.Resampling.NEAREST}
        if resize_filter not in filters:
            raise ValueError("Choose lanczos or nearest.")
        results = []
        for frame in image.detach().cpu().numpy():
            rgb = np.clip(frame[..., :3], 0, 1)
            alpha = white_matte(rgb, white_tolerance, "border_connected")
            if frame.shape[-1] == 4:
                alpha *= np.clip(frame[..., 3], 0, 1)
            rgba = Image.fromarray(np.uint8(np.round(np.dstack((rgb, alpha)) * 255)))
            scale = min(width / rgba.width, height / rgba.height)
            size = (max(1, round(rgba.width * scale)), max(1, round(rgba.height * scale)))
            # Filter premultiplied colors so transparent white cannot bleed into edges.
            rgba = rgba.convert("RGBa").resize(size, filters[resize_filter]).convert("RGBA")
            canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            canvas.paste(rgba, ((width - size[0]) // 2, (height - size[1]) // 2))
            results.append(np.array(canvas, dtype=np.float32) / 255)
        return (torch.from_numpy(np.stack(results)),)


class VNPH3ResizeRGBA:
    """Resize a supplied alpha matte without applying any color-based keying."""
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "width": ("INT", {"default": 250, "min": 1, "max": 4096}),
            "height": ("INT", {"default": 250, "min": 1, "max": 4096}),
            "resize_filter": (["lanczos", "nearest"],),
        }}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("resized_rgba",)
    FUNCTION = "resize"
    CATEGORY = "VN / P-H3 Portraits"
    DESCRIPTION = "Fit an existing RGBA image into the exact output canvas, preserving its alpha and aspect ratio. Does not crop, recenter the subject or remove white pixels."

    def resize(self, image, width, height, resize_filter):
        if image.ndim != 4 or image.shape[-1] != 4 or image.shape[0] < 1:
            raise ValueError("Expected RGBA from Join Image with Alpha; connect the background-removal alpha first.")
        if not (1 <= width <= 4096 and 1 <= height <= 4096):
            raise ValueError("Output dimensions must be between 1 and 4096.")
        filters = {"lanczos": Image.Resampling.LANCZOS, "nearest": Image.Resampling.NEAREST}
        if resize_filter not in filters:
            raise ValueError("Choose lanczos or nearest.")
        frames = []
        for frame in image.detach().cpu().numpy():
            rgba = Image.fromarray(np.uint8(np.round(np.clip(frame, 0, 1) * 255)))
            scale = min(width / rgba.width, height / rgba.height)
            size = (max(1, round(rgba.width * scale)), max(1, round(rgba.height * scale)))
            rgba = rgba.convert("RGBa").resize(size, filters[resize_filter]).convert("RGBA")
            canvas = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            canvas.paste(rgba, ((width - size[0]) // 2, (height - size[1]) // 2))
            frames.append(np.array(canvas, dtype=np.float32) / 255)
        return (torch.from_numpy(np.stack(frames)),)
