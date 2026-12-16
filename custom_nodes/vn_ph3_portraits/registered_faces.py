"""Shared face guides for an animation base and canvas-aligned feature layers."""

import json

import numpy as np
import torch
from PIL import Image, ImageDraw

import folder_paths
from nodes import LoadImage

from .feature_textures import KEYS, STATES, key_alpha, save_take
from .sprite_ops import pil_rgb, region_rect


GUIDES_KEY = "vn_face_guides"
FEATURES = ("eye_left", "eye_right", "mouth")  # Left and right as seen on the canvas.
DEFAULT_BOXES = ((91, 78, 15, 7), (117, 73, 17, 8), (110, 98, 10, 5))
FIELDS = {
    f"{name}_{axis}": (
        "FLOAT",
        {"default": value / 250, "min": 0.0, "max": 1.0, "step": .001, "round": .001},
    )
    for name, box in zip(FEATURES, DEFAULT_BOXES)
    for axis, value in zip(("x", "y", "width", "height"), box)
}


class VNPH3LoadRegisteredExpression(LoadImage):
    RETURN_TYPES = ("IMAGE", "MASK", "VNPH3_GUIDES")
    RETURN_NAMES = ("IMAGE", "MASK", "embedded_guides")
    CATEGORY = "VN / P-H3 Portraits"

    def load_image(self, image):
        pixels, mask = super().load_image(image)
        guides = None
        try:
            with Image.open(folder_paths.get_annotated_filepath(image)) as source:
                saved = json.loads(source.info.get(GUIDES_KEY, "null"))
                if saved and saved.get("size") == [pixels.shape[2], pixels.shape[1]]:
                    guides = saved["boxes"]
        except (OSError, ValueError, KeyError, AttributeError):
            pass
        return pixels, mask, guides


class VNPH3FaceGuides:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "portrait": ("IMAGE",),
                "use_embedded_guides": ("BOOLEAN", {"default": True}),
                **FIELDS,
                "edit_size": ("INT", {"default": 2048, "min": 256, "max": 4096, "step": 32}),
            },
            "optional": {"embedded_guides": ("VNPH3_GUIDES",)},
        }

    RETURN_TYPES = ("VNPH3_REGIONS", "IMAGE")
    RETURN_NAMES = ("regions", "region_preview")
    FUNCTION = "locate"
    CATEGORY = "VN / P-H3 Portraits"

    def locate(self, portrait, use_embedded_guides, edit_size, embedded_guides=None, **fields):
        if portrait.shape[0] != 1:
            raise ValueError("Use one expression image.")
        image = portrait[0].detach().cpu().numpy()
        height, width = image.shape[:2]
        guides = embedded_guides if use_embedded_guides and embedded_guides else {
            name: [fields[f"{name}_{axis}"] for axis in ("x", "y", "width", "height")]
            for name in FEATURES
        }
        boxes = {name: region_rect(guides[name], width, height) for name in FEATURES}
        left, right, mouth = (boxes[name] for name in FEATURES)
        if left[2] > right[0]:
            raise ValueError("Eye boxes must be separate, in canvas order from left to right.")
        if any(max(eye[0], mouth[0]) < min(eye[2], mouth[2])
               and max(eye[1], mouth[1]) < min(eye[3], mouth[3]) for eye in (left, right)):
            raise ValueError("The mouth box must not overlap either eye box.")
        eye_box = (left[0], min(left[1], right[1]), right[2], max(left[3], right[3]))
        # Include some skin context in the P-H3 crops, while keeping the guides tight.
        def padded(box):
            x, y, r, b = box
            px, py = max(1, round((r-x)*.10)), max(1, round((b-y)*.30))
            return max(0, x-px), max(0, y-py), min(width, r+px), min(height, b+py)

        preview = pil_rgb(image)
        draw = ImageDraw.Draw(preview)
        thickness = max(1, round(width / 750))
        for name, color in zip(FEATURES, ("lime", "cyan", "red")):
            x, y, r, b = boxes[name]
            draw.rectangle((x, y, r-1, b-1), outline=color, width=thickness)
        regions = {"size": (width, height), "eye_box": padded(eye_box), "mouth_box": padded(mouth),
                   "edit_size": edit_size, "boxes": boxes, "guides": guides}
        return regions, torch.from_numpy(np.array(preview, dtype=np.float32) / 255).unsqueeze(0)


class VNPH3SaveAnimationPair:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "expression": ("IMAGE",),
                "regions": ("VNPH3_REGIONS",),
                "output_prefix": ("STRING", {"default": "PH3_Portraits/CustomExpressions/Animation"}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "VN / P-H3 Portraits"

    def save(self, expression, regions, output_prefix, prompt=None, extra_pnginfo=None):
        import cv2

        if expression.shape[0] != 1 or expression.shape[-1] != 4:
            raise ValueError("Connect a single transparent RGBA expression to the animation export.")
        rgba = np.uint8(np.round(np.clip(expression[0].detach().cpu().numpy(), 0, 1) * 255))
        mask = np.zeros(rgba.shape[:2], dtype=np.uint8)
        for x, y, r, b in regions["boxes"].values():
            mask[y:b, x:r] = 255
        mask[rgba[..., 3] == 0] = 0
        base = rgba.copy()
        radius = max(2, round(min(regions["size"]) / 125))
        base[..., :3] = cv2.inpaint(rgba[..., :3].copy(), mask, radius, cv2.INPAINT_TELEA)
        saved_guides = {"size": regions["size"], "boxes": regions["guides"]}
        images = {"base_without_features": Image.fromarray(base), "expression_for_03": Image.fromarray(rgba)}
        return save_take(images, output_prefix, {GUIDES_KEY: saved_guides}, prompt, extra_pnginfo)


def visible_crop(image):
    box = image.getchannel("A").point(lambda a: 255 if a >= 38 else 0).getbbox()
    if not box:
        raise ValueError("A generated feature is missing. Check the region preview and key color.")
    return image.crop(box)


def separate_eyes(image):
    pair = visible_crop(image)
    alpha = np.asarray(pair.getchannel("A"))
    width = pair.width
    start, end = round(width * .30), round(width * .70)
    clear = np.flatnonzero(np.max(alpha[:, start:end], axis=0, initial=0) < 38) + start
    if not clear.size:
        raise ValueError("The generated eye plate must contain two separate eyes. Adjust the guides or change the seed.")
    split = min(clear, key=lambda x: abs(x - width / 2))
    return visible_crop(pair.crop((0, 0, split, pair.height))), visible_crop(pair.crop((split, 0, width, pair.height)))


def place_states(canvases, art, box):
    x, y, r, b = box
    width, height = r-x, b-y
    scale = min(width / max(part.width for part in art.values()),
                height / max(part.height for part in art.values()))
    for state, part in art.items():
        w, h = max(1, round(part.width * scale)), max(1, round(part.height * scale))
        resized = part.convert("RGBa").resize((w, h), Image.Resampling.LANCZOS).convert("RGBA")
        canvases[state].paste(resized, (x + (width-w)//2, y + (height-h)//2))


class VNPH3ExportRegisteredFeatures:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                **{state: ("IMAGE",) for state in STATES},
                "regions": ("VNPH3_REGIONS",),
                "key_color": ("STRING", {"default": "magenta"}),
                "output_prefix": ("STRING", {"default": "PH3_Portraits/FeatureTextures"}),
                "key_tolerance": ("FLOAT", {"default": .12, "min": 0, "max": .5, "step": .01}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "VN / P-H3 Portraits"

    def save(self, regions, key_color, output_prefix, key_tolerance, prompt=None, extra_pnginfo=None, **plates):
        if key_color not in KEYS:
            raise ValueError("Choose magenta, green or blue in the feature-reference node.")
        images = {}
        for state in STATES:
            tensor = plates[state]
            if tensor.ndim != 4 or tensor.shape[0] != 1:
                raise ValueError("Use one generated feature plate per state.")
            rgb = np.clip(tensor[0, ..., :3].detach().cpu().numpy(), 0, 1)
            images[state] = Image.fromarray(np.uint8(np.round(key_alpha(rgb, key_color, key_tolerance) * 255)))
        canvases = {state: Image.new("RGBA", regions["size"]) for state in STATES}
        eyes = {state: separate_eyes(images[state]) for state in STATES[3:]}
        for index, name in enumerate(FEATURES[:2]):
            place_states(canvases, {state: pair[index] for state, pair in eyes.items()},
                         regions["boxes"][name])
        place_states(canvases, {state: visible_crop(images[state]) for state in STATES[:3]},
                     regions["boxes"]["mouth"])
        saved_guides = {"size": regions["size"], "boxes": regions["guides"]}
        return save_take(canvases, output_prefix, {GUIDES_KEY: saved_guides}, prompt, extra_pnginfo)
