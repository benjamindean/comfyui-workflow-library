"""Reference/region controls and deterministic full-canvas facial-layer export."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .sprite_ops import (
    as_rgb, build_regions, compose_pack, export_pack, pil_rgb,
    prepare_reference, restore_edit, white_matte,
)


EXPRESSIONS = {
    "neutral": "a neutral relaxed expression with resting eyebrows, attentive open eyes and a small closed relaxed mouth",
    "happy": "a warm happy expression with softly lifted brows, cheerful open eyes and a small natural smile",
    "sad": "a restrained sad expression with raised inner brows, gently downturned open eyes and a small downturned mouth; no tears",
    "angry": "a restrained angry expression with lowered inward-sloping brows, focused open eyes and a tense small closed mouth",
    "surprised": "a surprised expression with raised brows, widened open eyes and a small rounded open mouth; no exaggerated jaw distortion",
    "worried": "a worried uneasy expression with slightly raised drawn-together brows, concerned open eyes and a tense small mouth",
}

PRESERVE = (
    "Keep the same character identity, iris colour, nose, head angle, framing, exact feature positions, "
    "face proportions, hair, hand occlusions, clothing, palette, linework and shading. "
    "No camera movement, translation, zoom, new texture or relighting. Keep the same image dimensions. "
)

STATES = {
    "blank_face": "Remove only the visible eye, eyelid, eyelash and mouth marks and replace them with matching face skin and shading. Keep the eyebrows, nose, hair and hands exactly as in the reference. This is an animation base with no eye/mouth features, not a new expression.",
    "eyes_open": "Change only the eyes to naturally open eyes with the same gaze, iris colour and eye design; retain the expression in the brows and the rest of the face.",
    "eyes_closed": "Change only the eyes to fully closed eyelids, no visible irises. Retain the expression in the brows, use matching simple eyelid linework and keep the mouth and cheeks unchanged.",
    "mouth_open": "Change only the mouth to an open speaking mouth with a clearly visible dark opening, not shouting. Keep the mouth centre and width, mood, eyes and eyebrows unchanged.",
    "mouth_half_closed": "Change only the mouth to a half-closed speaking mouth: lips partly together with a small narrow gap, distinctly smaller than the open speaking mouth and distinctly not fully closed. Keep the mouth centre, width, mood and all other features unchanged.",
    "mouth_closed": "Change only the mouth to a fully closed mouth with no visible teeth, tongue or opening, retaining this expression's mood, mouth centre and width. Keep the eyes and eyebrows unchanged.",
}


def single(image):
    if image.ndim != 4 or image.shape[0] != 1:
        raise ValueError("Use one reference image per run (batch size 1).")
    return image[0].detach().cpu().numpy()


def tensor(array):
    return torch.from_numpy(np.array(array, dtype=np.float32, copy=True)).unsqueeze(0)


def head_reference(image, regions):
    x, y, r, b = regions["face_box"]
    crop = pil_rgb(image[y:b, x:r]).resize(regions["crop_size"], Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (regions["edit_size"], regions["edit_size"]), "white")
    canvas.paste(crop, regions["pad"])
    return np.asarray(canvas).astype(np.float32) / 255


class VNPH3Prepare:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",), "transparency": ("MASK",),
            "canvas_size": ("INT", {"default": 2048, "min": 1536, "max": 3072, "step": 32}),
            "alpha_mode": (["auto", "use_input_alpha", "border_white", "opaque"],),
            "white_tolerance": ("INT", {"default": 18, "min": 0, "max": 100}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("reference_on_white", "foreground_alpha")
    FUNCTION = "prepare"
    CATEGORY = "VN / P-H3 Portraits"

    def prepare(self, image, transparency, canvas_size, alpha_mode, white_tolerance):
        if canvas_size % 32:
            raise ValueError("P-H3 canvas size must be a multiple of 32.")
        rgb = as_rgb(single(image))
        if transparency.shape[0] != 1:
            raise ValueError("Expected one input transparency mask.")
        trans = transparency[0].detach().cpu().numpy()
        white = prepare_reference(rgb, trans, canvas_size, canvas_size)
        if alpha_mode == "opaque":
            alpha = np.ones((canvas_size, canvas_size), np.float32)
        elif alpha_mode == "use_input_alpha" or (alpha_mode == "auto" and np.any(trans > 0)):
            # Padding is transparent. LoadImage masks use the inverse convention.
            if trans.shape != rgb.shape[:2]:
                trans = np.asarray(Image.fromarray(trans, "F").resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST))
            opacity = Image.fromarray(np.clip(1 - trans, 0, 1), "F")
            scale = min(canvas_size / rgb.shape[1], canvas_size / rgb.shape[0])
            size = (max(1, round(rgb.shape[1] * scale)), max(1, round(rgb.shape[0] * scale)))
            opacity = opacity.resize(size, Image.Resampling.NEAREST)
            matte = Image.new("F", (canvas_size, canvas_size), 0)
            matte.paste(opacity, ((canvas_size - size[0]) // 2, (canvas_size - size[1]) // 2))
            alpha = np.asarray(matte).astype(np.float32)
        else:
            alpha = white_matte(white, white_tolerance, "border_connected")
        return tensor(white), tensor(alpha)


class VNPH3Regions:
    @classmethod
    def INPUT_TYPES(cls):
        fields = {"portrait": ("IMAGE",)}
        defaults = {"face_x": .12, "face_y": .03, "face_width": .76, "face_height": .76,
                    "eyes_x": .18, "eyes_y": .30, "eyes_width": .64, "eyes_height": .21,
                    "mouth_x": .27, "mouth_y": .61, "mouth_width": .46, "mouth_height": .20}
        for name, value in defaults.items():
            fields[name] = ("FLOAT", {"default": value, "min": 0., "max": 1., "step": .005})
        fields["feather_pixels"] = ("INT", {"default": 0, "min": 0, "max": 16})
        fields["edit_size"] = ("INT", {"default": 2048, "min": 1536, "max": 3072, "step": 32})
        return {"required": fields}

    RETURN_TYPES = ("IMAGE", "VNPH3_REGIONS", "IMAGE")
    RETURN_NAMES = ("head_reference", "regions", "region_preview")
    FUNCTION = "regions"
    CATEGORY = "VN / P-H3 Portraits"

    def regions(self, portrait, feather_pixels, edit_size, **values):
        if edit_size % 32:
            raise ValueError("P-H3 edit size must be a multiple of 32.")
        boxes = [tuple(values[f"{name}_{field}"] for field in ("x", "y", "width", "height")) for name in ("face", "eyes", "mouth")]
        head, regions, preview = build_regions(single(portrait), *boxes, feather_pixels, edit_size)
        return tensor(head), regions, tensor(preview)


class VNPH3Expression:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "expression": (list(EXPRESSIONS),),
            "extra_instruction": ("STRING", {"default": "", "multiline": True}),
        }}

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("expression_prompt", "expression_name", "blank_face_prompt", "eyes_open_prompt", "eyes_closed_prompt", "mouth_open_prompt", "mouth_half_closed_prompt", "mouth_closed_prompt")
    FUNCTION = "prompts"
    CATEGORY = "VN / P-H3 Portraits"

    def prompts(self, expression, extra_instruction):
        mood = EXPRESSIONS[expression]
        prompt = "Edit <Picture 1>. Give this character " + mood + ". " + PRESERVE + extra_instruction
        states = tuple("Edit <Picture 1>. " + request + " " + PRESERVE + "Preserve the " + expression + " mood. " + extra_instruction for request in STATES.values())
        return (prompt, expression, *states)


class VNPH3ApplyExpression:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"portrait": ("IMAGE",), "edited_head": ("IMAGE",), "regions": ("VNPH3_REGIONS",)}}

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("expression_portrait", "expression_head_reference")
    FUNCTION = "apply"
    CATEGORY = "VN / P-H3 Portraits"

    def apply(self, portrait, edited_head, regions):
        rgb = as_rgb(single(portrait))
        if regions["size"] != (rgb.shape[1], rgb.shape[0]):
            raise ValueError("Regions must come from this portrait's canvas.")
        edited = restore_edit(single(edited_head), regions)
        mask = np.maximum(regions["eye_mask"], regions["mouth_mask"])[..., None]
        composed = rgb * (1 - mask) + edited * mask
        return tensor(composed), tensor(head_reference(composed, regions))


class VNPH3Export:
    @classmethod
    def INPUT_TYPES(cls):
        fields = {"portrait": ("IMAGE",), "regions": ("VNPH3_REGIONS",), "foreground_alpha": ("MASK",), "expression_name": ("STRING", {"default": "neutral"})}
        for state in STATES:
            fields[state] = ("IMAGE",)
        fields["output_prefix"] = ("STRING", {"default": "PH3_Portraits/character"})
        fields["export_max_side"] = ("INT", {"default": 1024, "min": 64, "max": 4096})
        return {"required": fields, "optional": {"resize_filter": (["lanczos", "nearest"],)}, "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"}}

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "VN / P-H3 Portraits"

    def save(self, portrait, regions, foreground_alpha, expression_name, output_prefix, export_max_side, prompt=None, extra_pnginfo=None, resize_filter="nearest", **heads):
        import folder_paths
        if foreground_alpha.shape[0] != 1:
            raise ValueError("Expected one alpha mask.")
        edits = {name: single(head) for name, head in heads.items()}
        pack = compose_pack(single(portrait), regions, edits, foreground_alpha=foreground_alpha[0].detach().cpu().numpy())
        prefix = output_prefix.rstrip("/\\") + "/" + expression_name
        root = Path(folder_paths.get_output_directory()).resolve()
        directory = export_pack(pack, root, prefix, export_max_side, regions, resize_filter)
        if prompt is not None:
            (directory / "generation_prompt.json").write_text(json.dumps(prompt, indent=2), encoding="utf-8")
        if extra_pnginfo and "workflow" in extra_pnginfo:
            (directory / "workflow.json").write_text(json.dumps(extra_pnginfo["workflow"], indent=2), encoding="utf-8")
        return {"ui": {"images": [{"filename": "contact_sheet.png", "subfolder": directory.relative_to(root).as_posix(), "type": "output"}]}}


NODE_CLASS_MAPPINGS = {c.__name__: c for c in (VNPH3Prepare, VNPH3Regions, VNPH3Expression, VNPH3ApplyExpression, VNPH3Export)}
NODE_DISPLAY_NAME_MAPPINGS = {"VNPH3Prepare": "P-H3 VN: Prepare Portrait / Alpha", "VNPH3Regions": "P-H3 VN: Face Regions", "VNPH3Expression": "P-H3 VN: Expression Preset", "VNPH3ApplyExpression": "P-H3 VN: Apply Only Facial Changes", "VNPH3Export": "P-H3 VN: Export Portrait + Facial Layers"}
