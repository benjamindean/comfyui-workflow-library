"""Generate isolated feature plates and export exactly five transparent textures."""
import json
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from scipy import ndimage

from .sprite_ops import pil_rgb

KEYS = {"magenta": (255, 0, 255), "green": (0, 255, 0), "blue": (0, 0, 255)}
STATES = ("mouth_open", "mouth_half_closed", "mouth_closed", "eyes_open", "eyes_closed")


class VNPH3FeatureReferences:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"portrait": ("IMAGE",), "regions": ("VNPH3_REGIONS",), "key_color": (list(KEYS),)}}

    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING", "STRING", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("eyes_reference", "mouth_reference", *(s+"_prompt" for s in STATES), "key_color")
    FUNCTION = "prepare"
    CATEGORY = "VN / P-H3 Portraits"

    def prepare(self, portrait, regions, key_color):
        if portrait.shape[0] != 1:
            raise ValueError("Upload one expression image.")
        image = pil_rgb(portrait[0].detach().cpu().numpy())
        if image.size != tuple(regions["size"]):
            raise ValueError("The regions must belong to this expression image.")
        side = regions["edit_size"]
        plates = []
        for name in ("eye_box", "mouth_box"):
            crop = image.crop(regions[name])
            scale = .90 * side / max(crop.size)
            size = (max(1, round(crop.width*scale)), max(1, round(crop.height*scale)))
            crop = crop.resize(size, Image.Resampling.LANCZOS)
            plate = Image.new("RGB", (side, side), KEYS[key_color])
            plate.paste(crop, ((side-size[0])//2, (side-size[1])//2))
            plates.append(torch.from_numpy(np.array(plate, dtype=np.float32)/255).unsqueeze(0))
        rgb = " ".join(str(v) for v in KEYS[key_color])
        bg = f" Replace everything surrounding the feature with a perfectly flat vivid {key_color} background, RGB {rgb}. No skin, face, nose, hair, text, shadows or background texture. Keep the feature position and scale."
        requests = {
            "mouth_open": "Isolate only this character's mouth as a standalone mouth texture. Draw an open speaking mouth with a clearly visible dark opening, matching the mouth design and emotion in its corners. Preserve teeth and tongue colors.",
            "mouth_half_closed": "Isolate only this character's mouth as a standalone mouth texture. Draw a half-closed speaking mouth: a small narrow visible opening, smaller than an open mouth and not completely closed. Match the lip design and emotion in the corners.",
            "mouth_closed": "Draw only a simple thin closed-lip contour as a standalone mouth texture. The upper and lower lips touch continuously, with zero space between them. No teeth, tongue, white tooth-shaped area, smile opening or oral cavity. Match this character's mouth linework.",
            "eyes_open": "Isolate only the two eyes and their eyelids as a standalone eye texture. Keep both eyes naturally open, with the same iris color, eye shapes, gaze and eyelash linework. Preserve the whites inside the eyes. Erase the eyebrows.",
            "eyes_closed": "Isolate only the two eyes and their eyelids as a standalone eye texture. Close both eyes completely, with matching closed eyelid shapes and eyelash linework, no visible irises or eye whites. Erase the eyebrows.",
        }
        return (*plates, *("Edit <Picture 1>. "+requests[s]+bg for s in STATES), key_color)


def key_alpha(rgb, key_color, tolerance=.12, softness=.16):
    key = np.asarray(KEYS[key_color], dtype=np.float32)/255
    distance = np.max(np.abs(rgb-key), axis=-1)
    alpha = np.clip((distance-tolerance)/softness, 0, 1)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    if key_color == "magenta":
        fringe = (np.minimum(r, b)-g > .15) & (np.maximum(r, b) > .60)
    elif key_color == "green":
        fringe = (g-np.maximum(r, b) > .15) & (g > .60)
    else:
        fringe = (b-np.maximum(r, g) > .15) & (b > .60)
    screen = alpha == 0
    # Clean key-colored halos connected to known screen pixels. Contained iris
    # colors remain protected by the surrounding non-key linework and sclera.
    screen = ndimage.binary_propagation(screen, mask=screen | fringe)
    alpha[screen] = 0
    labels, count = ndimage.label(alpha > .20)
    areas = np.bincount(labels.ravel()); areas[0] = 0
    ids = np.flatnonzero(areas >= max(12, rgb.shape[0]*rgb.shape[1]*.00001))
    keep = ndimage.binary_dilation(np.isin(labels, ids), iterations=2)
    alpha *= keep
    # Undo the key-colored matte at antialiased boundaries.
    foreground = np.clip((rgb-(1-alpha[..., None])*key)/np.maximum(alpha[..., None], 1/255), 0, 1)
    foreground[alpha == 0] = 0
    return np.dstack((foreground, alpha))


class VNPH3ExportFeatureTextures:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {**{s: ("IMAGE",) for s in STATES},
                             "key_color": ("STRING", {"default": "magenta"}),
                             "output_prefix": ("STRING", {"default": "PH3_Portraits/FeatureTextures"}),
                             "texture_max_side": ("INT", {"default": 250, "min": 32, "max": 4096}),
                             "key_tolerance": ("FLOAT", {"default": .12, "min": 0, "max": .5, "step": .01})},
                "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"}}

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "VN / P-H3 Portraits"

    def save(self, key_color, output_prefix, texture_max_side, key_tolerance,
             prompt=None, extra_pnginfo=None, **plates):
        if key_color not in KEYS:
            raise ValueError("Choose magenta, green or blue in the feature-reference node.")
        images = {}
        for state in STATES:
            tensor = plates[state]
            if tensor.ndim != 4 or tensor.shape[0] != 1:
                raise ValueError("Use one generated feature plate per state.")
            rgb = np.clip(tensor[0, ..., :3].detach().cpu().numpy(), 0, 1)
            images[state] = key_alpha(rgb, key_color, key_tolerance)
        boxes = {}
        for group in (STATES[:3], STATES[3:]):
            shapes = {images[s].shape for s in group}
            if len(shapes) != 1:
                raise ValueError("Use the same generation dimensions for states in a group.")
            union = np.maximum.reduce([images[s][..., 3] for s in group]) > .10
            yy, xx = np.where(union)
            if not len(xx):
                raise ValueError("No feature pixels remain. Inspect the generated plates or lower key tolerance.")
            pad = max(4, round(max(xx.max()-xx.min()+1, yy.max()-yy.min()+1)*.015))
            h, w = union.shape
            box = (max(0, int(xx.min())-pad), max(0, int(yy.min())-pad),
                   min(w, int(xx.max())+pad+1), min(h, int(yy.max())+pad+1))
            for s in group: boxes[s] = box
        textures = {}
        for state in STATES:
            x,y,r,b = boxes[state]
            image = Image.fromarray(np.uint8(np.round(images[state][y:b,x:r]*255)))
            scale = texture_max_side/max(image.size)
            size = (max(1, round(image.width*scale)), max(1, round(image.height*scale)))
            image = image.convert("RGBa").resize(size, Image.Resampling.LANCZOS).convert("RGBA")
            image.info["feature_texture"] = {"state":state,"crop":boxes[state],"key_color":key_color}
            textures[state] = image
        return save_take(textures, output_prefix, {}, prompt, extra_pnginfo)


def save_take(images, output_prefix, metadata, prompt, extra_pnginfo):
    import folder_paths

    prefix = str(output_prefix).replace("\\", "/").strip("/")
    parts = prefix.split("/")
    if not prefix or any(p in ("", ".", "..") or not re.fullmatch(r"[A-Za-z0-9 _.-]+", p) for p in parts):
        raise ValueError("Use a relative output prefix inside ComfyUI output.")
    root = Path(folder_paths.get_output_directory()).resolve()
    parent = root.joinpath(*parts).resolve()
    if not parent.is_relative_to(root):
        raise ValueError("Output must stay inside ComfyUI output.")
    parent.mkdir(parents=True, exist_ok=True)
    for number in range(1, 1_000_000):
        directory = parent / f"take_{number:04d}"
        try:
            directory.mkdir()
            break
        except FileExistsError:
            continue
    else:
        raise ValueError("The output folder has reached its take limit.")
    previews = []
    try:
        for name, image in images.items():
            info = PngInfo()
            for key, value in {**(extra_pnginfo or {}), **image.info, **metadata}.items():
                info.add_text(key, json.dumps(value))
            if prompt is not None:
                info.add_text("prompt", json.dumps(prompt))
            filename = f"{name}.png"
            image.save(directory / filename, pnginfo=info)
            previews.append({"filename": filename, "subfolder": directory.relative_to(root).as_posix(), "type": "output"})
    except Exception:
        for name in images:
            (directory / f"{name}.png").unlink(missing_ok=True)
        directory.rmdir()
        raise
    return {"ui": {"images": previews}}
