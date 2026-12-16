"""Deterministic sprite operations. No model downloads, inference or remote calls."""

import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage


def as_rgb(array):
    array = np.asarray(array, dtype=np.float32)
    if array.ndim != 3 or array.shape[-1] < 3:
        raise ValueError("Expected one H x W x RGB image.")
    return np.clip(array[..., :3], 0, 1)


def pil_rgb(array):
    return Image.fromarray(np.uint8(np.round(as_rgb(array) * 255)), "RGB")


def prepare_reference(image, transparency, width, height):
    """LoadImage MASK is transparency (1-alpha), not foreground opacity."""
    rgb = as_rgb(image)
    transparency = np.asarray(transparency, dtype=np.float32)
    if transparency.shape != rgb.shape[:2]:
        # LoadImage returns a 64x64 zero mask for files without an alpha channel.
        transparency = np.asarray(Image.fromarray(transparency, "F").resize(
            (rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST
        ))
    rgb = rgb * (1 - transparency[..., None]) + transparency[..., None]
    source = pil_rgb(rgb)
    scale = min(width / source.width, height / source.height)
    size = (max(1, round(source.width * scale)), max(1, round(source.height * scale)))
    source = source.resize(size, Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (width, height), "white")
    canvas.paste(source, ((width - size[0]) // 2, (height - size[1]) // 2))
    return np.asarray(canvas).astype(np.float32) / 255


def region_rect(values, width, height):
    x, y, w, h = [float(v) for v in values]
    if not (0 <= x < 1 and 0 <= y < 1 and w > 0 and h > 0 and x + w <= 1.00001 and y + h <= 1.00001):
        raise ValueError("Region must fit within its parent: x/y >= 0, width/height > 0, x+width and y+height <= 1.")
    left, top = round(x * width), round(y * height)
    right, bottom = round((x + w) * width), round((y + h) * height)
    if right <= left or bottom <= top:
        raise ValueError("Region is smaller than one pixel; enlarge it.")
    return left, top, right, bottom


def mask_for_box(size, box, feather):
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rectangle((box[0], box[1], box[2] - 1, box[3] - 1), fill=255)
    if feather:
        # Feather inward only, keeping every pixel outside the rectangle untouched.
        blurred = mask.filter(ImageFilter.GaussianBlur(float(feather)))
        mask = Image.fromarray(np.minimum(np.asarray(mask), np.asarray(blurred)))
    return np.asarray(mask).astype(np.float32) / 255


def build_regions(image, face, eyes, mouth, feather=0, edit_size=1024):
    image = as_rgb(image)
    h, w = image.shape[:2]
    face_box = region_rect(face, w, h)
    fx, fy, fr, fb = face_box
    fw, fh = fr - fx, fb - fy
    local_eye = region_rect(eyes, fw, fh)
    local_mouth = region_rect(mouth, fw, fh)
    eye_box = tuple(v + (fx if i % 2 == 0 else fy) for i, v in enumerate(local_eye))
    mouth_box = tuple(v + (fx if i % 2 == 0 else fy) for i, v in enumerate(local_mouth))
    eye_mask = mask_for_box((w, h), eye_box, feather)
    mouth_mask = mask_for_box((w, h), mouth_box, feather)
    if np.any((eye_mask > 0) & (mouth_mask > 0)):
        raise ValueError("Eye and mouth regions overlap. Separate them before exporting independent layers.")
    # Fit the head to a square without stretching its anatomy.
    scale = min(edit_size / fw, edit_size / fh)
    crop_w, crop_h = max(1, round(fw * scale)), max(1, round(fh * scale))
    pad_x, pad_y = (edit_size - crop_w) // 2, (edit_size - crop_h) // 2
    crop = pil_rgb(image[fy:fb, fx:fr]).resize((crop_w, crop_h), Image.Resampling.NEAREST)
    reference = Image.new("RGB", (edit_size, edit_size), "white")
    reference.paste(crop, (pad_x, pad_y))
    preview = pil_rgb(image)
    draw = ImageDraw.Draw(preview)
    thickness = max(1, round(w / 400))
    for box, color, label in [(face_box, "cyan", "HEAD CROP"), (eye_box, "lime", "EYES"), (mouth_box, "red", "MOUTH")]:
        draw.rectangle((box[0], box[1], box[2] - 1, box[3] - 1), outline=color, width=thickness)
        draw.text((box[0] + 3, box[1] + 3), label, fill=color, stroke_width=1, stroke_fill="black")
    info = {
        "size": (w, h), "face_box": face_box, "eye_box": eye_box, "mouth_box": mouth_box,
        "eye_mask": eye_mask, "mouth_mask": mouth_mask, "edit_size": edit_size,
        "crop_size": (crop_w, crop_h), "pad": (pad_x, pad_y),
    }
    return np.asarray(reference).astype(np.float32) / 255, info, np.asarray(preview).astype(np.float32) / 255


def restore_edit(edited, regions):
    edited = pil_rgb(edited)
    side = regions["edit_size"]
    if edited.size != (side, side):
        raise ValueError(f"Edited head must be {side} x {side}; got {edited.size}. Keep reference resolution.")
    px, py = regions["pad"]
    cw, ch = regions["crop_size"]
    edited = edited.crop((px, py, px + cw, py + ch))
    x, y, right, bottom = regions["face_box"]
    edited = edited.resize((right - x, bottom - y), Image.Resampling.NEAREST)
    w, h = regions["size"]
    canvas = np.zeros((h, w, 3), np.float32)
    canvas[y:bottom, x:right] = np.asarray(edited).astype(np.float32) / 255
    return canvas


def white_matte(image, tolerance=18, policy="border_connected"):
    rgb = np.uint8(np.round(as_rgb(image) * 255))
    white = rgb.min(axis=-1) >= (255 - int(tolerance))
    if policy == "opaque":
        return np.ones(white.shape, np.float32)
    if policy == "all_white":
        return (~white).astype(np.float32)
    if policy != "border_connected":
        raise ValueError("Unknown matte policy.")
    seed = np.zeros_like(white)
    seed[0] = white[0]
    seed[-1] = white[-1]
    seed[:, 0] = white[:, 0]
    seed[:, -1] = white[:, -1]
    background = ndimage.binary_propagation(seed, mask=white)
    return (~background).astype(np.float32)


def compose_pack(posed, regions, edits, tolerance=18, policy="border_connected", foreground_alpha=None):
    posed = as_rgb(posed)
    h, w = posed.shape[:2]
    if regions["size"] != (w, h):
        raise ValueError("Face regions and posed character have different canvas sizes.")
    if foreground_alpha is None:
        alpha = white_matte(posed, tolerance, policy)
    else:
        alpha = np.asarray(foreground_alpha, dtype=np.float32)
        if alpha.shape != (h, w):
            raise ValueError("Optional foreground_alpha must match the posed image and use white=visible.")
        alpha = np.clip(alpha, 0, 1)
    restored = {name: restore_edit(value, regions) for name, value in edits.items()}
    eye_mask, mouth_mask = regions["eye_mask"], regions["mouth_mask"]
    face_mask = np.maximum(eye_mask, mouth_mask)
    base = posed * (1 - face_mask[..., None]) + restored["blank_face"] * face_mask[..., None]
    pack = {"portrait": np.dstack((posed, alpha)), "base": np.dstack((base, alpha))}
    # Skin-backed replacement patches, transparent everywhere outside their mask.
    for name in ["mouth_open", "mouth_half_closed", "mouth_closed", "eyes_open", "eyes_closed"]:
        mask = eye_mask if name.startswith("eyes_") else mouth_mask
        pack[name] = np.dstack((restored[name], mask * alpha))
    return pack


def resize_rgba(array, max_side, resize_filter="nearest"):
    image = Image.fromarray(np.uint8(np.round(np.clip(array, 0, 1) * 255)), "RGBA")
    if max_side > 0 and max(image.size) != max_side:
        scale = max_side / max(image.size)
        size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
        if resize_filter == "lanczos":
            image = image.convert("RGBa").resize(size, Image.Resampling.LANCZOS).convert("RGBA")
        elif resize_filter == "nearest":
            image = image.resize(size, Image.Resampling.NEAREST)
        else:
            raise ValueError("Choose lanczos or nearest for RGBA resizing.")
    return image


def export_pack(pack, output_root, prefix, max_side, regions, resize_filter="nearest"):
    # ComfyUI's configured output directory is the sole permitted save root.
    prefix = str(prefix).replace("\\", "/").strip("/")
    parts = prefix.split("/")
    if not prefix or any(p in ("", ".", "..") or not re.fullmatch(r"[A-Za-z0-9 _.-]+", p) for p in parts):
        raise ValueError("Use a relative output prefix with letters, numbers, spaces, dots, dashes or underscores.")
    root = Path(output_root).resolve()
    parent = root.joinpath(*parts).resolve()
    if not parent.is_relative_to(root):
        raise ValueError("Output prefix must stay inside ComfyUI/output.")
    parent.mkdir(parents=True, exist_ok=True)
    counter = 1
    # Atomic reservation avoids overwrites even if separate queues export together.
    while True:
        folder = parent / f"take_{counter:04d}"
        try:
            folder.mkdir()
            break
        except FileExistsError:
            counter += 1
    images = {name: resize_rgba(value, max_side, resize_filter) for name, value in pack.items()}
    for name, image in images.items():
        image.save(folder / f"{name}.png")
    # Save all six eye/mouth combinations so alignment/state mistakes are inspectable.
    previews = []
    for eye in ["eyes_open", "eyes_closed"]:
        for mouth in ["mouth_closed", "mouth_half_closed", "mouth_open"]:
            composite = images["base"].copy()
            composite.alpha_composite(images[eye])
            composite.alpha_composite(images[mouth])
            name = f"preview_{eye}_{mouth}"
            composite.save(folder / f"{name}.png")
            previews.append((name, composite))
    tile_w, tile_h = 300, 340
    sheet = Image.new("RGB", (tile_w * 3, tile_h * 2), "#303030")
    draw = ImageDraw.Draw(sheet)
    for index, (name, image) in enumerate(previews):
        x, y = (index % 3) * tile_w, (index // 3) * tile_h
        for cy in range(y + 30, y + tile_h, 16):
            for cx in range(x, x + tile_w, 16):
                color = "#aaaaaa" if ((cx - x) // 16 + (cy - y - 30) // 16) % 2 else "#dddddd"
                draw.rectangle((cx, cy, min(cx + 15, x + tile_w - 1), min(cy + 15, y + tile_h - 1)), fill=color)
        image.thumbnail((tile_w - 16, tile_h - 40), Image.Resampling.NEAREST)
        sheet.paste(image, (x + (tile_w - image.width) // 2, y + 30 + (tile_h - 30 - image.height) // 2), image)
        draw.text((x + 7, y + 8), name.replace("preview_", ""), fill="white")
    sheet.save(folder / "contact_sheet.png")
    metadata = {
        "format": "vn-ph3-portrait-pack-1", "canvas": list(images["base"].size),
        "layers": {name: f"{name}.png" for name in ["base", "eyes_open", "eyes_closed", "mouth_closed", "mouth_half_closed", "mouth_open"]},
        "draw_order": ["base", "eyes_<state>", "mouth_<state>"],
        "source_face_box": list(regions["face_box"]), "source_eye_box": list(regions["eye_box"]),
        "source_mouth_box": list(regions["mouth_box"]),
        "alpha_convention": "PNG opacity: 0 transparent, 255 visible; straight RGBA",
        "notes": "All layers use the same full canvas. Do not trim or recenter individual layers. Check generated anatomy, registration, white matte holes and blank-face cleanup before approval.",
    }
    (folder / "sprite_pack.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return folder
