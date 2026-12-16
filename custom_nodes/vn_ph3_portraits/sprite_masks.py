"""Portrait-sized, editable export masks and a matching LaMa body."""

import base64
import hashlib
import io
import json
import shutil

import cv2
import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from nodes import PreviewImage
from .contextual_faces import as_image, contact_sheet
from .feature_textures import save_take
from .lama_inpaint import MODEL_NAME, VNPH3LamaEraseFeatures
from .portrait_extraction import PortraitExtraction, read_portrait
from .portrait_variants import STATES, comparison_sheet


MASK_NAMES = (*STATES, "protect")
MASK_DIRECTORY = "sprite_masks"


def mask_path(directory, name):
    path = (directory / name).resolve()
    if not path.is_relative_to(directory):
        raise ValueError("Export masks and their backups must stay inside the mask folder.")
    return path


def mask_directory(paths):
    take = paths["reference"].parent.resolve()
    directory = (take / MASK_DIRECTORY).resolve()
    if not directory.is_relative_to(take):
        raise ValueError("Export masks must stay inside their portrait take.")
    return directory


def source_hashes(paths):
    return {name: hashlib.sha256(paths[name].read_bytes()).hexdigest() for name in (*STATES, "reference")}


def feature_regions(shape, guides):
    regions = {}
    for group, polygons in (("eyes", guides["eyes_open"]), ("mouth", [guides["mouth"]])):
        region = np.zeros(shape, np.uint8)
        for points in polygons:
            cv2.fillPoly(region, [np.asarray(points, np.int32)], 1)
        regions[group] = region.astype(bool)
    return regions


def draft_mask(extractor, frame, region, state):
    """Suggest a local silhouette; painted masks, rather than this guess, are authoritative."""
    face = frame[extractor.crop]
    try:
        skin = extractor.skin_color(face, region)
    except ValueError:
        # Flat art or fur can lack a skin ring; let the user refine the region.
        result = np.zeros(frame.shape[:2], np.uint8)
        result[extractor.crop][region] = 255
        return result
    contrast = np.max(abs(face[..., :3].astype(np.float32) - skin), axis=-1)
    strong = (contrast > 35) & region & (face[..., 3] > 0)
    points = np.column_stack(np.nonzero(region)[::-1])
    span = np.ptp(points, axis=0).max()
    radius = max(1, round(span * .01))
    if state == "eyes_closed":
        _, axes = np.linalg.eigh(np.cov(points.T))
        axis = axes[:, -1]
        length = max(3, round(span * .08))
        kernel = np.zeros((2 * length + 1, 2 * length + 1), np.uint8)
        center = np.array([length, length])
        offset = np.rint(axis * length / 2).astype(int)
        cv2.line(kernel, tuple(center - offset), tuple(center + offset), 1)
        strokes = ndimage.binary_opening(strong, iterations=radius)
        strokes = ndimage.binary_opening(strokes, structure=kernel)
    else:
        strokes = ndimage.binary_closing(strong, iterations=radius)
    labels, count = ndimage.label(strokes, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    sizes[0] = 0
    if sizes.any():
        core = labels == sizes.argmax()
        if state == "eyes_closed":
            selected = strong & (ndimage.distance_transform_edt(~core) <= max(1.5, span * .015))
        else:
            selected = ndimage.binary_fill_holes(core)
        selected = ndimage.binary_dilation(selected, iterations=radius) & region
    else:
        # An unusual palette or very thin drawing can need hand refinement.
        selected = region
    result = np.zeros(frame.shape[:2], np.uint8)
    result[extractor.crop][selected] = 255
    return result


def prepare_masks(paths, metadata):
    directory = mask_directory(paths)
    manifest_path = mask_path(directory, "manifest.json")
    hashes = source_hashes(paths)
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("source_sha256") != hashes:
            raise ValueError("These export masks belong to different portrait pixels. Restore the matching take.")
        return directory, manifest
    directory.mkdir(parents=True, exist_ok=True)
    reference, _ = read_portrait(paths["reference"])
    painted, _ = read_portrait(paths["painted_reference"])
    allowed = (painted[..., 3] < 255) & (reference[..., 3] == 255)
    extractor = PortraitExtraction(reference, metadata["guides"])
    for state in STATES:
        frame, _ = read_portrait(paths[state])
        regions = extractor.open_eyes if state.startswith("eyes") else (extractor.mouth,)
        mask = np.zeros(frame.shape[:2], np.uint8)
        for region in regions:
            mask = np.maximum(mask, draft_mask(extractor, frame, region, state))
        mask[~allowed] = 0
        Image.fromarray(mask).save(mask_path(directory, f"{state}.png"))
    Image.new("L", (reference.shape[1], reference.shape[0])).save(mask_path(directory, "protect.png"))
    manifest = {"version": 1, "revision": 1, "size": [reference.shape[1], reference.shape[0]],
                "source_sha256": hashes, "selection": "automatic draft"}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return directory, manifest


def read_masks(paths, metadata):
    directory, manifest = prepare_masks(paths, metadata)
    size = tuple(manifest["size"])
    masks = {}
    for name in MASK_NAMES:
        path = mask_path(directory, f"{name}.png")
        with Image.open(path) as image:
            if image.format != "PNG" or image.size != size:
                raise ValueError(f"{name}: keep the mask on the original {size[0]} x {size[1]} canvas.")
            masks[name] = np.array(image.convert("L"))
    return masks, manifest


def save_painted_masks(paths, metadata, encoded, revision):
    directory, manifest = prepare_masks(paths, metadata)
    if revision != manifest["revision"]:
        raise ValueError("The masks changed in another editor. Reopen them before saving.")
    if set(encoded) != set(MASK_NAMES):
        raise ValueError("Save all five sprite masks and the protection mask together.")
    size = tuple(manifest["size"])
    decoded = {}
    for name, value in encoded.items():
        if not isinstance(value, str) or len(value) > 40_000_000:
            raise ValueError("The mask image is too large.")
        data = base64.b64decode(value.removeprefix("data:image/png;base64,"), validate=True)
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "PNG" or image.size != size:
                raise ValueError("Keep every export mask on the original portrait canvas.")
            decoded[name] = image.convert("L")
    # Retain the prior revision so refining a mask never destroys the previous selection.
    backup = mask_path(directory, f"backups/revision_{manifest['revision']:04d}")
    backup.mkdir(parents=True, exist_ok=True)
    for name in (*[f"{name}.png" for name in MASK_NAMES], "manifest.json"):
        if not mask_path(backup, name).exists():
            shutil.copy2(mask_path(directory, name), mask_path(backup, name))
    for name, image in decoded.items():
        temporary = mask_path(directory, f"{name}.tmp.png")
        image.save(temporary)
        temporary.replace(mask_path(directory, f"{name}.png"))
    manifest.update(revision=revision + 1, selection="painted masks")
    temporary = mask_path(directory, "manifest.tmp.json")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(mask_path(directory, "manifest.json"))
    return manifest


def mask_stamps(paths):
    directory = mask_directory(paths)
    return tuple((name, path.stat().st_mtime_ns, path.stat().st_size)
                 for name in (*MASK_NAMES, "manifest")
                 if (path := mask_path(directory, f"{name}.json" if name == "manifest" else f"{name}.png")).is_file())


def clean_layers(source, portraits, masks, clean_rgb, guides, editing_mask=None):
    """No palette, eye count, orientation or face-coordinate assumptions in final masks."""
    regions = feature_regions(source.shape[:2], guides)
    protection = masks["protect"] > 0
    layers = {}
    for state, frame in portraits.items():
        mask = masks["mouth_closed" if state == "mouth_default" else state].copy()
        group = "eyes" if state.startswith("eyes") else "mouth"
        mask[protection | ~regions[group]] = 0
        mask[source[..., 3] < 255] = 0
        if editing_mask is not None:
            mask[~editing_mask] = 0
        layer = frame.copy()
        layer[..., 3] = np.uint8(np.rint(mask.astype(np.float32) * source[..., 3] / 255))
        layer[layer[..., 3] == 0] = 0
        layers[state] = layer
    erase = ((layers["eyes_open"][..., 3] > 0) | (layers["mouth_closed"][..., 3] > 0))
    body = source.copy()
    body[..., :3][erase] = clean_rgb[erase]
    return body, layers, erase


def export_clean_take(relative, paths, metadata, output_prefix, preview_size, prompt=None, extra_pnginfo=None):
    masks, manifest = read_masks(paths, metadata)
    source, _ = read_portrait(paths["reference"])
    painted, _ = read_portrait(paths["painted_reference"])
    editing = painted[..., 3] < 255
    portraits = {state: read_portrait(paths[state])[0] for state in STATES}
    portraits["mouth_default"] = source
    # Build the actual erase selection before invoking the existing local model.
    _, _, erase = clean_layers(source, portraits, masks, source[..., :3], metadata["guides"], editing)
    if erase.any():
        original = as_image(source[..., :3])
        cleaned, _ = VNPH3LamaEraseFeatures().erase(
            original, torch.from_numpy(erase.astype(np.float32))[None], original,
            MODEL_NAME, 0, max(64, min(256, round(min(source.shape[:2]) * .125))),
        )
        clean_rgb = np.uint8(np.rint(cleaned[0].detach().cpu().numpy() * 255))
    else:
        clean_rgb = source[..., :3]
    body, layers, erase = clean_layers(source, portraits, masks, clean_rgb, metadata["guides"], editing)
    base = Image.fromarray(body)
    sprites = {name: Image.fromarray(pixels) for name, pixels in layers.items()}
    details = {"take_folder": relative, "master": "mouth_closed", "guides": metadata["guides"],
               "matte_version": 3, "body_fill": "local LaMa", "sprite_mask_revision": manifest["revision"],
               "sprite_mask_selection": manifest["selection"], "source_sha256": manifest["source_sha256"],
               "mask_sha256": {name: hashlib.sha256(mask.tobytes()).hexdigest() for name, mask in masks.items()},
               "feature_alpha_pixels": {name: int(np.count_nonzero(layer[..., 3])) for name, layer in layers.items()}}
    result = save_take({"body": base, **sprites}, output_prefix, {"vn_feature_extraction": details}, prompt, extra_pnginfo)
    face = tuple(metadata["guides"]["face"])
    for preview in (contact_sheet(base, sprites, preview_size), contact_sheet(base, sprites, preview_size, face),
                    comparison_sheet(base.crop(face), {name: image.crop(face) for name, image in sprites.items()}, preview_size)):
        result["ui"]["images"] += PreviewImage().save_images(as_image(np.asarray(preview)))["ui"]["images"]
    result["ui"]["sprite_mask_take"] = [relative]
    return result
