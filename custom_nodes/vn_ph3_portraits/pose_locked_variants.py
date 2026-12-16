"""Keep portrait geometry fixed while applying local P-H3 feature edits."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

import folder_paths
from nodes import PreviewImage
from .contextual_faces import as_bytes, as_image
from .feature_textures import save_take
from .lama_inpaint import selection_mask
from .masked_portrait_extraction import (
    LAYOUTS, VNPH3ExtractPortraitFeaturesFromMask, guides_from_mask, skin_sample,
)
from .portrait_extraction import PortraitExtraction, output_files, read_portrait
from .portrait_variants import STATES, comparison_sheet
from .sprite_masks import export_clean_take, mask_stamps


TAKE_FILES = (*STATES, "reference", "painted_reference")
GENERATED_STATES = ("eyes_closed", "mouth_half_open", "mouth_open")
SOURCE_STATES = ("eyes_open", "mouth_closed")


class VNPH3PadPortraitForEdits:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",)}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "pad"
    CATEGORY = "VN / P-H3 Portraits"
    DESCRIPTION = "Pad only the bottom and right to a multiple of 64; keep source pixels and scale unchanged."

    def pad(self, image):
        height, width = image.shape[1:3]
        return (F.pad(image[..., :3].movedim(-1, 1), (0, (-width) % 64, 0, (-height) % 64), value=1).movedim(1, -1),)


def candidate_pixels(image, size):
    pixels = as_bytes(image, 3)
    height, width = size
    expected = height + (-height) % 64, width + (-width) % 64
    if pixels.shape[:2] not in ((height, width), expected):
        raise ValueError("The edit must use the padded original canvas. Do not resize or reframe individual states.")
    return pixels[:height, :width]


def lock_feature_pixels(source, edited_face, region, face_box, skin_rgb):
    left, top, right, bottom = face_box
    original = source[top:bottom, left:right, :3].astype(np.float32)
    edited = edited_face[..., :3].astype(np.float32)
    ring = ndimage.binary_dilation(region, iterations=12) & ~region
    ring &= source[top:bottom, left:right, 3] >= 250
    ring &= np.max(abs(original-skin_rgb), axis=-1) <= 36
    if np.count_nonzero(ring) >= 32:
        offset = np.clip(np.median(original[ring]-edited[ring], axis=0), -32, 32)
        edited = np.clip(edited+offset, 0, 255)
    else:
        offset = np.zeros(3)
    feather = np.clip(cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 5) / 2, 0, 1)
    patch = np.uint8(np.rint(original + (edited-original) * feather[..., None]))
    result = source.copy()
    result[top:bottom, left:right, :3][region] = patch[region]
    return result, offset.round(3).tolist()


class VNPH3SavePoseLockedPortraitVariants:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "reference": ("IMAGE",),
            "painted_reference": ("IMAGE",),
            "erase_mask": ("MASK",),
            "foreground": ("MASK",),
            **{state: ("IMAGE",) for state in GENERATED_STATES},
            "eye_layout": (LAYOUTS,),
            "output_prefix": ("STRING", {"default": "PH3_Portraits/FullPortraitVariants"}),
            "preview_size": ("INT", {"default": 250, "min": 96, "max": 720}),
        }, "optional": {
            "similarity_cutoff": ("FLOAT", {
                "default": .90, "min": 0.0, "max": 1.0, "step": .01,
                "tooltip": "Minimum head-match similarity. Lower values allow more redraw variation. The translation limit is separate.",
            }),
        }, "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("take_folder",)
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "VN / P-H3 Portraits"
    DESCRIPTION = (
        "Reuse the original open eyes and closed mouth without generation. "
        "Apply the blink and two quiet-speech candidates only inside their painted eye or mouth region. "
        "Preserve original RGB everywhere else and reuse one source alpha for all five portraits. "
        "Saves the matching original and painted mask, then passes this exact take folder to sprite extraction."
    )

    def save(self, reference, painted_reference, erase_mask, foreground, eye_layout,
             output_prefix, preview_size, prompt=None, extra_pnginfo=None, similarity_cutoff=.90, **variants):
        marked, _ = selection_mask(reference, erase_mask, painted_reference, 0)
        rgb = as_bytes(reference, 3)
        height, width = rgb.shape[:2]
        if tuple(foreground.shape) != (1, height, width):
            raise ValueError("Estimate the foreground once from the original expression, at its original size.")
        alpha = np.uint8(np.rint(np.clip(foreground[0].detach().cpu().numpy(), 0, 1)*255))
        if alpha.max() < 239:
            raise ValueError("ToonOut did not find a usable foreground in the original expression.")
        source = np.dstack((rgb, alpha))
        guides = guides_from_mask(marked, eye_layout)
        guides["skin_rgb"] = skin_sample(source, guides)
        extractor = PortraitExtraction(source, guides)
        # Generated edits can drift slightly before their feature pixels are
        # copied onto the unchanged original. Scale this correction to the face.
        max_edit_shift = max(4, min(extractor.width, extractor.height) * .02)
        selected = marked[extractor.crop]
        eye_region = np.logical_or.reduce(extractor.open_eyes) & selected
        mouth_region = extractor.mouth & selected
        portraits, registration, color_offsets = {}, {}, {}
        for state in STATES:
            if state in SOURCE_STATES:
                portraits[state] = Image.fromarray(source.copy())
                registration[state] = {"correlation": 1.0, "offset": [0, 0], "source": "unchanged original"}
                color_offsets[state] = [0, 0, 0]
                continue
            candidate = np.dstack((candidate_pixels(variants[state], (height, width)), alpha))
            # Candidate context is discarded after registration. Modest redraws
            # outside the painted feature must not veto a well-aligned patch.
            aligned, registration[state] = extractor.align(
                candidate, state, max_shift=max_edit_shift, minimum_correlation=similarity_cutoff,
            )
            region = eye_region if state.startswith("eyes_") else mouth_region
            locked, color_offsets[state] = lock_feature_pixels(source, aligned, region, extractor.face, guides["skin_rgb"])
            portraits[state] = Image.fromarray(locked)

        painted = np.dstack((rgb, np.uint8(~marked)*255))
        metadata = {"vn_portrait_variants": {
            "kind": "pose_locked", "version": 1, "size": [width, height],
            "eye_layout": eye_layout, "guides": guides,
            "reference_rgba_sha256": hashlib.sha256(source.tobytes()).hexdigest(),
            "source_rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
            "painted_regions_sha256": hashlib.sha256(marked.tobytes()).hexdigest(),
            "local_registration": registration, "local_skin_offsets": color_offsets,
            "generation_alignment_limit_px": max_edit_shift,
            "generation_alignment_min_correlation": similarity_cutoff,
            "unmarked_rgb_preserved": True, "shared_alpha": True,
            "source_states": list(SOURCE_STATES), "generated_states": list(GENERATED_STATES),
        }}
        result = save_take(
            {**portraits, "reference": Image.fromarray(source), "painted_reference": Image.fromarray(painted)},
            output_prefix, metadata, prompt, extra_pnginfo,
        )
        # Pass the directory allocated by save_take, never a guessed number or
        # 'latest': another queued run may have saved a different take by then.
        result["result"] = (result["ui"]["images"][0]["subfolder"],)
        preview = comparison_sheet(Image.fromarray(source), portraits, preview_size)
        result["ui"]["images"] += PreviewImage().save_images(as_image(np.asarray(preview)))["ui"]["images"]
        return result


def resolve_pose_locked_take(take_folder):
    root = Path(folder_paths.get_output_directory()).resolve()
    text = take_folder.strip()
    requested = Path(text)
    if not text or ".." in requested.parts or (requested.anchor and not requested.is_absolute()):
        raise ValueError("Choose a take inside ComfyUI output, or use PH3_Portraits/FullPortraitVariants/latest.")
    directory = (root / requested).resolve()
    if not directory.is_relative_to(root):
        raise ValueError("The selected take must be inside ComfyUI output.")
    if requested.name == "latest":
        candidates = [path for path in directory.parent.glob("take_*")
                      if path.is_dir() and path.name[5:].isdigit()
                      and all((path / f"{name}.png").is_file() for name in TAKE_FILES)]
        if not candidates:
            raise ValueError("No complete take was found. Reopen the updated workflow 03 from Workflows and run it to save the five portraits, reference.png and painted_reference.png together.")
        directory = max(candidates, key=lambda path: int(path.name[5:]))
    missing = [f"{name}.png" for name in TAKE_FILES if not (directory / f"{name}.png").is_file()]
    if missing:
        raise ValueError(
            f"Missing files in {directory.relative_to(root).as_posix()}: {', '.join(missing)}. "
            "Old five-file takes cannot supply the original expression and painted mask. "
            "Reopen the updated workflow 03 from Workflows and run it; its final step now extracts sprites automatically."
        )
    paths = output_files(directory.relative_to(root).as_posix(), TAKE_FILES)
    with Image.open(paths["reference"]) as image:
        metadata = json.loads(image.info.get("vn_portrait_variants", "{}"))
    if metadata.get("kind") != "pose_locked" or metadata.get("version") != 1:
        raise ValueError("Use a new pose-locked take from the updated workflow 03.")
    return directory.relative_to(root).as_posix(), paths, metadata


class VNPH3ExtractPoseLockedTake:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "take_folder": ("STRING", {"default": "PH3_Portraits/FullPortraitVariants/latest"}),
            "output_prefix": ("STRING", {"default": "PH3_Portraits/ExtractedFaceLayers"}),
            "preview_size": ("INT", {"default": 250, "min": 96, "max": 720}),
        }, "optional": {"sprite_mode": (["clean masks", "legacy extraction"], {"default": "clean masks"})},
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"}}

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "VN / P-H3 Portraits"
    DESCRIPTION = "Read the five fixed-pose portraits and their matching reference and mask from one workflow 03 take."

    @classmethod
    def IS_CHANGED(cls, take_folder, **_):
        # ComfyUI can check linked inputs before the upstream save has run.
        if take_folder is None:
            return float("nan")
        _, paths, _ = resolve_pose_locked_take(take_folder)
        return tuple((str(path), path.stat().st_mtime_ns, path.stat().st_size) for path in paths.values()) + mask_stamps(paths)

    def save(self, take_folder, output_prefix, preview_size, prompt=None, extra_pnginfo=None, sprite_mode="clean masks"):
        relative, paths, metadata = resolve_pose_locked_take(take_folder)
        source, _ = read_portrait(paths["reference"])
        painted, _ = read_portrait(paths["painted_reference"])
        if hashlib.sha256(source.tobytes()).hexdigest() != metadata["reference_rgba_sha256"]:
            raise ValueError("The saved reference has changed. Use the matching files from one workflow 03 take.")
        if source.shape != painted.shape:
            raise ValueError("The saved original and mask do not share a canvas.")
        marked = painted[..., 3] < 255
        if hashlib.sha256(marked.tobytes()).hexdigest() != metadata["painted_regions_sha256"]:
            raise ValueError("The saved selection has changed. Create a new take in workflow 03 after adjusting the mask.")
        guides = metadata["guides"]
        eye_region = np.zeros(source.shape[:2], np.uint8)
        for points in guides["eyes_open"]:
            cv2.fillPoly(eye_region, [np.array(points, np.int32)], 1)
        mouth_region = np.zeros_like(eye_region)
        cv2.fillPoly(mouth_region, [np.array(guides["mouth"], np.int32)], 1)
        for state in STATES:
            frame, _ = read_portrait(paths[state])
            editable = (eye_region if state.startswith("eyes_") else mouth_region) & marked
            if frame.shape != source.shape or not np.array_equal(frame[..., 3], source[..., 3]):
                raise ValueError(f"{state} no longer shares the original canvas and alpha.")
            if not np.array_equal(frame[..., :3][editable == 0], source[..., :3][editable == 0]):
                raise ValueError(f"{state} contains edits outside its feature region. Use the matching unmodified take.")
        if sprite_mode == "clean masks":
            return export_clean_take(relative, paths, metadata, output_prefix, preview_size, prompt, extra_pnginfo)
        return VNPH3ExtractPortraitFeaturesFromMask().save(
            as_image(source[..., :3]), as_image(painted[..., :3]), torch.from_numpy(marked.astype(np.float32))[None],
            relative, metadata["eye_layout"], output_prefix, preview_size, prompt, extra_pnginfo,
        )
