"""Make and export facial replacements from edits of a single registered portrait."""

import base64
import hashlib
import io
import json
import math
import zlib

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage

import folder_paths
from nodes import LoadImage, PreviewImage

from .feature_textures import save_take
from .sprite_ops import region_rect


MASTER_KEY = "vn_contextual_face_master"
FEATURES = ("eye_left", "eye_right", "mouth")
EDIT_STATES = ("eyes_closed", "mouth_half_open", "mouth_open")
LOCK_HEAD = (
    " Keep the other facial features, brows, nose, skin, hair crossing the face, hand, jaw, "
    "head angle, camera, scale, framing and linework identical. Output the entire same head image."
)
CLEAN_REQUEST = (
    "Edit <Picture 1>. Make an animation clean plate of exactly this illustrated head. Erase both eyes "
    "completely, including both upper and lower eyelids, lashes, iris, pupil, highlights and under-eye ink. "
    "Erase the entire mouth and lip line including the lower lip mark. Paint only smooth, continuous matching "
    "face skin in all three erased spots. These areas have no eyes, eye contours or mouth. Keep the original "
    "eyebrows, nose, skin color and cel shading, head shape, exact head tilt, jaw, hair strands crossing "
    "the face, hand, framing and scale. Return the same full head crop. Leave the eyebrows and nose visible."
)
REQUESTS = {
    "eyes_closed": (
        "Only change both eyes to fully closed in a soft, natural blink. Draw thin closed eyelids "
        "with original lash colors and original inner and outer eye corners. Retain each eye's "
        "own angle and perspective, with no irises or eye whites visible."
    ),
    "mouth_half_open": (
        "Only change the existing mouth for one quiet syllable. Open a tiny dark slit with just a hairline gap "
        "between the lips. The width, center, tilt and mood exactly match the original lips. Preserve the "
        "original asymmetry and keep the opening well inside the original mouth corners. No visible teeth."
    ),
    "mouth_open": (
        "Only change the existing mouth for one quiet vowel. Draw a small rounded dark opening within the "
        "original mouth shape, with the lower lip dropped a little and no visible teeth. Keep the original "
        "mouth width, center, lip tilt and asymmetry. Keep the corners and mood of the original expression."
    ),
}


def as_bytes(image, channels):
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] < channels:
        raise ValueError("Use one image with the required RGB or RGBA channels.")
    pixels = image[0, ..., :channels].detach().cpu().float().numpy()
    return np.uint8(np.round(np.clip(pixels, 0, 1) * 255))


def as_image(pixels):
    return torch.from_numpy(np.asarray(pixels, dtype=np.float32) / 255).unsqueeze(0)


def opaque_interior(expression):
    pixels = as_bytes(expression, 4)
    # BiRefNet often rounds the opaque interior to 254. This lets an opaque
    # facial patch reproduce that interior exactly when stacked.
    pixels[..., 3][pixels[..., 3] == 254] = 255
    return pixels


def face_masks(pixels, guides, protect=None):
    """Use a hard inner mask for the blank base and a feather outside that core."""
    height, width = pixels.shape[:2]
    boxes = {name: region_rect(guides[name], width, height) for name in FEATURES}
    opaque = pixels[..., 3] == 255
    if protect is not None:
        opaque &= ~protect
    cores = {name: np.zeros((height, width), dtype=bool) for name in ("eyes", "mouth")}
    for name, (x, y, r, b) in boxes.items():
        core = cores["mouth" if name == "mouth" else "eyes"]
        core[y:b, x:r] = True
    masks = {}
    for name, core in cores.items():
        core &= opaque
        if not core.any():
            raise ValueError(f"The {name} guide contains no opaque editable face pixels.")
        # Scale the narrow blend with the source, and apply it outside the blanked region.
        feather = max(2, round(min(width, height) / 270))
        blend = np.maximum(0, 1 - ndimage.distance_transform_edt(~core) / feather)
        masks[name] = np.uint8(np.round(255 * blend * opaque))
    if np.any(cores["eyes"] & cores["mouth"]):
        raise ValueError("Eye and mouth masks are too close. Separate the guides.")
    # The soft edges can meet even when the feature regions are separate.
    # Keep each shared pixel with the closer core so the layers stay disjoint.
    eyes, mouth = masks["eyes"], masks["mouth"]
    shared = (eyes > 0) & (mouth > 0)
    eyes_closer = eyes >= mouth
    eyes[shared & ~eyes_closer] = 0
    mouth[shared & eyes_closer] = 0
    return boxes, masks


def blank_core(masks):
    return np.maximum(masks["eyes"], masks["mouth"]) == 255


def blank_master(pixels, masks, clean_core=None):
    mask = blank_core(masks)
    base = pixels.copy()
    if clean_core is not None:
        expected = int(mask.sum()) * 3
        decoder = zlib.decompressobj()
        try:
            data = decoder.decompress(base64.b64decode(clean_core, validate=True), expected + 1)
        except (ValueError, zlib.error) as error:
            raise ValueError("The saved clean face is invalid. Use the original workflow 02 export.") from error
        if len(data) != expected or not decoder.eof or decoder.unused_data:
            raise ValueError("The saved clean face does not match the face guides.")
        base[mask, :3] = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3)
        return base

    # Earlier masters store the fingerprint of the local inpaint result.
    import cv2

    radius = max(2, round(min(pixels.shape[:2]) / 125))
    base[..., :3] = cv2.inpaint(pixels[..., :3].copy(), np.uint8(mask) * 255, radius, cv2.INPAINT_TELEA)
    return base


def mask_preview(pixels, masks, size=460):
    image = Image.fromarray(pixels)
    for name, color in (("eyes", (45, 228, 248)), ("mouth", (250, 110, 135))):
        tint = Image.new("RGBA", image.size, color + (0,))
        tint.putalpha(Image.fromarray(np.uint8(masks[name] * .42)))
        image = Image.alpha_composite(image, tint)
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    bg = Image.new("RGBA", image.size, "#484848")
    return as_image(np.asarray(Image.alpha_composite(bg, image).convert("RGB")))


def save_master_pair(pixels, base, masks, metadata, body_name, output_prefix, prompt, extra_pnginfo):
    metadata["base_sha256"] = hashlib.sha256(base).hexdigest()
    result = save_take({body_name: Image.fromarray(base), "expression_for_03": Image.fromarray(pixels)},
                       output_prefix, {MASTER_KEY: metadata}, prompt, extra_pnginfo)
    result["ui"]["images"] += PreviewImage().save_images(mask_preview(pixels, masks))["ui"]["images"]
    return result


class VNPH3SaveContextualMaster:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "expression": ("IMAGE",),
                "regions": ("VNPH3_REGIONS",),
                "output_prefix": ("STRING", {"default": "PH3_Portraits/CustomExpressions/Contextual"}),
            },
            "optional": {
                "protect_mask": ("MASK",),
                "clean_head": ("IMAGE",),
                "godot_names": ("BOOLEAN", {"default": False, "tooltip": "Save the clean base as body.png."}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "VN / P-H3 Portraits"

    def save(self, expression, regions, output_prefix, protect_mask=None, clean_head=None,
             prompt=None, extra_pnginfo=None, godot_names=False):
        pixels = opaque_interior(expression)
        if tuple(regions["size"]) != (pixels.shape[1], pixels.shape[0]):
            raise ValueError("The guides must use the full-resolution expression canvas.")
        protect = None
        metadata = {"size": list(regions["size"]), "boxes": regions["guides"],
                    "sha256": hashlib.sha256(pixels).hexdigest()}
        if protect_mask is not None:
            if tuple(protect_mask.shape) != (1, *pixels.shape[:2]):
                raise ValueError("The optional protection mask must match the full canvas. White protects hair or hands.")
            protect = protect_mask[0].detach().cpu().numpy() >= .5
            if protect.any():
                data = io.BytesIO()
                Image.fromarray(protect).save(data, format="PNG")
                metadata["protection_png"] = base64.b64encode(data.getvalue()).decode("ascii")
        boxes, masks = face_masks(pixels, metadata["boxes"], protect)
        if clean_head is None:
            base = blank_master(pixels, masks)
        else:
            edited = as_bytes(clean_head, 3)
            plan = head_plan(pixels, boxes, masks, edited.shape[0])
            base, score = clean_from_head(pixels, edited, plan)
            metadata["clean_core"] = base64.b64encode(zlib.compress(base[blank_core(masks), :3])).decode("ascii")
            metadata["clean_alignment"] = score
        body_name = "body" if godot_names else "base_without_features"
        return save_master_pair(pixels, base, masks, metadata, body_name, output_prefix, prompt, extra_pnginfo)


class VNPH3LoadContextualMaster(LoadImage):
    RETURN_TYPES = ("IMAGE", "VNPH3_FACE_MASTER")
    RETURN_NAMES = ("expression_rgba", "face_master")
    CATEGORY = "VN / P-H3 Portraits"

    def load_image(self, image):
        with Image.open(folder_paths.get_annotated_filepath(image)) as file:
            if file.format != "PNG" or MASTER_KEY not in file.info:
                raise ValueError("Load the original full-resolution expression_for_03.png saved by workflow 02.")
            metadata = json.loads(file.info[MASTER_KEY])
            pixels = np.asarray(file.convert("RGBA"))
        if metadata.get("sha256") != hashlib.sha256(pixels).hexdigest():
            raise ValueError("This image differs from the expression saved in workflow 02. Load expression_for_03.png.")
        return as_image(pixels), metadata


def head_box(boxes, size):
    left, right, mouth = (boxes[name] for name in FEATURES)
    x_min, x_max = min(left[0], mouth[0]), max(right[2], mouth[2])
    y_min, y_max = min(left[1], right[1], mouth[1]), max(left[3], right[3], mouth[3])
    width, height = size
    extent = max((x_max - x_min) * 2.67, (y_max - y_min) * 3.7)
    side = min(min(width, height), max(32, round(extent / 32) * 32))
    x = min(width - side, max(0, round((x_min + x_max - side) / 2)))
    y = min(height - side, max(0, y_min - round(side * .535)))
    if x > x_min or y > y_min or x + side < x_max or y + side < y_max:
        raise ValueError("The face guides do not fit in a square head crop.")
    return x, y, x + side, y + side


def head_plan(pixels, boxes, masks, size):
    crop = head_box(boxes, (pixels.shape[1], pixels.shape[0]))
    rgba = Image.fromarray(pixels).crop(crop)
    rgb = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
    ref = np.asarray(rgb.resize((size, size), Image.Resampling.LANCZOS))
    return {"crop": crop, "ref": ref, "masks": masks, "size": size}


class VNPH3PrepareCleanHead:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "expression": ("IMAGE",), "regions": ("VNPH3_REGIONS",),
            "generation_size": ("INT", {"default": 1024, "min": 512, "max": 2048, "step": 32}),
        }}

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("head_reference", "clean_request")
    FUNCTION = "prepare"
    CATEGORY = "VN / P-H3 Portraits"

    def prepare(self, expression, regions, generation_size):
        if generation_size % 32:
            raise ValueError("Use a head size that is a multiple of 32.")
        pixels = opaque_interior(expression)
        height, width = pixels.shape[:2]
        if tuple(regions["size"]) != (width, height):
            raise ValueError("The guides and expression must use the same canvas.")
        boxes = {name: region_rect(regions["guides"][name], width, height) for name in FEATURES}
        plan = head_plan(pixels, boxes, None, generation_size)
        return as_image(plan["ref"]), CLEAN_REQUEST


class VNPH3PrepareContextualHead:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "expression": ("IMAGE",), "face_master": ("VNPH3_FACE_MASTER",),
            "generation_size": ("INT", {"default": 1024, "min": 512, "max": 2048, "step": 32}),
            "expression_notes": ("STRING", {"default": "", "multiline": True}),
        }}

    RETURN_TYPES = ("IMAGE", "VNPH3_HEAD_EDIT", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("head_reference", "edit_plan", *EDIT_STATES)
    FUNCTION = "prepare"
    CATEGORY = "VN / P-H3 Portraits"

    def prepare(self, expression, face_master, generation_size, expression_notes):
        pixels = as_bytes(expression, 4)
        height, width = pixels.shape[:2]
        if generation_size % 32 or hashlib.sha256(pixels).hexdigest() != face_master["sha256"]:
            raise ValueError("Use the workflow 02 master and a generation size that is a multiple of 32.")
        protect = None
        if face_master.get("protection_png"):
            with Image.open(io.BytesIO(base64.b64decode(face_master["protection_png"]))) as protection:
                if protection.size != (width, height):
                    raise ValueError("The protection mask does not match the master canvas.")
                protect = np.asarray(protection.convert("1"))
        boxes, masks = face_masks(pixels, face_master["boxes"], protect)
        prompts = tuple("Edit <Picture 1>. " + REQUESTS[state] + LOCK_HEAD
                        + (" " + expression_notes.strip() if expression_notes.strip() else "") for state in EDIT_STATES)
        plan = head_plan(pixels, boxes, masks, generation_size)
        plan["master"] = face_master
        return (as_image(plan["ref"]), plan, *prompts)


def register_head(edited, plan, state):
    import cv2

    size = plan["size"]
    reference = plan["ref"]
    if edited.shape != reference.shape:
        raise ValueError(f"{state} must keep the {size} × {size} generation canvas.")
    x, y, r, b = plan["crop"]
    edits = np.maximum(plan["masks"]["eyes"], plan["masks"]["mouth"])[y:b, x:r]
    editable = cv2.resize(edits, (size, size), interpolation=cv2.INTER_NEAREST) > 0
    stable = ~ndimage.binary_dilation(editable, iterations=max(4, size // 70))
    border = max(5, size // 50)
    stable[:border] = False
    stable[-border:] = False
    stable[:, :border] = False
    stable[:, -border:] = False
    src_gray = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY)
    dst_gray = cv2.cvtColor(edited, cv2.COLOR_RGB2GRAY)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        score, warp = cv2.findTransformECC(
            src_gray, dst_gray, warp, cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-6),
            np.uint8(stable) * 255, 5,
        )
    except cv2.error as error:
        raise ValueError(f"{state} could not align to the reference head. Check the raw edit or change its seed.") from error
    linear = warp[:, :2]
    scales = np.linalg.svd(linear, compute_uv=False)
    angle = math.degrees(math.atan2(linear[1, 0], linear[0, 0]))
    midpoint = np.full(2, (size - 1) / 2)
    shift = np.linalg.norm(warp @ np.r_[midpoint, 1] - midpoint) / size
    if (score < .88 or np.linalg.det(linear) <= 0 or scales.min() < .94 or scales.max() > 1.06
            or np.ptp(scales) > .055 or abs(angle) > 4 or shift > .045):
        raise ValueError(
            f"{state} changed the head framing too much to export (match {score:.2f}, "
            f"shift {shift:.1%}, rotation {angle:.1f}°). Review the edit and change its seed."
        )
    aligned = cv2.warpAffine(edited, warp, (size, size), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REPLICATE)
    region = edits if state == "clean_face" else plan["masks"]["eyes" if state.startswith("eyes") else "mouth"][y:b, x:r]
    relevant = cv2.resize(region, (size, size), interpolation=cv2.INTER_NEAREST) == 255
    if np.mean(np.abs(reference[relevant].astype(np.int16) - aligned[relevant])) < 2.0:
        raise ValueError(f"{state} hardly changed the masked feature. Inspect the edit and change its seed.")
    return aligned, float(score)


def clean_from_head(pixels, edited, plan):
    aligned, score = register_head(edited, plan, "clean_face")
    x, y, r, b = plan["crop"]
    source = pixels[y:b, x:r, :3].astype(np.int16)
    candidate = np.asarray(Image.fromarray(aligned).resize((r-x, b-y), Image.Resampling.LANCZOS)).astype(np.int16)
    core = blank_core(plan["masks"])[y:b, x:r]
    labels, count = ndimage.label(core)
    edge = max(2, round(min(pixels.shape[:2]) / 256))
    delta = source - candidate
    matching_skin = np.max(np.abs(delta), axis=-1) < 32
    base = pixels.copy()
    crop = base[y:b, x:r, :3]
    for index in range(1, count + 1):
        region = labels == index
        ring = ndimage.binary_dilation(region, iterations=edge) & ~core & matching_skin
        offset = np.clip(np.median(delta[ring], axis=0), -12, 12) if ring.any() else 0
        target = np.clip(candidate + offset, 0, 255)
        distance = ndimage.distance_transform_edt(region)[region]
        same_tone = np.max(np.abs(source[region] - target[region]), axis=-1) < 24
        # Preserve the original shading at the edge where both images show
        # skin. Replace higher-contrast pixels outright so no lash is blended in.
        strength = np.where(same_tone, np.minimum(distance / edge, 1), 1)[:, None]
        crop[region] = np.uint8(np.round(source[region] + (target[region] - source[region]) * strength))
    return base, score


def layer(pixels, alpha):
    rgba = np.zeros_like(pixels)
    rgba[alpha > 0, :3] = pixels[alpha > 0, :3]
    rgba[..., 3] = alpha
    return Image.fromarray(rgba)


def edited_layer(source, aligned, plan, alpha):
    x, y, r, b = plan["crop"]
    pixels = source.copy()
    target = np.asarray(Image.fromarray(aligned).resize((r-x, b-y), Image.Resampling.LANCZOS)).astype(np.int16)
    original = source[y:b, x:r, :3].astype(np.int16)
    # Fit the local skin color using the narrow transition band. Ignore line art.
    a = alpha[y:b, x:r]
    ring = (a > 0) & (a < 255) & (np.min(original, axis=-1) > 70)
    close = ring & (np.max(np.abs(original - target), axis=-1) < 35)
    if close.any():
        target += np.round(np.clip(np.median((original - target)[close], axis=0), -12, 12)).astype(np.int16)
    pixels[y:b, x:r, :3] = np.uint8(np.clip(target, 0, 255))
    return layer(pixels, alpha)


def contact_sheet(base, layers, preview_size, zoom_box=None):
    mouths = ("mouth_closed", "mouth_half_open", "mouth_open")
    if "mouth_default" in layers:
        mouths = ("mouth_default", *mouths)
    sheet = Image.new("RGB", (preview_size * len(mouths), (preview_size + 22) * 2), "#333333")
    draw = ImageDraw.Draw(sheet)
    for row, eyes in enumerate(("eyes_open", "eyes_closed")):
        for col, mouth in enumerate(mouths):
            frame = Image.alpha_composite(Image.alpha_composite(base, layers[eyes]), layers[mouth])
            if zoom_box:
                frame = frame.crop(zoom_box)
            frame.thumbnail((preview_size, preview_size), Image.Resampling.LANCZOS)
            x, y = col * preview_size, row * (preview_size + 22)
            sheet.paste(frame, (x + (preview_size - frame.width)//2, y + 21), frame)
            draw.text((x+8, y+5), f"{eyes.replace('_', ' ')} / {mouth.replace('_', ' ')}", fill="white")
    return sheet


class VNPH3ExportContextualLayers:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "expression": ("IMAGE",), "edit_plan": ("VNPH3_HEAD_EDIT",),
                **{state: ("IMAGE",) for state in EDIT_STATES},
                "output_prefix": ("STRING", {"default": "PH3_Portraits/ContextualLayers"}),
                "preview_size": ("INT", {"default": 250, "min": 96, "max": 720}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "VN / P-H3 Portraits"

    def save(self, expression, edit_plan, output_prefix, preview_size, prompt=None, extra_pnginfo=None, **edits):
        pixels = as_bytes(expression, 4)
        master = edit_plan["master"]
        if hashlib.sha256(pixels).hexdigest() != master["sha256"]:
            raise ValueError("The generated edits and the portrait come from different masters.")
        masks = edit_plan["masks"]
        base_array = blank_master(pixels, masks, master.get("clean_core"))
        if hashlib.sha256(base_array).hexdigest() != master["base_sha256"]:
            raise ValueError("The blank base no longer matches this master. Re-export the pair in workflow 02.")
        base = Image.fromarray(base_array)
        layers = {"eyes_open": layer(pixels, masks["eyes"]), "mouth_closed": layer(pixels, masks["mouth"])}
        idle = Image.alpha_composite(Image.alpha_composite(base, layers["eyes_open"]), layers["mouth_closed"])
        if not np.array_equal(np.asarray(idle), pixels):
            raise ValueError("The idle stack does not exactly reconstruct the portrait.")
        scores = {}
        for state in EDIT_STATES:
            aligned, scores[state] = register_head(as_bytes(edits[state], 3), edit_plan, state)
            group = "eyes" if state.startswith("eyes") else "mouth"
            layers[state] = edited_layer(pixels, aligned, edit_plan, masks[group])
        metadata = {"vn_face_layer": {"master_sha256": master["sha256"], "size": master["size"], "alignment": scores}}
        result = save_take(layers, output_prefix, metadata, prompt, extra_pnginfo)
        preview = contact_sheet(base, layers, preview_size)
        result["ui"]["images"] += PreviewImage().save_images(as_image(np.asarray(preview)))["ui"]["images"]
        return result
