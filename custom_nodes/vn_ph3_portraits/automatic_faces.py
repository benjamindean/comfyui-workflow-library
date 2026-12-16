"""Find removed facial features from a full-frame P-H3 edit."""

import base64
from dataclasses import dataclass
import hashlib
import io
from itertools import combinations
import zlib

import numpy as np
from PIL import Image

from .contextual_faces import (
    FEATURES, as_bytes, as_image, blank_core, blank_master, clean_from_head,
    contact_sheet, face_masks, head_box, head_plan, opaque_interior, save_master_pair,
)
from .feature_shapes import blink, extract_rgba, mouth_states, plate_from_traces, trace_features
from .feature_textures import save_take
from .sprite_ops import region_rect
from nodes import PreviewImage


REMOVE_FEATURES_PROMPT = (
    "Edit <Picture 1>. Produce a blank animation face on this exact illustrated portrait. Replace both eyes "
    "with seamless skin, including the pupils, irises, whites, eyelid lines and lashes. Replace the entire "
    "mouth, including the lips, teeth and any inside of the mouth, with matching uninterrupted skin. Keep "
    "the eyebrows, nose, blush, and every strand of hair in front of the face. Keep the head angle, skin "
    "shading, chin outline, silhouette, hands, clothing, framing, scale, canvas, and background exactly "
    "as shown. Return the entire portrait in the same position."
)


@dataclass(frozen=True)
class RemovedMark:
    box: tuple
    x: float
    y: float
    ink: int


def find_face_marks(original, edited, foreground):
    import cv2

    # Compare the erased ink to nearby pixels in the edit. An edge that moved
    # by a pixel or two should not count as a removed feature.
    lighter = cv2.erode(edited, np.ones((5, 5), np.uint8)).astype(np.int16) - original
    ink = np.uint8((lighter > 26) & (foreground > 0))
    clusters = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((5, 7), np.uint8))
    clusters = cv2.dilate(clusters, np.ones((3, 3), np.uint8))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(clusters)
    weights = np.bincount(labels.ravel(), weights=ink.ravel(), minlength=count)
    candidates = []
    for index in np.argsort(weights[1:])[-20:][::-1] + 1:
        x, y, width, height, _ = stats[index]
        if weights[index] >= 9 and width >= 7 and height >= 3:
            candidates.append(RemovedMark((x, y, x+width, y+height), *centers[index], int(weights[index])))

    # Select the three marks by their spacing relative to one another. Their
    # absolute positions on the character's canvas do not enter this score.
    hypotheses = []
    side = max(original.shape)
    for pair in combinations(candidates, 2):
        left, right = sorted(pair, key=lambda mark: mark.x)
        gap = right.x - left.x
        if not (.02 * side <= gap <= .32 * side and abs(right.y-left.y) <= .55 * gap
                and left.box[2] <= right.box[0]):
            continue
        widths = [mark.box[2]-mark.box[0] for mark in (left, right)]
        if min(widths) < .16 * gap or max(widths) > 1.15 * gap or max(widths) > 2.8 * min(widths):
            continue
        center_x, center_y = (left.x+right.x)/2, (left.y+right.y)/2
        for mouth in candidates:
            if mouth in pair or mouth.box[1] < max(left.box[3], right.box[3]):
                continue
            dx, dy = abs(mouth.x-center_x)/gap, (mouth.y-center_y)/gap
            mouth_width = mouth.box[2]-mouth.box[0]
            if not (.47 <= dy <= 1.75 and dx <= .50 and .12*gap <= mouth_width <= 1.25*gap):
                continue
            score = np.sqrt(left.ink * right.ink * mouth.ink) / (1 + dx + abs(dy-.85))
            hypotheses.append((score, left, right, mouth))
    if not hypotheses:
        raise ValueError(
            "The clean-face edit did not reveal a clear pair of eyes and a mouth. "
            "Review the expression or try another clean-face seed."
        )
    _, left, right, mouth = max(hypotheses, key=lambda result: result[0])
    return left, right, mouth


def align_full_portrait(pixels, edit):
    import cv2

    height, width = pixels.shape[:2]
    if edit.shape[:2] != (height, width):
        raise ValueError("The expression and clean-face edit must have the same canvas.")
    scale = min(1, 768 / max(height, width))
    size = max(1, round(width*scale)), max(1, round(height*scale))
    source = Image.fromarray(pixels)
    rgb = Image.alpha_composite(Image.new("RGBA", source.size, "white"), source).convert("RGB")
    original = cv2.cvtColor(np.asarray(rgb.resize(size, Image.Resampling.LANCZOS)), cv2.COLOR_RGB2GRAY)
    edited = cv2.cvtColor(cv2.resize(edit, size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    alpha = np.asarray(source.getchannel("A").resize(size, Image.Resampling.BILINEAR))
    foreground = cv2.erode(np.uint8(alpha > 240)*255, np.ones((13, 13), np.uint8))
    transform = np.eye(2, 3, dtype=np.float32)
    try:
        match, transform = cv2.findTransformECC(
            original, edited, transform, cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 70, 1e-6), foreground, 5,
        )
    except cv2.error as error:
        raise ValueError("The clean-face edit could not align with the portrait. Try another seed.") from error
    linear = transform[:, :2]
    singular = np.linalg.svd(linear, compute_uv=False)
    midpoint = np.asarray(size) / 2
    shift = np.linalg.norm(transform @ np.r_[midpoint, 1] - midpoint) / max(size)
    if match < .91 or np.linalg.det(linear) <= 0 or np.max(abs(singular-1)) > .05 or shift > .04:
        raise ValueError("The clean-face edit shifted the portrait too much. Try another seed.")
    analysis = cv2.warpAffine(edited, transform, size, flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP)
    matrix = np.diag([size[0]/width, size[1]/height])
    unscale = np.linalg.inv(matrix)
    full_transform = np.column_stack((unscale @ linear @ matrix, unscale @ transform[:, 2]))
    full = cv2.warpAffine(edit, full_transform, (width, height),
                          flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    return find_face_marks(original, analysis, foreground), size, full


def regions_from_marks(marks, size):
    width, height = size
    gap = marks[1].x - marks[0].x
    guides = {}
    for name, mark in zip(FEATURES, marks):
        # Leave room for a blink or for the speaking shapes generated later.
        x, y, right, bottom = mark.box
        mouth = name == "mouth"
        px = max(2, round(gap * (.14 if mouth else .055)))
        top_pad = max(1, round(gap * (.045 if mouth else .025)))
        bottom_pad = max(2, round(gap * (.14 if mouth else .10)))
        left, top = max(0, x-px), max(0, y-top_pad)
        right, bottom = min(width, right+px), min(height, bottom+bottom_pad)
        guides[name] = [left/width, top/height, (right-left)/width, (bottom-top)/height]
    return guides


def preserve_ink(pixels, aligned, boxes):
    import cv2

    protect = np.zeros(pixels.shape[:2], dtype=bool)
    for x, y, right, bottom in boxes.values():
        source = cv2.cvtColor(pixels[y:bottom, x:right, :3], cv2.COLOR_RGB2GRAY)
        candidate = cv2.cvtColor(aligned[y:bottom, x:right], cv2.COLOR_RGB2GRAY)
        contrast = cv2.dilate(source, np.ones((7, 7), np.uint8)).astype(np.int16) - source
        # Dark ink still present in both versions usually belongs to hair or
        # the face outline. Keep its exact source pixels inside the edit guides.
        protect[y:bottom, x:right] = (contrast > 25) & (np.abs(source.astype(np.int16)-candidate) < 16)
    return protect


class VNPH3SaveAutomaticMaster:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "expression": ("IMAGE",),
                "clean_edit": ("IMAGE",),
                "output_prefix": ("STRING", {"default": "PH3_Portraits/CustomExpressions/Contextual"}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "VN / P-H3 Portraits"

    def save(self, expression, clean_edit, output_prefix, prompt=None, extra_pnginfo=None):
        pixels = opaque_interior(expression)
        height, width = pixels.shape[:2]
        marks, size, aligned = align_full_portrait(pixels, as_bytes(clean_edit, 3))
        guides = regions_from_marks(marks, size)
        boxes = {name: region_rect(guides[name], width, height) for name in FEATURES}
        protect = preserve_ink(pixels, aligned, boxes)
        boxes, masks = face_masks(pixels, guides, protect)
        crop = head_box(boxes, (width, height))
        x, y, right, bottom = crop
        plan = head_plan(pixels, boxes, masks, right-x)
        candidate, score = clean_from_head(pixels, aligned[y:bottom, x:right], plan)
        features = trace_features(pixels, candidate, boxes, protect)
        base = plate_from_traces(pixels, candidate, features, protect)
        data = io.BytesIO()
        Image.fromarray(protect).save(data, format="PNG")
        metadata = {
            "size": [width, height], "boxes": guides, "sha256": hashlib.sha256(pixels).hexdigest(),
            "protection_png": base64.b64encode(data.getvalue()).decode("ascii"),
            "clean_core": base64.b64encode(zlib.compress(candidate[blank_core(masks), :3])).decode("ascii"),
            "clean_alignment": score, "automatic_guides": True, "feature_only": 1,
        }
        contours = {name: np.zeros((height, width), np.uint8) for name in ("eyes", "mouth")}
        for name, feature in features.items():
            contours["mouth" if name == "mouth" else "eyes"][feature.region] = feature.alpha
        return save_master_pair(pixels, base, contours, metadata, "body", output_prefix, prompt, extra_pnginfo)


class VNPH3ExportFeatureShapes:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "expression": ("IMAGE",),
                "face_master": ("VNPH3_FACE_MASTER",),
                "output_prefix": ("STRING", {"default": "PH3_Portraits/FeatureLayers"}),
                "preview_size": ("INT", {"default": 250, "min": 96, "max": 720}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "VN / P-H3 Portraits"

    def save(self, expression, face_master, output_prefix, preview_size, prompt=None, extra_pnginfo=None):
        pixels = as_bytes(expression, 4)
        if face_master.get("feature_only") != 1:
            raise ValueError("Use a fresh expression_for_03.png from the updated workflow 02.")
        if hashlib.sha256(pixels).hexdigest() != face_master["sha256"]:
            raise ValueError("The expression pixels do not match the saved portrait take.")
        with Image.open(io.BytesIO(base64.b64decode(face_master["protection_png"]))) as file:
            if file.size != (pixels.shape[1], pixels.shape[0]):
                raise ValueError("The protected contours do not match the expression canvas.")
            protect = np.asarray(file.convert("1"))
        boxes, masks = face_masks(pixels, face_master["boxes"], protect)
        candidate = blank_master(pixels, masks, face_master["clean_core"])
        features = trace_features(pixels, candidate, boxes, protect)
        body = plate_from_traces(pixels, candidate, features, protect)
        if hashlib.sha256(body).hexdigest() != face_master["base_sha256"]:
            raise ValueError("The clean body does not match this expression. Re-export the pair in workflow 02.")
        editable = (pixels[..., 3] == 255) & ~protect
        open_eyes, closed_eyes = (np.zeros_like(pixels) for _ in range(2))
        for name in ("eye_left", "eye_right"):
            eye = features[name]
            open_eyes[eye.region] = extract_rgba(pixels, body, eye)
            closed_eyes[eye.region] = blink(pixels, eye, editable)
        layers = {"eyes_open": Image.fromarray(open_eyes), "eyes_closed": Image.fromarray(closed_eyes)}
        mouth = features["mouth"]
        states, apertures = mouth_states(pixels, body, mouth, editable)
        for name, state in states.items():
            rgba = np.zeros_like(pixels)
            rgba[mouth.region] = state
            layers[name] = Image.fromarray(rgba)
        for image in layers.values():
            visible = np.asarray(image)[..., 3] > 0
            if not visible.any() or np.any(visible & ~editable):
                raise ValueError("A feature layer is empty or crosses a protected portrait contour.")
        metadata = {"vn_face_layer": {
            "master_sha256": face_master["sha256"], "base_sha256": face_master["base_sha256"],
            "size": face_master["size"], "mouth_apertures": apertures,
        }}
        preview = contact_sheet(Image.fromarray(body), layers, preview_size)
        result = save_take(layers, output_prefix, metadata, prompt, extra_pnginfo)
        result["ui"]["images"] += PreviewImage().save_images(as_image(np.asarray(preview)))["ui"]["images"]
        return result
