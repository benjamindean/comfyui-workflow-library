"""Derive extraction regions from the same painted mask used for LaMa."""

import json

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from nodes import PreviewImage
from .contextual_faces import as_image
from .lama_inpaint import selection_mask
from .portrait_extraction import (
    PortraitExtraction, VNPH3ExtractPortraitFeatures, output_files, read_guides, read_portrait,
)


LAYOUTS = ["eyes above mouth", "eyes below mouth", "eyes left of mouth", "eyes right of mouth"]


def guides_from_mask(marked, eye_layout):
    count, labels, stats, centers = cv2.connectedComponentsWithStats(marked.astype(np.uint8))
    if count < 2:
        raise ValueError("Paint the visible eye region or regions and a separate mouth region.")
    minimum = max(9, int(stats[1:, cv2.CC_STAT_AREA].max() * .001))
    parts = [index for index in range(1, count) if stats[index, cv2.CC_STAT_AREA] >= minimum]
    if len(parts) not in (2, 3):
        raise ValueError(
            f"Found {len(parts)} painted regions. Use one or two visible eyes and one mouth: "
            "two or three separate filled areas. Include every state, keep regions separate, and remove stray marks."
        )
    axis = 1 if eye_layout in LAYOUTS[:2] else 0
    ordered = sorted(parts, key=lambda index: centers[index, axis])
    mouth = ordered[-1] if eye_layout in (LAYOUTS[0], LAYOUTS[2]) else ordered[0]
    eyes = sorted((index for index in parts if index != mouth), key=lambda index: centers[index, 0])

    polygons = {}
    for index in parts:
        contours, _ = cv2.findContours(np.uint8(labels == index), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea)
        outline = cv2.approxPolyDP(contour, 1.0, True).reshape(-1, 2)
        if len(outline) < 3 or cv2.contourArea(outline) < 10:
            raise ValueError("Paint over each whole feature, including a small margin of skin around it.")
        polygons[index] = outline.tolist()
    height, width = marked.shape
    ys, xs = np.nonzero(np.isin(labels, parts))
    span = max(int(xs.max()-xs.min()+1), int(ys.max()-ys.min()+1))
    padding = max(24, round(span * .25))
    face = [max(0, int(xs.min())-padding), max(0, int(ys.min())-padding),
            min(width, int(xs.max())+padding+1), min(height, int(ys.max())+padding+1)]
    eye_regions = [polygons[index] for index in eyes]
    return {"canvas": [width, height], "face": face,
            "eyes_open": eye_regions, "eyes_closed": eye_regions, "mouth": polygons[mouth]}


def skin_sample(master, guides):
    height, width = master.shape[:2]
    mouth = np.zeros((height, width), np.uint8)
    cv2.fillPoly(mouth, [np.array(guides["mouth"], np.int32)], 1)
    occupied = np.zeros_like(mouth)
    for points in (*guides["eyes_open"], guides["mouth"]):
        cv2.fillPoly(occupied, [np.array(points, np.int32)], 1)
    ring = ndimage.binary_dilation(mouth, iterations=21) & ~occupied.astype(bool) & (master[..., 3] >= 250)
    colors = master[..., :3][ring]
    if len(colors) < 200:
        raise ValueError("Leave some visible skin around the mouth selection so its color can be sampled.")
    return np.median(colors, axis=0).round().astype(int).tolist()


class VNPH3ExtractPortraitFeaturesFromMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "reference": ("IMAGE",),
            "painted_reference": ("IMAGE",),
            "erase_mask": ("MASK",),
            "take_folder": ("STRING", {"default": "PH3_Portraits/FullPortraitVariants/take_0001"}),
            "eye_layout": (LAYOUTS,),
            "output_prefix": ("STRING", {"default": "PH3_Portraits/ExtractedFaceLayers"}),
            "preview_size": ("INT", {"default": 250, "min": 96, "max": 720}),
        }, "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"}}

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "VN / P-H3 Portraits"
    DESCRIPTION = (
        "Reuse the original expression and its painted visible-eye and mouth regions. "
        "Derives eye, mouth, face, and skin-color guides automatically. "
        "Exports mouth_default from the original reference alongside the generated states. "
        "No coordinate JSON, new models, or downloads. Review all extracted combinations."
    )

    @classmethod
    def IS_CHANGED(cls, take_folder, **_):
        return VNPH3ExtractPortraitFeatures.IS_CHANGED(take_folder)

    def save(self, reference, painted_reference, erase_mask, take_folder, eye_layout,
             output_prefix, preview_size, prompt=None, extra_pnginfo=None):
        marked, _ = selection_mask(reference, erase_mask, painted_reference, 0)
        guides = guides_from_mask(marked, eye_layout)
        master_path = output_files(take_folder, ("mouth_closed",))["mouth_closed"]
        master, _ = read_portrait(master_path)
        if master.shape[:2] != marked.shape:
            raise ValueError("The mask and the five portraits must share the original full canvas.")
        read_guides(json.dumps(guides), (master.shape[1], master.shape[0]))
        rgb = np.uint8(np.rint(reference[0, ..., :3].detach().cpu().numpy() * 255))
        source = np.dstack((rgb, np.full(marked.shape, 255, np.uint8)))
        _, alignment = PortraitExtraction(master, guides).align(source, "painted-mask reference")
        offset = np.array(alignment["offset"])
        for name in ("eyes_open", "eyes_closed"):
            guides[name] = [np.rint(np.array(points)-offset).astype(int).tolist() for points in guides[name]]
        guides["mouth"] = np.rint(np.array(guides["mouth"])-offset).astype(int).tolist()
        guides["skin_rgb"] = skin_sample(master, guides)
        read_guides(json.dumps(guides), (master.shape[1], master.shape[0]))
        result = VNPH3ExtractPortraitFeatures().save(
            take_folder, json.dumps(guides), output_prefix, preview_size,
            protection_folder="", prompt=prompt, extra_pnginfo=extra_pnginfo,
            default_reference=reference,
        )

        preview = Image.fromarray(master).convert("RGB")
        draw = ImageDraw.Draw(preview)
        for points in guides["eyes_open"]:
            draw.line([tuple(point) for point in points] + [tuple(points[0])], fill="#20db91", width=4)
        points = guides["mouth"]
        draw.line([tuple(point) for point in points] + [tuple(points[0])], fill="#ffae42", width=4)
        preview = preview.crop(tuple(guides["face"]))
        result["ui"]["images"] += PreviewImage().save_images(as_image(np.asarray(preview)))["ui"]["images"]
        return result
