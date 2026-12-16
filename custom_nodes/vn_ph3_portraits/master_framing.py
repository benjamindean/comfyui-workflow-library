"""Place a complete standing figure into a shared, height-calibrated portrait."""

import math

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from comfy_api.latest import io


def figure_bounds(alpha):
    foreground = np.uint8(alpha >= 0.5)
    count, _, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
    if count <= 1:
        raise ValueError("No foreground was found. Check the full-body source and ToonOut mask.")
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.flatnonzero(areas >= max(4, int(areas.max() * 0.005))) + 1
    boxes = stats[keep]
    left = int(boxes[:, cv2.CC_STAT_LEFT].min())
    top = int(boxes[:, cv2.CC_STAT_TOP].min())
    right = int((boxes[:, cv2.CC_STAT_LEFT] + boxes[:, cv2.CC_STAT_WIDTH]).max())
    bottom = int((boxes[:, cv2.CC_STAT_TOP] + boxes[:, cv2.CC_STAT_HEIGHT]).max())
    return left, top, right, bottom


def frame_master(image, alpha, character_height_cm, camera_top_cm, visible_height_cm, output_size):
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] not in (3, 4):
        raise ValueError("Connect one full-body RGB or RGBA source.")
    if tuple(alpha.shape) != tuple(image.shape[:3]):
        raise ValueError("The ToonOut foreground mask must match the source canvas.")
    if character_height_cm <= 0 or visible_height_cm <= 0 or output_size <= 0:
        raise ValueError("Character height, visible height and output size must be positive.")
    rgb = image[0, ..., :3].detach().cpu().numpy().astype(np.float32)
    opacity = alpha[0].detach().cpu().numpy().clip(0, 1)
    left, top, right, bottom = figure_bounds(opacity)
    pixels_per_cm = output_size / visible_height_cm
    scale = character_height_cm * pixels_per_cm / (bottom - top)
    crown_y = (camera_top_cm - character_height_cm) * pixels_per_cm
    transform = np.array([
        [scale, 0, output_size / 2 - (left + right) * scale / 2 + (scale - 1) / 2],
        [0, scale, crown_y - top * scale + (scale - 1) / 2],
    ], dtype=np.float64)
    on_white = rgb * opacity[..., None] + (1 - opacity[..., None])
    master = cv2.warpAffine(
        on_white, transform, (output_size, output_size),
        flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT,
        borderValue=(1, 1, 1),
    ).clip(0, 1)
    guide = Image.fromarray(np.uint8(np.round(master * 255)))
    draw = ImageDraw.Draw(guide)
    font = ImageFont.load_default(size=max(12, output_size // 70))
    lower_cm = camera_top_cm - visible_height_cm
    for cm in range(math.ceil(lower_cm / 10) * 10, math.floor(camera_top_cm / 10) * 10 + 1, 10):
        y = round((camera_top_cm - cm) * pixels_per_cm)
        if 0 <= y < output_size:
            draw.line((0, y, output_size, y), fill=(150, 175, 185), width=max(1, output_size // 1200))
            draw.text((8, y + 2), f"{cm} cm", fill=(30, 65, 75), font=font, stroke_width=1, stroke_fill="white")
    if 0 <= crown_y < output_size:
        draw.line((0, round(crown_y), output_size, round(crown_y)), fill=(170, 55, 90), width=max(2, output_size // 700))
    label = f"{character_height_cm:g} cm | shared camera {camera_top_cm:g} to {lower_cm:g} cm"
    draw.text((8, 8), label, fill=(95, 25, 55), font=font, stroke_width=2, stroke_fill="white")
    report = (
        f"Height {character_height_cm:g} cm; camera {camera_top_cm:g} to {lower_cm:g} cm; "
        f"{pixels_per_cm:.4f} pixels/cm; crown y={crown_y:.2f}; source scale={scale:.4f}. "
        "Calibration uses the visible hair-to-sole bounds. Review the complete upright source."
    )
    if top == 0 or bottom == rgb.shape[0] or left == 0 or right == rgb.shape[1]:
        report += " Source foreground touches an edge: check for cropped hair, hands or soles."
    if crown_y < 0:
        report += " Crown is above the shared camera: increase camera_top_cm for every character."
    return (
        torch.from_numpy(master[None]),
        torch.from_numpy(np.array(guide, dtype=np.float32)[None] / 255),
        report,
    )


class VNPH3FrameMaster(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VNPH3FrameMaster",
            display_name="P-H3 VN: Shared Master Portrait Framing",
            category="VN / P-H3 Portraits",
            description=(
                "Uniformly scale a complete standing source by its height and crop through one "
                "shared camera. Keep camera settings identical across the cast. Mask is foreground "
                "opacity from Remove Background, not an inverted ComfyUI editing mask."
            ),
            inputs=[
                io.Image.Input("image"),
                io.Mask.Input("foreground_alpha"),
                io.Float.Input("character_height_cm", default=170.0, min=1, max=300, step=1),
                io.Float.Input("camera_top_cm", default=185.0, min=1, max=350, step=1),
                io.Float.Input("visible_height_cm", default=95.0, min=1, max=350, step=1),
                io.Int.Input("output_size", default=2048, min=64, max=4096, step=32),
            ],
            outputs=[
                io.Image.Output("master"),
                io.Image.Output("height_guide"),
                io.String.Output("framing_report"),
            ],
        )

    @classmethod
    def execute(cls, image, foreground_alpha, character_height_cm, camera_top_cm, visible_height_cm, output_size):
        return io.NodeOutput(*frame_master(
            image, foreground_alpha, character_height_cm,
            camera_top_cm, visible_height_cm, output_size,
        ))
