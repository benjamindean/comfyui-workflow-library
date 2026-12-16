"""LaMa feature erasure on painted pixels, with no model downloads."""

from pathlib import Path

import cv2
import numpy as np
import torch

import folder_paths
from comfy import model_management


MODEL_NAME = "big-lama.pt"
toonout_path = folder_paths.get_full_path("background_removal", "BiRefNet_toonout.safetensors")
model_root = Path(toonout_path).parent.parent if toonout_path else Path(folder_paths.models_dir)
folder_paths.add_model_folder_path("inpaint", str(model_root / "inpaint"), is_default=True)
folder_paths.folder_names_and_paths["inpaint"][1].add(".pt")


def selection_mask(image, mask, mask_reference, edge_blend_px):
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] not in (3, 4):
        raise ValueError("Load one full expression portrait at a time.")
    if mask.ndim != 3:
        raise ValueError("The painted mask must have the same canvas as the expression. Do not resize it.")
    marked = mask[0].detach().cpu().numpy() > 0
    if not marked.any():
        raise ValueError(
            "Paint over the visible eyes and mouth in the Load Image node's Mask Editor, "
            "then save the mask. Start with the opaque expression PNG from workflow 02."
        )
    if mask.shape != image.shape[:3]:
        raise ValueError("The painted mask must have the same canvas as the expression. Do not resize it.")
    border = np.concatenate((marked[0], marked[-1], marked[1:-1, 0], marked[1:-1, -1]))
    if border.mean() > .25 and marked.mean() > .05:
        raise ValueError(
            "The erase mask covers the canvas background. Load the opaque expression PNG, "
            "not the transparent cutout, and paint only the eyes and mouth."
        )
    if mask_reference.shape != image.shape:
        raise ValueError("Copy the original expression into the mask input before painting it.")
    original = image[0, ..., :3].detach().cpu().numpy()
    reference = mask_reference[0, ..., :3].detach().cpu().numpy()
    differences = np.abs(original - reference).max(axis=-1)
    if np.any(differences[~marked] > 2 / 255):
        raise ValueError(
            "The mask image does not match the original expression. "
            "Copy the original with Copy (Clipspace), paste it into the mask input, and repaint the mask."
        )
    blend = marked.astype(np.float32)
    if edge_blend_px > 0:
        distance = cv2.distanceTransform(marked.astype(np.uint8), cv2.DIST_L2, 5)
        blend = np.clip(distance / edge_blend_px, 0, 1)
    return marked, blend


def merge_marked_pixels(original, prediction, marked, blend, box):
    left, top, right, bottom = box
    result = original[..., :3].detach().cpu().clone()
    source = result[0, top:bottom, left:right]
    selected = torch.from_numpy(marked[top:bottom, left:right])
    alpha = torch.from_numpy(blend[top:bottom, left:right, None]).to(source)
    patch = torch.from_numpy(prediction[:bottom-top, :right-left]).to(source)
    mixed = source + (patch - source) * alpha
    source[selected] = mixed[selected]
    return result


class VNPH3LamaEraseFeatures:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "mask_reference": ("IMAGE",),
                "model_name": ([MODEL_NAME],),
                "edge_blend_px": ("INT", {"default": 2, "min": 0, "max": 16}),
                "context_padding": ("INT", {"default": 256, "min": 64, "max": 1024, "step": 8}),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("clean_expression", "erased_area")
    FUNCTION = "erase"
    CATEGORY = "VN / P-H3 Portraits"
    DESCRIPTION = (
        "Fill painted eyes and mouth using a local LaMa TorchScript model. "
        "Keeps the full canvas and exact original RGB outside the painted area. "
        "No prompts, alignment, resizing, color correction, or downloads. "
        "Edge blending stays inside the selection."
    )

    def erase(self, image, mask, mask_reference, model_name, edge_blend_px, context_padding):
        marked, blend = selection_mask(image, mask, mask_reference, edge_blend_px)
        path = folder_paths.get_full_path("inpaint", model_name)
        if path is None:
            raise FileNotFoundError(
                "Download big-lama.pt from https://huggingface.co/fashn-ai/LaMa "
                f"into {model_root / 'inpaint'}, then refresh ComfyUI. "
                "This node does not download models."
            )

        height, width = marked.shape
        ys, xs = np.nonzero(marked)
        left, top = max(0, int(xs.min())-context_padding), max(0, int(ys.min())-context_padding)
        right, bottom = min(width, int(xs.max())+context_padding+1), min(height, int(ys.max())+context_padding+1)
        rgb = image[0, top:bottom, left:right, :3].detach().cpu().numpy().astype(np.float32)
        selected = marked[top:bottom, left:right].astype(np.float32)
        pad_y, pad_x = (-rgb.shape[0]) % 8, (-rgb.shape[1]) % 8
        rgb = np.pad(rgb, ((0, pad_y), (0, pad_x), (0, 0)), mode="symmetric")
        selected = np.pad(selected, ((0, pad_y), (0, pad_x)), mode="symmetric")

        device = model_management.get_torch_device()
        model = torch.jit.load(path, map_location="cpu").eval()
        memory = model_management.module_size(model) + rgb.shape[0] * rgb.shape[1] * 4096
        model_management.free_memory(memory, device)
        try:
            model.to(device)
            pixels = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
            erase_mask = torch.from_numpy(selected)[None, None].to(device)
            predicted = model(pixels, erase_mask)
            prediction = predicted[0].permute(1, 2, 0).detach().cpu().clamp(0, 1).numpy()
        finally:
            model.to("cpu")

        clean = merge_marked_pixels(image, prediction, marked, blend, (left, top, right, bottom))
        return clean, torch.from_numpy(marked.astype(np.float32))[None]
