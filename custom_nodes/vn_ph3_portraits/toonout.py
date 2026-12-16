"""Load local ToonOut weights with ComfyUI's BiRefNet implementation."""

from pathlib import Path

import folder_paths
from comfy.bg_removal_model import BackgroundRemovalModel
from comfy.utils import load_torch_file


MODEL_NAME = "BiRefNet_toonout.safetensors"


class VNPH3LoadToonOut:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model_name": ([MODEL_NAME],)}}

    RETURN_TYPES = ("BACKGROUND_REMOVAL",)
    RETURN_NAMES = ("bg_model",)
    FUNCTION = "load"
    CATEGORY = "VN / P-H3 Portraits"
    DESCRIPTION = (
        "Loads local ToonOut weights with the author's ImageNet normalization. "
        "Use Remove Background to predict alpha, then join it to the original RGB. "
        "No downloads, color correction, cropping, or portrait generation."
    )

    def load(self, model_name):
        path = folder_paths.get_full_path("background_removal", model_name)
        if path is None:
            raise FileNotFoundError(
                f"Download {MODEL_NAME} from https://huggingface.co/1038lab/BiRefNet "
                "into your shared background_removal model folder, then refresh ComfyUI. "
                "This loader does not download models."
            )

        weights = load_torch_file(path)
        weights = {
            key.removeprefix("module._orig_mod.").removeprefix("module.").removeprefix("_orig_mod."): value
            for key, value in weights.items()
        }
        model = BackgroundRemovalModel(str(Path(__file__).with_name("toonout.json")))
        missing, unexpected = model.load_sd(weights)
        unexpected = [key for key in unexpected if not key.startswith("cls_head.")]
        if missing or unexpected:
            raise ValueError(
                "The ToonOut checkpoint does not match ComfyUI's BiRefNet architecture. "
                f"Missing keys: {missing[:8]}; unexpected keys: {unexpected[:8]}. "
                "Use the BiRefNet_toonout.safetensors linked in workflow 02."
            )
        return (model,)
