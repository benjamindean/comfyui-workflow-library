"""Small controls for the staged character-authoring workflows."""
import torch
import torch.nn.functional as F
from comfy_api.latest import io


class VNPH3ExpressionSeeds(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="VNPH3ExpressionSeeds",
            display_name="P-H3 VN: Expression Batch",
            category="VN / P-H3 Portraits",
            description="Runs one portrait per seed so P-H3 receives a single image at a time.",
            inputs=[
                io.Int.Input("batch_size", default=1, min=1, max=64),
                io.Int.Input("seed", default=0, min=0, max=2**64 - 1, control_after_generate=True),
            ],
            outputs=[io.Int.Output(display_name="seed", is_output_list=True)],
        )

    @classmethod
    def execute(cls, batch_size, seed):
        return io.NodeOutput([(seed + index) % (2**64) for index in range(batch_size)])


class VNPH3ChooseAlpha:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"input_transparency": ("MASK",), "segmented_foreground": ("MASK",)}}

    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("foreground_alpha",)
    FUNCTION = "choose"
    CATEGORY = "VN / P-H3 Portraits"

    def choose(self, input_transparency, segmented_foreground):
        if segmented_foreground.shape[0] != 1 or input_transparency.shape[0] != 1:
            raise ValueError("Use one expression image per run.")
        # LoadImage: white is transparent. BiRefNet: white is foreground.
        if torch.any(input_transparency > 0):
            transparency = input_transparency.to(segmented_foreground)
            if transparency.shape[-2:] != segmented_foreground.shape[-2:]:
                transparency = F.interpolate(transparency.unsqueeze(1), size=segmented_foreground.shape[-2:], mode="nearest").squeeze(1)
            return ((1 - transparency).clamp(0, 1),)
        return (segmented_foreground.clamp(0, 1),)
