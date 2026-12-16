"""P-H3 portrait workflow helpers; no model downloads or network calls."""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from .transparent_portrait import VNPH3TransparentPortrait, VNPH3ResizeRGBA
from .pipeline_nodes import VNPH3ChooseAlpha, VNPH3ExpressionSeeds
from .feature_textures import VNPH3FeatureReferences, VNPH3ExportFeatureTextures
from .registered_faces import (
    VNPH3ExportRegisteredFeatures, VNPH3FaceGuides,
    VNPH3LoadRegisteredExpression, VNPH3SaveAnimationPair,
)
from .contextual_faces import (
    VNPH3ExportContextualLayers, VNPH3LoadContextualMaster, VNPH3PrepareCleanHead, VNPH3PrepareContextualHead,
    VNPH3SaveContextualMaster,
)
from .automatic_faces import VNPH3ExportFeatureShapes, VNPH3SaveAutomaticMaster
from .portrait_variants import VNPH3SavePortraitVariants
from .portrait_extraction import VNPH3ExtractPortraitFeatures
from .toonout import VNPH3LoadToonOut
from .master_framing import VNPH3FrameMaster
from .lama_inpaint import VNPH3LamaEraseFeatures
from .masked_portrait_extraction import VNPH3ExtractPortraitFeaturesFromMask
from .pose_locked_variants import VNPH3ExtractPoseLockedTake, VNPH3PadPortraitForEdits, VNPH3SavePoseLockedPortraitVariants
from .sprite_mask_api import register_sprite_mask_routes

WEB_DIRECTORY = "./web"
register_sprite_mask_routes()

for node, name in (
    (VNPH3PadPortraitForEdits, "Pad Portrait without Resizing"),
    (VNPH3SavePoseLockedPortraitVariants, "Save Original Defaults and Three Facial Edits"),
    (VNPH3ExtractPoseLockedTake, "Extract the Matching Workflow 03 Take"),
):
    NODE_CLASS_MAPPINGS[node.__name__] = node
    NODE_DISPLAY_NAME_MAPPINGS[node.__name__] = f"P-H3 VN: {name}"
NODE_CLASS_MAPPINGS["VNPH3ExtractPortraitFeaturesFromMask"] = VNPH3ExtractPortraitFeaturesFromMask
NODE_DISPLAY_NAME_MAPPINGS["VNPH3ExtractPortraitFeaturesFromMask"] = "P-H3 VN: Extract Features from Painted Regions"
NODE_CLASS_MAPPINGS["VNPH3LamaEraseFeatures"] = VNPH3LamaEraseFeatures
NODE_DISPLAY_NAME_MAPPINGS["VNPH3LamaEraseFeatures"] = "P-H3 VN: LaMa Erase Painted Features"
NODE_CLASS_MAPPINGS["VNPH3LoadToonOut"] = VNPH3LoadToonOut
NODE_DISPLAY_NAME_MAPPINGS["VNPH3LoadToonOut"] = "P-H3 VN: Load ToonOut (Local)"
NODE_CLASS_MAPPINGS["VNPH3FrameMaster"] = VNPH3FrameMaster
NODE_DISPLAY_NAME_MAPPINGS["VNPH3FrameMaster"] = "P-H3 VN: Shared Master Portrait Framing"
NODE_CLASS_MAPPINGS["VNPH3TransparentPortrait"] = VNPH3TransparentPortrait
NODE_DISPLAY_NAME_MAPPINGS["VNPH3TransparentPortrait"] = "P-H3 VN: Transparent Portrait + Resize"
NODE_CLASS_MAPPINGS["VNPH3ResizeRGBA"] = VNPH3ResizeRGBA
NODE_DISPLAY_NAME_MAPPINGS["VNPH3ResizeRGBA"] = "P-H3 VN: Resize RGBA / Preserve Alpha"
NODE_CLASS_MAPPINGS["VNPH3ChooseAlpha"] = VNPH3ChooseAlpha
NODE_DISPLAY_NAME_MAPPINGS["VNPH3ChooseAlpha"] = "P-H3 VN: Preserve Input Alpha / Use BiRefNet"
NODE_CLASS_MAPPINGS["VNPH3ExpressionSeeds"] = VNPH3ExpressionSeeds
NODE_CLASS_MAPPINGS["VNPH3FeatureReferences"] = VNPH3FeatureReferences
NODE_DISPLAY_NAME_MAPPINGS["VNPH3FeatureReferences"] = "P-H3 VN: Isolated Eye and Mouth References"
NODE_CLASS_MAPPINGS["VNPH3ExportFeatureTextures"] = VNPH3ExportFeatureTextures
NODE_DISPLAY_NAME_MAPPINGS["VNPH3ExportFeatureTextures"] = "P-H3 VN: Export Only Five Feature Textures"
for node, name in (
    (VNPH3LoadRegisteredExpression, "Load Expression with Face Guides"),
    (VNPH3FaceGuides, "Eye and Mouth Guides"),
    (VNPH3SaveAnimationPair, "Save Animation Base and Reference"),
    (VNPH3ExportRegisteredFeatures, "Save Five Aligned Feature PNGs"),
    (VNPH3SaveContextualMaster, "Save Full-Resolution Animation Master"),
    (VNPH3PrepareCleanHead, "Prepare Skin-Only Head Edit"),
    (VNPH3SaveAutomaticMaster, "Save Clean Portrait with Automatic Face Regions"),
    (VNPH3LoadContextualMaster, "Load Full-Resolution Animation Master"),
    (VNPH3PrepareContextualHead, "Prepare Shared Head Reference"),
    (VNPH3ExportContextualLayers, "Align Edits and Save Five Overlays"),
    (VNPH3ExportFeatureShapes, "Render Five Feature-Only Overlays"),
    (VNPH3SavePortraitVariants, "Save Five Full Portrait Variants"),
    (VNPH3ExtractPortraitFeatures, "Extract Five Features from Full Portraits"),
):
    NODE_CLASS_MAPPINGS[node.__name__] = node
    NODE_DISPLAY_NAME_MAPPINGS[node.__name__] = f"P-H3 VN: {name}"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
