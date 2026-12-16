# ComfyUI Workflow Library

Ten workflows for portrait creation, facial sprite extraction, prompt-based image editing, environment generation, and character references. The example prompts are generic. Select your own input images and model files in ComfyUI.

## Install

1. Clone or download this repository while signed in to GitHub. Use a current [ComfyUI installation](https://docs.comfy.org/installation), with the native P-Image-OSS, Image Compare, and text generation nodes. The export was checked against ComfyUI 0.49.1.
2. Install the node packages for the workflows you plan to use. Restart ComfyUI and reload the browser after installing nodes.
3. Download the weights listed below into the corresponding folders under `ComfyUI/models/`, or into equivalent folders in your `extra_model_paths.yaml` configuration. Model publishers list their own access and usage terms.
4. Open a JSON file from `workflows/` in ComfyUI by dragging it onto the canvas or choosing **Workflow → Open**. To add the whole collection to the sidebar, copy the workflow subfolders into your ComfyUI user profile's `workflows/` directory, typically `ComfyUI/user/default/workflows/`.
5. Choose the input images, confirm the model selections, and queue the graph. For an optional image slot left unused, keep its switch off. If your ComfyUI version validates an empty optional loader, select the primary source in that slot while leaving the switch off.

## Node packages

| Workflows | Install |
| --- | --- |
| P-H3 Portraits 01, 02, 02B, 03 | Copy this repository's `custom_nodes/vn_ph3_portraits/` into `ComfyUI/custom_nodes/`. If that package already exists, use a single copy. The helper uses Pillow, NumPy, SciPy, and OpenCV in ComfyUI's Python environment. Install `opencv-python-headless` there only if `cv2` is missing. |
| P-H3 Portraits 05, P-H3 Editing, P-H3 Backgrounds | Use native ComfyUI nodes. |
| Anima SnapRef | Copy the `comfyui_nodes/snapref/` package from [ArcAnima/SnapRef](https://github.com/ArcAnima/SnapRef#installation) to `ComfyUI/custom_nodes/snapref/`. |
| P-H3 AusBoss | Install [ComfyUI-AusBoss](https://github.com/ausboss/ComfyUI-AusBoss) with ComfyUI Manager or from the upstream installation instructions. This workflow was prepared with AusBoss 2.30.0. |

## Model files

### P-H3 / P-Image-OSS

Download the selected files from [PrunaAI/P-Image-OSS-Comfy](https://huggingface.co/PrunaAI/P-Image-OSS-Comfy). For the AusBoss workflow, start with **Low VRAM** to use these model selections. The High VRAM preset selects a different diffusion model and encoder, plus a BF16 prompt writer, all listed in the workflow's note.

| Folder under `models/` | File |
| --- | --- |
| `diffusion_models/` | `p-h3-image_w4a8.safetensors` |
| `text_encoders/` | `p-h3-image_text_encoder_w4a8.safetensors` |
| `vae/` | `p-h3-image_vae_int8_convrot.safetensors` |
| `text_encoders/` | `p-h3-image_prompt_upsampler_int8_convrot.safetensors` for prompt enhancement |
| `background_removal/` | [BiRefNet_toonout.safetensors](https://huggingface.co/1038lab/BiRefNet/blob/main/BiRefNet_toonout.safetensors) for portrait workflows 01, 02B, and 03 |
| `inpaint/` | [big-lama.pt](https://huggingface.co/fashn-ai/LaMa/blob/main/big-lama.pt) for portrait workflows 02B and 03 |

The 02B clean-face graph uses LaMa and ToonOut alone. With a custom model directory configuration, put `inpaint/` alongside the `background_removal/` directory containing ToonOut, or register it separately.

For AusBoss **Upscale the result**, get `diffusion_models/seedvr2_3b_int8_convrot.safetensors` and `vae/seedvr2_ema_vae_fp16.safetensors` from [Comfy-Org/SeedVR2](https://huggingface.co/Comfy-Org/SeedVR2).

### Anima SnapRef

| Folder under `models/` | File |
| --- | --- |
| `diffusion_models/` | `anima-base-v1.0.safetensors` |
| `text_encoders/` | `qwen_3_06b_base.safetensors` |
| `vae/` | `qwen_image_vae.safetensors` |
| `loras/` | `snapref_v2s_pre1.safetensors` |
| `text_encoders/` | Optional [qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors](https://huggingface.co/black-forest-labs/flux-3-image-klein-comfy/blob/main/text_encoders/qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors) for the prompt enhancer |

Get the base model, encoder, and VAE from [CircleStone Labs](https://huggingface.co/circlestone-labs/Anima) and the adapter from the [SnapRef weights list](https://github.com/ArcAnima/SnapRef#weights). Choose the adapter in the SnapRef node and add a reference in its image panel. The prompt enhancer starts off.

## Workflows

Saved images go to ComfyUI's output directory. Review previews appear in the graph.

| Folder and workflow | Purpose and inputs | Saved output |
| --- | --- | --- |
| **P-H3 Portraits** · 01 – Reference to Master Portrait | Establish a reusable neutral portrait with consistent scale and framing. Load a full-body reference and set the character height and shared camera settings. | A square neutral master for workflow 02, a full-body source image, and a marked height guide for review. |
| **P-H3 Portraits** · 02 – Master Portrait to Expression | Create an expression or gesture while retaining the master portrait's framing. Load the neutral master, describe the change, and set the batch size for multiple candidates. | One opaque expression PNG per candidate at the master image's dimensions. |
| **P-H3 Portraits** · 02B – Expression to Clean Face (LaMa) | Prepare a transparent body layer for interchangeable eyes and mouths. Load the same opaque expression twice and paint the visible eyes and mouth on the second copy. LaMa fills the painted regions and ToonOut supplies the shared silhouette. | A transparent clean body, the original expression with the same transparency, and an opaque clean-face preview. |
| **P-H3 Portraits** · 03 – Expression to Eyes and Mouth | Make blink and speech sprites from one approved expression. Load the original opaque portrait and its matching painted mask. The graph generates closed eyes and two speaking mouth shapes while reusing the default open eyes and closed mouth. | A take of full-portrait variants and references, plus a clean body and aligned RGBA overlays for the eyes and mouth, including the original resting mouth. |
| **P-H3 Portraits** · 05 – Character Reference to Wardrobe Edit | Change selected garments while keeping the reference pose, character, and framing. Load a character image and describe the clothing change. | An edited portrait PNG at the original image's dimensions. |
| **P-H3 Editing** · 01 – Precise Prompt Edit | Make a targeted or full-image edit from a prompt. Load a source image, optionally add a donor image, and use the focus crop or a painted mask to limit the edit. | An edited RGB PNG at the original dimensions, with a before-and-after comparison in the graph. |
| **P-H3 Backgrounds** · 01 – Prompt to Background | Generate a widescreen environment from a text description. Enable the optional cleanup pass to correct visible geometry or object details. | A 16:9 background PNG resized to the selected UHD dimensions, 3840 × 2160 or 7680 × 4320. |
| **P-H3 Backgrounds** · 02 – Background + Character + Pose to CG | Place a referenced character into an existing environment. Supply a background plate and character reference, with an optional pose guide. Mask Lock lets you preserve the plate outside a painted region. | A scene PNG with the plate's aspect ratio. Mask Lock saves at the plate's original dimensions. |
| **Anima SnapRef** · 03 – SnapRef – Character Lab | Generate a new composition using a reference for character identity, style, or both. Add a reference in SnapRef, select its mode, and describe the desired scene. | An illustration PNG at the width and height set in the workflow. |
| **P-H3 AusBoss** · P-H3-Image Generate + Edit v1.1 | Generate from text or edit an existing image with up to seven additional reference images. The prompt writer and 2× SeedVR2 upscale are optional. | A generated or edited image, saved as PNG by default. Edit mode offers a before-and-after comparison. |

For portrait sprites, retain the same source dimensions and placement when preparing the expression and the painted copy. The **Edit export masks** control on workflow 03 opens the editor for the saved take.

The AusBoss graph is adapted from [P-H3-Image Generate + Edit v1.1 by AusBoss](https://civitai.com/models/3039545/p-h3-image-generate-edit-or-8-pictures-auto-prompt?modelVersionId=3456119).
