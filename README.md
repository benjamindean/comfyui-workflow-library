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

| Folder | Workflow | First input |
| --- | --- | --- |
| P-H3 Portraits | 01 – Reference to Master Portrait | A full-body character reference and the character's intended height. |
| P-H3 Portraits | 02 – Master Portrait to Expression | A framed neutral master and an expression or gesture description. |
| P-H3 Portraits | 02B – Expression to Clean Face (LaMa) | One opaque expression loaded twice. Paint the eyes and mouth in the second copy with Mask Editor. |
| P-H3 Portraits | 03 – Expression to Eyes and Mouth | The opaque expression and the matching painted copy. The graph generates the alternate facial states and exports registered RGBA sprites. |
| P-H3 Portraits | 05 – Character Reference to Wardrobe Edit | A character reference and the garment changes. |
| P-H3 Editing | 01 – Precise Prompt Edit | A source image, an edit prompt, and a donor image if enabled. |
| P-H3 Backgrounds | 01 – Prompt to Background | A scene description. Choose the UHD export size and enable the cleanup pass if needed. |
| P-H3 Backgrounds | 02 – Background + Character + Pose to CG | An environment image, a character reference, and a pose guide if enabled. |
| Anima SnapRef | 03 – SnapRef – Character Lab | A reference image, reference mode, and a scene prompt. |
| P-H3 AusBoss | P-H3-Image Generate + Edit v1.1 | An edit image or a text prompt. Turn off **Edit a picture** to generate from text. |

For portrait sprites, retain the same source dimensions and placement when preparing the expression and the painted copy. The **Edit export masks** control on workflow 03 opens the editor for the saved take.

The AusBoss graph is adapted from [P-H3-Image Generate + Edit v1.1 by AusBoss](https://civitai.com/models/3039545/p-h3-image-generate-edit-or-8-pictures-auto-prompt?modelVersionId=3456119).
