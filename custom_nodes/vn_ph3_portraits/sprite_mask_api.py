"""Local ComfyUI routes for the export-mask editor."""

import io

from aiohttp import web
from PIL import Image
from server import PromptServer

from .pose_locked_variants import resolve_pose_locked_take
from .sprite_masks import MASK_NAMES, mask_directory, prepare_masks, save_painted_masks


def register_sprite_mask_routes():
    routes = PromptServer.instance.routes

    @routes.post("/vn-ph3/sprite-masks/prepare")
    async def prepare(request):
        try:
            body = await request.json()
            relative, paths, metadata = resolve_pose_locked_take(body["take_folder"])
            _, manifest = prepare_masks(paths, metadata)
            return web.json_response({"take_folder": relative, "states": list(MASK_NAMES), **manifest})
        except (ValueError, KeyError, OSError) as error:
            return web.json_response({"error": str(error)}, status=400)

    @routes.get("/vn-ph3/sprite-masks/image")
    async def image(request):
        try:
            _, paths, _ = resolve_pose_locked_take(request.query["take_folder"])
            name = request.query["state"]
            kind = request.query.get("kind", "portrait")
            if name not in MASK_NAMES or kind not in ("portrait", "mask"):
                raise ValueError("Choose a portrait state or its mask.")
            if kind == "portrait":
                path = paths["reference" if name == "protect" else name]
            else:
                path = (mask_directory(paths) / f"{name}.png").resolve()
                if not path.is_relative_to(mask_directory(paths)):
                    raise ValueError("The mask must stay inside its take.")
            with Image.open(path) as original:
                image = original.convert("RGBA" if kind == "portrait" else "L")
                output = io.BytesIO()
                image.save(output, format="PNG")
            return web.Response(body=output.getvalue(), content_type="image/png", headers={"Cache-Control": "no-store"})
        except (ValueError, KeyError, OSError) as error:
            return web.json_response({"error": str(error)}, status=400)

    @routes.post("/vn-ph3/sprite-masks/save")
    async def save(request):
        try:
            body = await request.json()
            _, paths, metadata = resolve_pose_locked_take(body["take_folder"])
            manifest = save_painted_masks(paths, metadata, body["masks"], body["revision"])
            return web.json_response(manifest)
        except (ValueError, KeyError, OSError) as error:
            return web.json_response({"error": str(error)}, status=400)
