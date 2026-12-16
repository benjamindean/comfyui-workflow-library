"""Extract the rendered facial features from an approved portrait take."""

import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

import folder_paths
from nodes import PreviewImage

from .contextual_faces import as_bytes, as_image, contact_sheet
from .feature_textures import save_take
from .portrait_variants import STATES, comparison_sheet


MASTER = "mouth_closed"


def gray(rgba):
    return cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2GRAY)


def output_files(folder, names):
    root = Path(folder_paths.get_output_directory()).resolve()
    relative = Path(folder.strip())
    if not folder.strip() or relative.anchor or ".." in relative.parts:
        raise ValueError("Enter a take folder relative to the ComfyUI output folder.")
    directory = (root / relative).resolve()
    paths = {name: (directory / f"{name}.png").resolve() for name in names}
    if any(not path.is_relative_to(root) for path in paths.values()):
        raise ValueError("The take and all its PNGs must be inside the ComfyUI output folder.")
    missing = [path.name for path in paths.values() if not path.is_file()]
    if missing:
        raise ValueError(f"Missing files in {relative}: {', '.join(missing)}")
    return paths


def read_portrait(path):
    data = path.read_bytes()
    with Image.open(io.BytesIO(data)) as image:
        if image.format != "PNG" or image.mode != "RGBA":
            raise ValueError(f"{path.name} must be an RGBA PNG.")
        return np.array(image), hashlib.sha256(data).hexdigest()


def read_guides(text, size):
    try:
        guides = json.loads(text)
        x, y, right, bottom = guides["face"]
        polygons = (*guides["eyes_open"], *guides["eyes_closed"], guides["mouth"])
        palette = guides.get("skin_rgb")
        width, height = size
        valid = (
            tuple(guides["canvas"]) == size
            and all(type(value) is int for value in (x, y, right, bottom))
            and 0 <= x < right <= width and 0 <= y < bottom <= height
            and right - x >= 64 and bottom - y >= 64
            and 1 <= len(guides["eyes_open"]) == len(guides["eyes_closed"]) <= 2
            and all(len(polygon) >= 3 and all(
                type(px) is int and type(py) is int and x <= px < right and y <= py < bottom
                for px, py in polygon
            ) for polygon in polygons)
            and (palette is None or len(palette) == 3
                 and all(type(channel) is int and 0 <= channel <= 255 for channel in palette))
        )
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError("Use a face box with the visible-eye and mouth outlines.") from error
    if not valid:
        raise ValueError("Check the guide canvas size, face box, outlines, and optional skin_rgb values.")
    return guides


class PortraitExtraction:
    def __init__(self, master, guides):
        self.master = master
        self.face = tuple(guides["face"])
        self.skin_sample = guides.get("skin_rgb")
        x, y, right, bottom = self.face
        self.crop = np.s_[y:bottom, x:right]
        self.master_face = master[self.crop]
        self.height, self.width = self.master_face.shape[:2]
        self.open_eyes = tuple(self.polygon(points) for points in guides["eyes_open"])
        self.blink = tuple(self.polygon(points) for points in guides["eyes_closed"])
        self.mouth = self.polygon(guides["mouth"])
        self.search = np.logical_or.reduce((*self.open_eyes, *self.blink, self.mouth))
        eye_centers = np.array([np.argwhere(region).mean(axis=0)[::-1] for region in self.open_eyes])
        if len(eye_centers) == 2:
            eye_gap = np.linalg.norm(eye_centers[1] - eye_centers[0])
        else:
            eye_gap = float(np.ptp(np.argwhere(self.open_eyes[0]), axis=0).max()) * 1.5
        mouth_center = np.argwhere(self.mouth).mean(axis=0)[::-1]
        direction = mouth_center - eye_centers.mean(axis=0)
        distance = np.linalg.norm(direction)
        if eye_gap < 1 or distance < 1:
            raise ValueError("Use distinct eye and mouth regions for head alignment.")
        direction /= distance
        margin = max(12, round(eye_gap * .2))
        yy, xx = np.mgrid[:self.height, :self.width]
        projection = (xx-mouth_center[0])*direction[0] + (yy-mouth_center[1])*direction[1]
        # Mouth opening can change the jaw contour; neither belongs in the stable head anchors.
        mouth_edge = projection[self.mouth].min() - margin
        stable = ((self.master_face[..., 3] >= 250)
                  & ~ndimage.binary_dilation(self.search, iterations=margin)
                  & (projection < mouth_edge))
        if np.count_nonzero(stable) < 100:
            raise ValueError("Leave enough unpainted head detail around the eyes for alignment.")
        self.stable = stable.astype(np.uint8) * 255
        ys, xs = np.meshgrid(np.linspace(-1, 1, self.height), np.linspace(-1, 1, self.width), indexing="ij")
        self.basis = np.stack((np.ones_like(xs), xs, ys, xs**2, xs*ys, ys**2), axis=-1)

    def polygon(self, points):
        polygon = np.array(points, np.int32) - np.array(self.face[:2], np.int32)
        if cv2.contourArea(polygon) < 10:
            raise ValueError("A feature outline is too small. Check the guide coordinates.")
        mask = np.zeros((self.height, self.width), np.uint8)
        cv2.fillPoly(mask, [polygon], 1)
        return mask.astype(bool)

    def align(self, frame, name, landmarks=None, max_shift=4, minimum_correlation=None):
        face = frame[self.crop]
        reference = landmarks[self.crop] if landmarks is not None else face
        try:
            score, shift = cv2.findTransformECC(
                gray(self.master_face), gray(reference), np.eye(2, 3, dtype=np.float32),
                cv2.MOTION_TRANSLATION,
                (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 70, 1e-6), self.stable, 5,
            )
        except cv2.error as error:
            raise ValueError(f"Could not match the face in {name}. Check the reference and guide placement.") from error
        minimum = (.92 if landmarks is not None else .94) if minimum_correlation is None else minimum_correlation
        displacement = np.linalg.norm(shift[:, 2])
        if score < minimum or displacement > max_shift:
            raise ValueError(
                f"{name} failed head alignment (correlation {score:.3f}, shift {displacement:.2f} px). "
                "Use the mask and five variants from the same original expression and pose."
            )
        warped = cv2.warpAffine(
            face, shift, (self.width, self.height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return warped, {"correlation": float(score), "offset": shift[:, 2].round(3).tolist()}

    def skin_color(self, face, envelope):
        rgb = face[..., :3].astype(np.float32)
        if self.skin_sample is None:
            red, green, blue = rgb.transpose(2, 0, 1)
            matches = ((red >= 214) & (red-green >= 10) & (red-green <= 61)
                       & (green-blue >= 3) & (red-blue <= 88))
        else:
            matches = np.max(abs(rgb - self.skin_sample), axis=-1) <= 36
        ring = ndimage.binary_dilation(envelope, iterations=21) & ~envelope & ~self.search
        samples = ring & matches & (face[..., 3] >= 250)
        predictors, colors = self.basis[samples][::2], rgb[samples][::2]
        if len(colors) < 100:
            raise ValueError("Too little nearby skin for this guide. Check the outline or set skin_rgb in the guides.")
        inliers = np.ones(len(colors), dtype=bool)
        for _ in range(4):
            fit = np.linalg.lstsq(predictors[inliers], colors[inliers], rcond=None)[0]
            residual = np.max(abs(predictors @ fit - colors), axis=-1)
            inliers = residual <= max(5, np.quantile(residual, .8))
        return np.float32(np.clip(self.basis @ fit, 0, 255))

    def matte(self, face, envelope, backing, is_mouth):
        rgb = face[..., :3].astype(np.float32)
        skin = self.skin_color(face, envelope)
        delta = rgb - skin
        contrast = np.max(abs(delta), axis=-1)
        safe = envelope & (face[..., 3] >= 250)
        if backing is not None:
            protected = (np.max(abs(backing[..., :3] - skin), axis=-1) > 43)
            protected &= np.max(abs(rgb - backing[..., :3]), axis=-1) < 39
            safe &= ~ndimage.binary_dilation(protected, iterations=1)
        strong = (contrast >= (24 if is_mouth else 30)) & safe
        clusters = ndimage.binary_closing(strong, iterations=2)
        labels, count = ndimage.label(clusters, structure=np.ones((3, 3)))
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        sizes[0] = 0
        if not sizes.any():
            raise ValueError("No clear artwork was found inside a feature outline.")
        main = labels == sizes.argmax()
        distance = ndimage.distance_transform_edt(~main)
        nearby = np.unique(labels[(distance <= (28 if is_mouth else 17)) & (labels > 0)])
        keep = nearby[sizes[nearby] >= (12 if is_mouth else 15)]
        shape = ndimage.binary_fill_holes(np.isin(labels, keep)) & safe
        if not shape.any():
            raise ValueError("A feature outline captured too little artwork. Check its placement.")
        core = ndimage.binary_erosion(shape, iterations=2)
        if not core.any():
            core = shape & strong
        vicinity = ndimage.binary_dilation(shape, iterations=3) & safe
        nearest = ndimage.distance_transform_edt(~core, return_distances=False, return_indices=True)
        pigment = rgb[nearest[0], nearest[1]]
        direction = pigment - skin
        strength = np.sum(delta * direction, axis=-1) / np.maximum(1, np.sum(direction**2, axis=-1))
        alpha = np.clip(strength, 0, 1)
        alpha[core] = 1
        alpha[~vicinity | ((contrast < 11) & ~core)] = 0
        # Separate the antialiased foreground color from the original skin.
        floor = np.where(delta < 0, -delta / np.maximum(1, skin), delta / np.maximum(1, 255-skin)).max(axis=-1)
        alpha = np.where(alpha > 0, np.maximum(alpha, floor), 0)
        rgb = skin + delta / np.maximum(alpha[..., None], 1/255)
        rgba = np.uint8(np.rint(np.dstack((np.clip(rgb, 0, 255), alpha*255))))
        if not is_mouth:
            if self.skin_sample is None:
                red, green, blue = rgba[..., :3].astype(np.int16).transpose(2, 0, 1)
                skin_tone = ((red >= 176) & (green >= 112) & (red-green >= 12)
                             & (green-blue >= 4) & (red-blue < 108))
            else:
                skin_tone = np.max(abs(rgba[..., :3].astype(np.float32) - skin), axis=-1) < 27
            rgba[skin_tone] = 0
        components, count = ndimage.label(rgba[..., 3] > 0, structure=np.ones((3, 3)))
        sizes = np.bincount(components.ravel(), minlength=count + 1)
        rgba[sizes[components] < (3 if is_mouth else 28)] = 0
        rgba[rgba[..., 3] == 0] = 0
        return rgba, skin, safe, shape

    def extract(self, sources, clean_body=None, clean_reference=None, default_reference=None):
        faces, registration = {MASTER: self.master_face}, {MASTER: {"correlation": 1.0, "offset": [0, 0]}}
        for state in STATES:
            if state != MASTER:
                faces[state], registration[state] = self.align(sources[state], state)
        states = list(STATES)
        if default_reference is not None:
            faces["mouth_default"], registration["mouth_default"] = self.align(default_reference, "mouth_default")
            states.append("mouth_default")
        backing = None
        if clean_body is not None:
            backing, registration["protection"] = self.align(clean_body, "protection pair", clean_reference)

        body = self.master.copy()
        for region in (*self.open_eyes, self.mouth):
            layer, skin, safe, shape = self.matte(self.master_face, region, backing, region is self.mouth)
            distance = ndimage.distance_transform_edt(~(shape | (layer[..., 3] > 0)))
            weight = np.float32(np.clip((7 - distance) / 4, 0, 1) * safe)[..., None]
            source_rgb = self.master_face[..., :3]
            rgb = np.uint8(np.rint(source_rgb + (skin - source_rgb) * weight))
            affected = weight[..., 0] > 0
            body[self.crop][affected, :3] = rgb[affected]

        layers = {}
        for state in states:
            regions = self.open_eyes if state == "eyes_open" else self.blink if state == "eyes_closed" else (self.mouth,)
            rgba = np.zeros_like(body)
            for region in regions:
                feature, _, _, _ = self.matte(faces[state], region, backing, state.startswith("mouth"))
                visible = feature[..., 3] > 0
                if not visible.any() or np.any(self.master_face[..., 3][visible] < 250):
                    raise ValueError(f"{state} is empty or crosses the original portrait silhouette.")
                rgba[self.crop][visible] = feature[visible]
            layers[state] = rgba

        coverage = {name: int(np.count_nonzero(rgba[..., 3])) for name, rgba in layers.items()}
        return body, layers, registration, coverage


class VNPH3ExtractPortraitFeatures:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "take_folder": ("STRING", {"default": "PH3_Portraits/FullPortraitVariants/take_0001"}),
                "guides": ("STRING", {"multiline": True}),
                "output_prefix": ("STRING", {"default": "PH3_Portraits/ExtractedFaceLayers"}),
                "preview_size": ("INT", {"default": 250, "min": 96, "max": 720}),
            },
            "optional": {
                "protection_folder": ("STRING", {"default": ""}),
                "default_reference": ("IMAGE",),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "VN / P-H3 Portraits"

    @classmethod
    def IS_CHANGED(cls, take_folder, protection_folder="", **_):
        paths = list(output_files(take_folder, STATES).values())
        if protection_folder.strip():
            paths.extend(output_files(protection_folder, ("body", "expression_for_03")).values())
        stamps = [path.stat() for path in paths]
        return tuple((str(path), stat.st_mtime_ns, stat.st_size) for path, stat in zip(paths, stamps))

    def save(self, take_folder, guides, output_prefix, preview_size, protection_folder="", prompt=None, extra_pnginfo=None, default_reference=None):
        loaded = {state: read_portrait(path) for state, path in output_files(take_folder, STATES).items()}
        portraits = {state: pair[0] for state, pair in loaded.items()}
        master = portraits[MASTER]
        if not all(frame.shape == master.shape for frame in portraits.values()):
            raise ValueError("Use the five full PNGs from one take on the same canvas.")
        settings = read_guides(guides, (master.shape[1], master.shape[0]))
        clean_body = clean_reference = None
        protection_sha = {}
        if protection_folder.strip():
            protection = output_files(protection_folder, ("body", "expression_for_03"))
            clean_body, protection_sha["body"] = read_portrait(protection["body"])
            clean_reference, protection_sha["expression_for_03"] = read_portrait(protection["expression_for_03"])
            if clean_body.shape != master.shape or clean_reference.shape != master.shape:
                raise ValueError("The optional protection pair must share the take's canvas.")
        extractor = PortraitExtraction(master, settings)
        default_pixels = None
        if default_reference is not None:
            original_rgb = as_bytes(default_reference, 3)
            if original_rgb.shape[:2] != master.shape[:2]:
                raise ValueError("The original mouth reference must share the portraits' full canvas.")
            default_pixels = np.dstack((original_rgb, np.full(master.shape[:2], 255, np.uint8)))
        body, layers, registration, coverage = extractor.extract(
            portraits, clean_body, clean_reference, default_reference=default_pixels
        )
        base = Image.fromarray(body)
        sprites = {name: Image.fromarray(pixels) for name, pixels in layers.items()}
        metadata = {"vn_feature_extraction": {
            "take_folder": take_folder, "master": MASTER, "guides": settings,
            "source_sha256": {state: pair[1] for state, pair in loaded.items()},
            "protection_folder": protection_folder, "protection_sha256": protection_sha,
            "local_registration": registration, "feature_alpha_pixels": coverage,
            "default_reference_rgb_sha256": (hashlib.sha256(default_pixels[..., :3].tobytes()).hexdigest()
                                             if default_pixels is not None else None),
        }}
        previews = (
            contact_sheet(base, sprites, preview_size),
            contact_sheet(base, sprites, preview_size, extractor.face),
            comparison_sheet(base.crop(extractor.face), {name: image.crop(extractor.face) for name, image in sprites.items()},
                             preview_size),
        )
        result = save_take({"body": base, **sprites}, output_prefix, metadata, prompt, extra_pnginfo)
        for preview in previews:
            result["ui"]["images"] += PreviewImage().save_images(as_image(np.asarray(preview)))["ui"]["images"]
        return result
