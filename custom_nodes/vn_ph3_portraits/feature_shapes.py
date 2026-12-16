"""Trace and render transparent facial features in the portrait's coordinates."""

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve


@dataclass
class Feature:
    name: str
    box: tuple
    alpha: np.ndarray

    @property
    def region(self):
        x, y, right, bottom = self.box
        return np.s_[y:bottom, x:right]

    def axes(self):
        """Find the left and right corners in the feature's own crop."""
        y, x = np.nonzero(self.alpha >= 128)
        left, right = np.quantile(x, [.015, .985])
        span = right - left
        band = max(1, span * .075)
        tips = (y[x <= left + band], y[x >= right - band])
        start = np.array([left, np.median(tips[0])])
        end = np.array([right, np.median(tips[1])])
        axis = end - start
        normal = np.array([-axis[1], axis[0]])
        if span < 8 or abs(axis[1]) > .8 * span:
            raise ValueError(f"Unclear {self.name} corners. Review the pose or try another clean-face seed.")
        return start, axis, normal


def trace_feature(pixels, plate, box, protect, name):
    x, y, right, bottom = box
    area = np.s_[y:bottom, x:right]
    source = pixels[area]
    change = np.max(np.abs(source[..., :3].astype(np.int16) - plate[area][..., :3]), axis=-1)
    editable = (source[..., 3] == 255) & ~protect[area]
    strong = (change >= 32) & editable
    # Group disconnected ink, highlights and iris within one contour. Only
    # the search window is rectangular. It never becomes layer opacity.
    radius = max(1, round((right - x) * .014))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)
    joined = cv2.morphologyEx(strong.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    seed = joined
    if name.startswith("eye"):
        # Remove narrow branches from nearby hair, eyebrow and face ink
        # before selecting the body of the eye.
        width = max(3, round((right - x) * .035) * 2 + 1)
        shape = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
        seed = cv2.morphologyEx(joined, cv2.MORPH_OPEN, shape)
    labels, count = ndimage.label(seed, structure=np.ones((3, 3)))
    weights = np.bincount(labels.ravel(), weights=(strong * change).ravel(), minlength=count + 1)
    weights[0] = 0
    if not count or weights.max() == 0:
        raise ValueError(f"Could not isolate {name}. Review the pose or try another clean-face seed.")
    main = labels == weights.argmax()
    if name.startswith("eye"):
        nearby = ndimage.binary_dilation(main, iterations=max(3, round((right - x) * .061)))
        main = ndimage.binary_propagation(main, mask=nearby & (joined > 0))
    main = ndimage.binary_fill_holes(main)
    row, col = np.nonzero(main)
    border = max(np.count_nonzero(main[[0, -1], :], axis=1).max(),
                 np.count_nonzero(main[:, [0, -1]], axis=0).max())
    if np.ptp(col) < max(9, .27 * (right - x)) or border > max(6, np.ptp(col) * .15):
        raise ValueError(f"The {name} contour is incomplete. Review the pose or try another clean-face seed.")
    edge = ndimage.binary_dilation(main, iterations=max(2, radius))
    alpha = np.uint8(np.rint(np.clip((change - 6) / 25, 0, 1) * 255))
    alpha[main] = 255
    alpha[~edge | ~editable] = 0
    # Preserve exact compositing where the feature edge carries antialiasing.
    src = source[..., :3].astype(np.float32)
    bg = plate[area][..., :3].astype(np.float32)
    lower = np.where(src < bg, (bg-src) / np.maximum(1, bg), (src-bg) / np.maximum(1, 255-bg))
    minimum = np.uint8(np.ceil(255 * lower.max(axis=-1)))
    alpha = np.where(alpha > 0, np.maximum(alpha, minimum), 0).astype(np.uint8)
    return Feature(name, box, alpha)


def trace_features(pixels, plate, boxes, protect):
    return {name: trace_feature(pixels, plate, box, protect, name) for name, box in boxes.items()}


def blend_skin(source, donor, fill):
    """Keep the donor shading and meet the original skin at the boundary."""
    y, x = np.nonzero(fill)
    index = np.full(fill.shape, -1)
    index[y, x] = np.arange(len(x))
    donor = donor.astype(np.float32)
    skin = np.median(donor[fill], axis=0)
    valid = np.float32(np.max(abs(donor - skin), axis=-1) < 23)
    sigma = max(1.5, fill.shape[1] * .026)
    coverage = cv2.GaussianBlur(valid, (0, 0), sigma)[..., None]
    blurred = cv2.GaussianBlur(donor * valid[..., None], (0, 0), sigma)
    guess = np.where(coverage > .025, blurred / np.maximum(.025, coverage), skin)
    edge_delta = source.astype(np.float32) - guess
    # Hair and remaining antialiased ink are not a valid skin color sample.
    confidence = np.clip((24 - np.max(abs(edge_delta), axis=-1)) / 11, 0, 1)
    edge_delta *= confidence[..., None]
    ids = index[y, x]
    rows, cols, weights = [ids], [ids], [np.full(len(x), 4.0)]
    boundary = np.zeros((len(x), 3))
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        nearby = index[y + dy, x + dx]
        inside = nearby >= 0
        rows.append(ids[inside])
        cols.append(nearby[inside])
        weights.append(-np.ones(inside.sum()))
        boundary[~inside] += edge_delta[(y + dy)[~inside], (x + dx)[~inside]]
    system = sparse.csr_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
                               shape=(len(x), len(x)))
    color = spsolve(system, boundary) + guess[y, x]
    return np.uint8(np.rint(np.clip(color, 0, 255)))


def plate_from_traces(pixels, candidate, features, protect):
    body = pixels.copy()
    for feature in features.values():
        area = feature.region
        source, donor = pixels[area][..., :3], candidate[area][..., :3]
        visible = feature.alpha > 0
        width = np.ptp(np.nonzero(visible)[1])
        distance = ndimage.distance_transform_edt(~visible)
        # Faint crease and lip lines can be separate from the main feature.
        # Include nearby erased ink without adding it to the sprite alpha.
        is_mouth = feature.name == "mouth"
        detail = (donor.astype(np.int16) - source).max(axis=-1) > (10 if is_mouth else 16)
        detail &= distance < width * (.36 if is_mouth else .12)
        fill = ndimage.binary_dilation(visible | detail, iterations=max(2, round(width * .055)))
        fill &= ~protect[area] & (pixels[area][..., 3] == 255)
        fill[[0, -1], :] = False
        fill[:, [0, -1]] = False
        if not fill.any():
            raise ValueError(f"The cleanup cannot reach the {feature.name} skin safely.")
        body[area][fill, :3] = blend_skin(source, donor, fill)
    return body


def extract_rgba(pixels, body, feature):
    """Unmix antialiased feature edges from the skin beneath them."""
    src = pixels[feature.region][..., :3].astype(np.float32)
    bg = body[feature.region][..., :3].astype(np.float32)
    change = np.max(np.abs(src - bg), axis=-1)
    minimum = np.max(np.where(src < bg, (bg-src) / np.maximum(1, bg), (src-bg) / np.maximum(1, 255-bg)), axis=-1)
    alpha = np.maximum(np.minimum(feature.alpha / 255, np.clip((change - 4) / 33, 0, 1)), minimum)
    alpha = np.uint8(np.ceil(255 * alpha))
    alpha[(feature.alpha == 0) | (change < 11)] = 0
    opacity = alpha[..., None] / 255
    rgb = bg + (src - bg) / np.maximum(opacity, 1 / 255)
    rgb = np.uint8(np.rint(np.clip(rgb, 0, 255)))
    rgb[alpha == 0] = 0
    return np.dstack((rgb, alpha))


def path(start, axis, normal, t, offset):
    return start + t[:, None] * axis + np.asarray(offset)[..., None] * normal


def fill_band(draw, start, axis, normal, t, upper, lower, color, scale):
    outline = np.vstack((path(start, axis, normal, t, upper), path(start, axis, normal, t, lower)[::-1]))
    draw.polygon([tuple(point) for point in outline * scale], fill=color)


def canvas(feature):
    height, width = feature.alpha.shape
    scale = 3
    image = Image.new("RGBA", (width * scale, height * scale))
    return image, ImageDraw.Draw(image), scale


def finish_shape(image, feature, editable):
    height, width = feature.alpha.shape
    rendered = np.asarray(image.resize((width, height), Image.Resampling.LANCZOS)).copy()
    # A protected contour (for example a bang crossing the eye) remains on
    # the body in front of the feature at the same source pixel.
    rendered[~editable[feature.region] | (rendered[..., 3] == 0)] = 0
    if not rendered[..., 3].any():
        raise ValueError(f"The generated {feature.name} is hidden by the original portrait.")
    return rendered


def ink_color(pixels, feature):
    rgb = pixels[feature.region][feature.alpha >= 230, :3]
    luma = rgb @ np.array([.299, .587, .114])
    return tuple(np.uint8(np.median(rgb[luma <= np.quantile(luma, .20)], axis=0))) + (255,)


def feature_height(feature, start, axis):
    """Measure filled thickness across the center of the feature."""
    y, x = np.nonzero(feature.alpha >= 180)
    points = np.column_stack((x, y)) - start
    distance = np.linalg.norm(axis)
    position = (points @ axis) / (distance**2)
    cuts = np.linspace(.28, .72, 10)
    occupancy = np.histogram(position, bins=cuts)[0]
    return float(np.median(occupancy) / ((cuts[1] - cuts[0]) * distance**2))


def blink(pixels, feature, editable):
    start, axis, normal = feature.axes()
    height = feature_height(feature, start, axis)
    if height < .13:
        raise ValueError(f"The source {feature.name} does not have a clear open eye. Use an eyes-open expression.")
    image, draw, scale = canvas(feature)
    t = np.linspace(0, 1, 65)
    arc = np.sin(np.pi * t)
    lid = (.035 + min(.085, height * .22)) * arc
    thickness = (.008 + .020 * t) * arc**.65
    fill_band(draw, start, axis, normal, t, lid-thickness, lid+thickness, ink_color(pixels, feature), scale)
    return finish_shape(image, feature, editable)


def mouth_states(pixels, body, feature, editable):
    start, axis, normal = feature.axes()
    t = np.linspace(0, 1, 65)
    arc = np.sin(np.pi * t)**.85
    source_height = feature_height(feature, start, axis)
    closed_curve = (.014 + min(.045, source_height * .13)) * arc
    ink = ink_color(pixels, feature)
    inner = tuple(np.uint8(np.clip(np.asarray(ink[:3], dtype=float) + [35, 20, 23], 0, 255))) + (255,)
    outlines = {}
    apertures = {"mouth_closed": 0, "mouth_half_open": .090, "mouth_open": .225}
    for name, opening in apertures.items():
        if name == "mouth_open" and .26 <= source_height <= .90:
            outlines[name] = extract_rgba(pixels, body, feature)
            apertures[name] = float(source_height)
            continue
        image, draw, scale = canvas(feature)
        upper = closed_curve - opening * .30 * arc
        lower = closed_curve + opening * .70 * arc
        thickness = .019 * arc
        fill_band(draw, start, axis, normal, t, upper-thickness, lower+thickness, ink, scale)
        if opening:
            fill_band(draw, start, axis, normal, t, upper, lower, inner, scale)
        outlines[name] = finish_shape(image, feature, editable)
    closed, half, opened = (np.count_nonzero(sprite[..., 3]) for sprite in outlines.values())
    if not 0 < closed < half < opened:
        raise ValueError("The mouth states are too clipped to distinguish. Review the pose.")
    return outlines, apertures
