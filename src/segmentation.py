"""HSV color-based segmentation and morphological refinement."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class SegmentationResult:
    """Outputs of color-based segmentation and morphological cleanup."""

    apple_mask_raw: np.ndarray
    orange_mask_raw: np.ndarray
    apple_mask: np.ndarray
    orange_mask: np.ndarray
    combined_mask: np.ndarray
    apple_components: int
    orange_components: int


def _in_range_mask(hsv_image: np.ndarray, bounds: dict[str, Any]) -> np.ndarray:
    """Create a binary mask for a single HSV [lower, upper] interval."""
    lower = np.array(bounds["lower"], dtype=np.uint8)
    upper = np.array(bounds["upper"], dtype=np.uint8)
    return cv2.inRange(hsv_image, lower, upper)


def create_apple_mask(
    hsv_image: np.ndarray, apple_cfg: dict[str, Any]
) -> np.ndarray:
    """Generate binary mask for red, green, and yellow apples in HSV space.

    Red hue wraps around 0/179 in OpenCV HSV, so both red_low and red_high
    intervals are always combined when present. Green and yellow apple ranges
    are optional and controlled by `enabled`.
    """
    mask = np.zeros(hsv_image.shape[:2], dtype=np.uint8)

    for key in ("red_low", "red_high"):
        if key in apple_cfg:
            mask = cv2.bitwise_or(mask, _in_range_mask(hsv_image, apple_cfg[key]))

    for key in ("green_apple", "yellow_apple"):
        sub_cfg = apple_cfg.get(key)
        if sub_cfg and sub_cfg.get("enabled", True):
            mask = cv2.bitwise_or(mask, _in_range_mask(hsv_image, sub_cfg))

    return mask


def create_orange_mask(
    hsv_image: np.ndarray, orange_cfg: dict[str, Any]
) -> np.ndarray:
    """Generate binary mask for oranges in HSV space."""
    mask = np.zeros(hsv_image.shape[:2], dtype=np.uint8)
    if "primary" in orange_cfg:
        mask = cv2.bitwise_or(mask, _in_range_mask(hsv_image, orange_cfg["primary"]))

    for extra in orange_cfg.get("extra_ranges", []):
        mask = cv2.bitwise_or(mask, _in_range_mask(hsv_image, extra))

    return mask


def resolve_mask_overlaps(
    apple_mask: np.ndarray,
    orange_mask: np.ndarray,
    hsv_image: np.ndarray,
    orange_cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Ensure apple and orange masks do not claim the same pixels.

    If custom thresholds cause overlap, each overlapping pixel is assigned to
    orange only when its hue is closer to the center of the orange hue range;
    otherwise it stays in the apple mask.
    """
    overlap = cv2.bitwise_and(apple_mask, orange_mask)
    if not np.any(overlap):
        return apple_mask, orange_mask

    apple_out = apple_mask.copy()
    orange_out = orange_mask.copy()

    primary = orange_cfg.get("primary", {})
    o_low_h = int(primary.get("lower", [10, 95, 65])[0])
    o_high_h = int(primary.get("upper", [23, 255, 255])[0])
    orange_center_h = 0.5 * (o_low_h + o_high_h)
    orange_half_width = max(1.0, 0.5 * (o_high_h - o_low_h))

    overlap_ys, overlap_xs = np.where(overlap > 0)
    hues = hsv_image[overlap_ys, overlap_xs, 0].astype(np.float32)

    # Pixels near the core of the orange hue interval belong to orange; edge hues go to apple
    orange_wins = np.abs(hues - orange_center_h) <= (0.6 * orange_half_width)
    apple_out[overlap_ys[orange_wins], overlap_xs[orange_wins]] = 0
    orange_out[overlap_ys[~orange_wins], overlap_xs[~orange_wins]] = 0

    return apple_out, orange_out


def _build_kernel(size: int, use_ellipse: bool) -> np.ndarray:
    """Create an odd-sized morphological structuring element."""
    k = max(3, int(size))
    if k % 2 == 0:
        k += 1
    shape = cv2.MORPH_ELLIPSE if use_ellipse else cv2.MORPH_RECT
    return cv2.getStructuringElement(shape, (k, k))


def apply_morphology(
    mask: np.ndarray, morph_cfg: dict[str, Any]
) -> tuple[np.ndarray, int]:
    """Apply morphological opening, closing, and connected-component noise filtering.

    Args:
        mask: Binary uint8 mask (0 or 255).
        morph_cfg: Morphology section from settings.yaml.

    Returns:
        Tuple of (cleaned_mask, retained_component_count).
    """
    if not np.any(mask):
        return np.zeros_like(mask), 0

    use_ellipse = bool(morph_cfg.get("use_ellipse_kernel", True))
    open_k = int(morph_cfg.get("open_kernel_size", 5))
    open_iters = int(morph_cfg.get("open_iterations", 1))
    close_k = int(morph_cfg.get("close_kernel_size", 9))
    close_iters = int(morph_cfg.get("close_iterations", 2))
    min_area = int(morph_cfg.get("min_component_area", 200))

    cleaned = mask.copy()
    if open_iters > 0 and open_k >= 3:
        open_kernel = _build_kernel(open_k, use_ellipse)
        cleaned = cv2.morphologyEx(
            cleaned, cv2.MORPH_OPEN, open_kernel, iterations=open_iters
        )

    if close_iters > 0 and close_k >= 3:
        close_kernel = _build_kernel(close_k, use_ellipse)
        cleaned = cv2.morphologyEx(
            cleaned, cv2.MORPH_CLOSE, close_kernel, iterations=close_iters
        )

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        cleaned, connectivity=8
    )
    if num_labels <= 1:
        return np.zeros_like(cleaned), 0

    areas = stats[1:, cv2.CC_STAT_AREA]
    keep_mask = areas >= min_area
    retained_count = int(np.sum(keep_mask))
    if retained_count == 0:
        return np.zeros_like(cleaned), 0

    # Vectorized lookup table avoids looping pixel-by-pixel over labels
    lut = np.zeros(num_labels, dtype=np.uint8)
    lut[1:][keep_mask] = 255
    filtered = lut[labels]

    return filtered, retained_count


def _absorb_enclosed_islands(
    target_mask: np.ndarray,
    other_mask: np.ndarray,
    max_island_area: int,
    surround_ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Reassign small patches of one mask that sit surrounded inside the other fruit mask."""
    if not np.any(other_mask) or not np.any(target_mask):
        return target_mask, other_mask

    target_out = target_mask.copy()
    other_out = other_mask.copy()

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        other_out, connectivity=8
    )
    if num_labels <= 1:
        return target_out, other_out

    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    img_h, img_w = other_out.shape[:2]

    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area > max_island_area:
            continue

        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        w = int(stats[idx, cv2.CC_STAT_WIDTH])
        h = int(stats[idx, cv2.CC_STAT_HEIGHT])
        x0, y0 = max(0, x - 10), max(0, y - 10)
        x1, y1 = min(img_w, x + w + 10), min(img_h, y + h + 10)

        comp_roi = (labels[y0:y1, x0:x1] == idx).astype(np.uint8) * 255
        ring_roi = cv2.subtract(cv2.dilate(comp_roi, ring_kernel), comp_roi)
        ring_pixels = int(np.count_nonzero(ring_roi))
        if ring_pixels == 0:
            continue

        target_roi = target_out[y0:y1, x0:x1]
        touch_fraction = float(np.count_nonzero(target_roi[ring_roi > 0])) / ring_pixels
        if touch_fraction >= surround_ratio:
            mask_roi = labels[y0:y1, x0:x1] == idx
            target_out[y0:y1, x0:x1][mask_roi] = 255
            other_out[y0:y1, x0:x1][mask_roi] = 0

    return target_out, other_out


def _fill_fruit_holes(
    mask: np.ndarray,
    hsv_image: np.ndarray,
    max_hole_area: int,
) -> np.ndarray:
    """Fill enclosed stem/highlight holes inside fruits without closing inter-fruit gaps."""
    if not np.any(mask):
        return mask

    out = mask.copy()
    inv = cv2.bitwise_not(out)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    img_h, img_w = out.shape[:2]
    tiny_hole_limit = min(400, max(100, max_hole_area // 6))

    for idx in range(1, num_labels):
        hx = int(stats[idx, cv2.CC_STAT_LEFT])
        hy = int(stats[idx, cv2.CC_STAT_TOP])
        hw = int(stats[idx, cv2.CC_STAT_WIDTH])
        hh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        ha = int(stats[idx, cv2.CC_STAT_AREA])

        # Skip exterior background regions touching image borders
        if hx == 0 or hy == 0 or (hx + hw) >= img_w or (hy + hh) >= img_h:
            continue
        if ha > max_hole_area:
            continue

        hole_roi = labels[hy : hy + hh, hx : hx + hw] == idx
        if ha <= tiny_hole_limit:
            out[hy : hy + hh, hx : hx + hw][hole_roi] = 255
            continue

        hsv_roi = hsv_image[hy : hy + hh, hx : hx + hw]
        med_s = float(np.median(hsv_roi[hole_roi, 1]))
        med_v = float(np.median(hsv_roi[hole_roi, 2]))
        # Fill chromatic blushes or dark stems, leaving neutral bright background gaps open
        if med_s >= 75.0 or med_v <= 130.0:
            out[hy : hy + hh, hx : hx + hw][hole_roi] = 255

    return out


def segment_fruits(
    hsv_image: np.ndarray, seg_cfg: dict[str, Any]
) -> SegmentationResult:
    """Run full color segmentation and morphological refinement for apples and oranges."""
    apple_cfg = seg_cfg.get("apple", {})
    orange_cfg = seg_cfg.get("orange", {})
    morph_cfg = seg_cfg.get("morphology", {})

    apple_raw = create_apple_mask(hsv_image, apple_cfg)
    orange_raw = create_orange_mask(hsv_image, orange_cfg)

    if seg_cfg.get("resolve_mask_overlap", True):
        apple_raw, orange_raw = resolve_mask_overlaps(
            apple_raw, orange_raw, hsv_image, orange_cfg
        )

    apple_clean, apple_components = apply_morphology(apple_raw, morph_cfg)
    orange_clean, orange_components = apply_morphology(orange_raw, morph_cfg)

    # Re-enforce disjointness after morphological closing
    if seg_cfg.get("resolve_mask_overlap", True):
        apple_clean, orange_clean = resolve_mask_overlaps(
            apple_clean, orange_clean, hsv_image, orange_cfg
        )

    img_area = hsv_image.shape[0] * hsv_image.shape[1]
    if seg_cfg.get("absorb_enclosed_islands", True):
        max_island = int(float(seg_cfg.get("max_island_area_ratio", 0.015)) * img_area)
        surround_ratio = float(seg_cfg.get("island_surround_ratio", 0.55))
        apple_clean, orange_clean = _absorb_enclosed_islands(
            apple_clean, orange_clean, max_island, surround_ratio
        )
        orange_clean, apple_clean = _absorb_enclosed_islands(
            orange_clean, apple_clean, max_island, surround_ratio
        )

    if seg_cfg.get("fill_fruit_holes", True):
        max_hole = int(float(seg_cfg.get("max_hole_area_ratio", 0.003)) * img_area)
        apple_clean = _fill_fruit_holes(apple_clean, hsv_image, max_hole)
        orange_clean = _fill_fruit_holes(orange_clean, hsv_image, max_hole)

    apple_components = max(0, cv2.connectedComponents(apple_clean)[0] - 1)
    orange_components = max(0, cv2.connectedComponents(orange_clean)[0] - 1)
    combined_mask = cv2.bitwise_or(apple_clean, orange_clean)

    return SegmentationResult(
        apple_mask_raw=apple_raw,
        orange_mask_raw=orange_raw,
        apple_mask=apple_clean,
        orange_mask=orange_clean,
        combined_mask=combined_mask,
        apple_components=apple_components,
        orange_components=orange_components,
    )
