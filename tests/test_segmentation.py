"""Unit tests for image loading, preprocessing, HSV segmentation, and morphology."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.detect_fruits import load_config
from src.preprocessing import load_image, preprocess_image
from src.segmentation import (
    apply_morphology,
    create_apple_mask,
    create_orange_mask,
    segment_fruits,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = load_config(PROJECT_ROOT / "config" / "settings.yaml")


def _make_blank_bgr(width: int = 400, height: int = 300, color=(235, 235, 235)) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = color
    return img


def test_image_loading_valid_jpg_and_png(tmp_path: Path) -> None:
    sample = _make_blank_bgr(120, 90, color=(20, 120, 220))
    jpg_path = tmp_path / "sample.jpg"
    png_path = tmp_path / "sample.png"
    assert cv2.imwrite(str(jpg_path), sample)
    assert cv2.imwrite(str(png_path), sample)

    loaded_jpg = load_image(jpg_path)
    loaded_png = load_image(png_path)
    assert loaded_jpg.shape == (90, 120, 3)
    assert loaded_png.shape == (90, 120, 3)


def test_invalid_image_path_and_format(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.jpg"
    with pytest.raises(FileNotFoundError):
        load_image(missing)

    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("not an image", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported image format"):
        load_image(bad_ext)

    corrupt_jpg = tmp_path / "corrupt.jpg"
    corrupt_jpg.write_bytes(b"not-a-valid-jpeg")
    with pytest.raises(ValueError, match="Failed to decode"):
        load_image(corrupt_jpg)


def test_red_hsv_mask_generation_wrap_around() -> None:
    # Construct HSV patches: low red (H=3), high red (H=174), and neutral white (S=0)
    hsv = np.zeros((100, 300, 3), dtype=np.uint8)
    hsv[:, 0:100] = (3, 210, 200)     # red_low
    hsv[:, 100:200] = (174, 210, 200) # red_high
    hsv[:, 200:300] = (0, 0, 240)     # white background

    apple_cfg = DEFAULT_CONFIG["segmentation"]["apple"]
    mask = create_apple_mask(hsv, apple_cfg)

    assert np.all(mask[:, 10:90] == 255)
    assert np.all(mask[:, 110:190] == 255)
    assert np.all(mask[:, 210:290] == 0)


def test_orange_hsv_mask_generation() -> None:
    hsv = np.zeros((100, 200, 3), dtype=np.uint8)
    hsv[:, 0:100] = (16, 220, 230)    # orange hue
    hsv[:, 100:200] = (110, 200, 200) # blue background

    orange_cfg = DEFAULT_CONFIG["segmentation"]["orange"]
    mask = create_orange_mask(hsv, orange_cfg)

    assert np.all(mask[:, 10:90] == 255)
    assert np.all(mask[:, 110:190] == 0)


def test_morphological_noise_removal() -> None:
    mask = np.zeros((240, 240), dtype=np.uint8)
    # Draw one large valid fruit blob (radius 40 -> area ~5026) with a tiny pin-hole
    cv2.circle(mask, (120, 120), 40, 255, thickness=-1)
    cv2.circle(mask, (120, 120), 2, 0, thickness=-1)
    # Add small salt noise speckles (2x2 and 3x3)
    mask[10:13, 10:13] = 255
    mask[200:202, 200:202] = 255

    cleaned, comp_count = apply_morphology(mask, DEFAULT_CONFIG["segmentation"]["morphology"])
    assert comp_count == 1
    assert np.all(cleaned[10:15, 10:15] == 0)
    assert np.all(cleaned[200:205, 200:205] == 0)
    # Center pinhole should be closed
    assert cleaned[120, 120] == 255


def test_apple_and_orange_masks_remain_disjoint() -> None:
    img = _make_blank_bgr(400, 250)
    # Red apple circle (BGR: 30, 30, 215) and orange circle (BGR: 0, 145, 255)
    cv2.circle(img, (110, 125), 55, (30, 30, 215), thickness=-1)
    cv2.circle(img, (290, 125), 55, (0, 145, 255), thickness=-1)

    pre = preprocess_image(img, DEFAULT_CONFIG["preprocessing"])
    seg = segment_fruits(pre.hsv_image, DEFAULT_CONFIG["segmentation"])

    overlap = cv2.bitwise_and(seg.apple_mask, seg.orange_mask)
    assert np.count_nonzero(overlap) == 0
    assert seg.apple_components == 1
    assert seg.orange_components == 1
