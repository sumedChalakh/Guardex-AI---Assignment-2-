"""Unit tests for contour detection, shape filtering, classification, watershed, and output generation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.detect_fruits import load_config, run_pipeline
from src.detection import _classify_and_score, compute_contour_metrics, detect_objects
from src.preprocessing import preprocess_image
from src.segmentation import segment_fruits

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = load_config(PROJECT_ROOT / "config" / "settings.yaml")


def _make_canvas(width: int = 640, height: int = 480, bg=(240, 240, 240)) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = bg
    return img


def test_contour_extraction_and_bounding_boxes() -> None:
    img = _make_canvas(640, 480)
    # 2 red apples, 1 green apple, 2 oranges (BGR values)
    cv2.circle(img, (120, 140), 45, (25, 25, 215), -1)   # Red apple
    cv2.circle(img, (260, 140), 45, (45, 190, 65), -1)   # Green apple
    cv2.circle(img, (420, 140), 45, (0, 140, 255), -1)   # Orange
    cv2.circle(img, (540, 320), 45, (0, 150, 255), -1)   # Orange

    pre = preprocess_image(img, DEFAULT_CONFIG["preprocessing"])
    seg = segment_fruits(pre.hsv_image, DEFAULT_CONFIG["segmentation"])
    det = detect_objects(
        pre.working_bgr,
        pre.hsv_image,
        seg,
        DEFAULT_CONFIG,
        scale=pre.scale,
        original_shape=pre.original_shape,
    )

    assert det.apple_count == 2
    assert det.orange_count == 2
    assert det.unknown_count == 0
    assert det.total_count == 4
    for item in det.detections:
        x, y, w, h = item.bbox
        assert w > 60 and h > 60
        assert 0.0 <= item.matching_score <= 100.0


def test_shape_filtering_rejects_elongated_strips_and_noise() -> None:
    img = _make_canvas(600, 400)
    # Valid red apple
    cv2.circle(img, (150, 200), 48, (25, 25, 220), -1)
    # Implausible long thin red strip (aspect ratio > 8)
    cv2.rectangle(img, (260, 190), (560, 212), (25, 25, 220), -1)
    # Tiny red dot (noise)
    cv2.circle(img, (50, 50), 5, (25, 25, 220), -1)

    pre = preprocess_image(img, DEFAULT_CONFIG["preprocessing"])
    seg = segment_fruits(pre.hsv_image, DEFAULT_CONFIG["segmentation"])
    det = detect_objects(
        pre.working_bgr,
        pre.hsv_image,
        seg,
        DEFAULT_CONFIG,
        scale=pre.scale,
        original_shape=pre.original_shape,
    )

    assert det.apple_count == 1
    assert det.total_count == 1


def test_classification_marks_ambiguous_region_as_unknown() -> None:
    img = _make_canvas(300, 300)
    # Draw a circle that is half red-apple and half orange so class evidence is tied/ambiguous
    cv2.ellipse(img, (150, 150), (55, 55), 0, 90, 270, (25, 25, 220), -1)
    cv2.ellipse(img, (150, 150), (55, 55), 0, -90, 90, (0, 145, 255), -1)

    pre = preprocess_image(img, DEFAULT_CONFIG["preprocessing"])
    seg = segment_fruits(pre.hsv_image, DEFAULT_CONFIG["segmentation"])

    # Evaluate the combined full circle contour directly with _classify_and_score
    full_circle = np.zeros((300, 300), dtype=np.uint8)
    cv2.circle(full_circle, (150, 150), 55, 255, -1)
    contours, _ = cv2.findContours(full_circle, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    metrics = compute_contour_metrics(contours[0])

    label, score, apple_ov, orange_ov, _, _ = _classify_and_score(
        contours[0],
        metrics,
        pre.hsv_image,
        seg,
        DEFAULT_CONFIG["segmentation"],
        DEFAULT_CONFIG["classification"],
    )

    assert label == "Unknown"
    assert abs(apple_ov - orange_ov) < 0.25
    assert 0.0 <= score <= 100.0


def test_watershed_separates_touching_oranges_without_splitting_single_fruit() -> None:
    img = _make_canvas(600, 400)
    # Two touching oranges (centers 82 px apart, radius 50 -> overlap waist)
    cv2.circle(img, (160, 200), 50, (0, 140, 255), -1)
    cv2.circle(img, (242, 200), 50, (0, 140, 255), -1)
    # One isolated orange (should NOT be split)
    cv2.circle(img, (470, 200), 50, (0, 140, 255), -1)

    pre = preprocess_image(img, DEFAULT_CONFIG["preprocessing"])
    seg = segment_fruits(pre.hsv_image, DEFAULT_CONFIG["segmentation"])
    det = detect_objects(
        pre.working_bgr,
        pre.hsv_image,
        seg,
        DEFAULT_CONFIG,
        scale=pre.scale,
        original_shape=pre.original_shape,
    )

    assert det.watershed_splits >= 1
    assert det.orange_count == 3
    assert det.total_count == 3


def test_empty_image_returns_zero_detections() -> None:
    blank = _make_canvas(500, 400, bg=(245, 245, 245))
    pre = preprocess_image(blank, DEFAULT_CONFIG["preprocessing"])
    seg = segment_fruits(pre.hsv_image, DEFAULT_CONFIG["segmentation"])
    det = detect_objects(
        pre.working_bgr,
        pre.hsv_image,
        seg,
        DEFAULT_CONFIG,
        scale=pre.scale,
        original_shape=pre.original_shape,
    )

    assert det.apple_count == 0
    assert det.orange_count == 0
    assert det.unknown_count == 0
    assert det.total_count == 0


def test_end_to_end_pipeline_generates_all_output_images(tmp_path: Path) -> None:
    img = _make_canvas(640, 480)
    cv2.circle(img, (160, 240), 50, (25, 25, 215), -1)  # Apple
    cv2.circle(img, (440, 240), 50, (0, 145, 255), -1)  # Orange

    in_file = tmp_path / "synthetic_test.jpg"
    out_file = tmp_path / "out" / "detected_synthetic.jpg"
    assert cv2.imwrite(str(in_file), img)
    original_bytes = in_file.read_bytes()

    result = run_pipeline(
        input_path=in_file,
        output_path=out_file,
        config_path=PROJECT_ROOT / "config" / "settings.yaml",
    )

    assert result.detection.apple_count == 1
    assert result.detection.orange_count == 1
    assert result.detection.total_count == 2
    assert result.processing_time_ms > 0.0

    # Verify all four output artifacts exist and are readable images
    for path in (
        result.outputs.annotated_path,
        result.outputs.apple_mask_path,
        result.outputs.orange_mask_path,
        result.outputs.diagnostic_path,
    ):
        assert path.exists()
        loaded = cv2.imread(str(path))
        assert loaded is not None and loaded.size > 0

    # Input image must remain untouched
    assert in_file.read_bytes() == original_bytes
