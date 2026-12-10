"""Output visualization for annotated detections and segmentation diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.detection import DetectionResult
from src.segmentation import SegmentationResult


@dataclass
class SavedOutputs:
    """File paths produced by save_visualization_outputs."""

    annotated_path: Path
    apple_mask_path: Path
    orange_mask_path: Path
    diagnostic_path: Path


def draw_annotated_image(
    original_image: np.ndarray,
    detection_result: DetectionResult,
    vis_cfg: dict[str, Any],
) -> np.ndarray:
    """Render bounding boxes, labels, heuristic scores, and count banner onto a copy of the original image."""
    canvas = original_image.copy()
    img_h, img_w = canvas.shape[:2]

    # Adapt stroke and font sizes proportionally for high-res smartphone photos vs small images
    dim_scale = max(0.75, min(2.8, max(img_h, img_w) / 1000.0))
    base_font_scale = float(vis_cfg.get("font_scale", 0.6)) * dim_scale
    box_thickness = max(2, int(round(int(vis_cfg.get("box_thickness", 2)) * dim_scale)))
    text_thickness = max(1, int(round(1.6 * dim_scale)))

    color_map = vis_cfg.get(
        "colors",
        {
            "Apple": [40, 40, 230],
            "Orange": [0, 140, 255],
            "Unknown": [170, 170, 170],
        },
    )

    show_banner = bool(vis_cfg.get("show_banner", True))

    # First pass: draw all bounding boxes cleanly
    for det in detection_result.detections:
        x, y, w, h = det.bbox
        color = tuple(int(c) for c in color_map.get(det.label, [170, 170, 170]))
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, box_thickness)

    # Second pass: draw label tags cleanly above (or inside top if at top edge)
    for det in detection_result.detections:
        x, y, w, h = det.bbox
        color = tuple(int(c) for c in color_map.get(det.label, [170, 170, 170]))
        label_text = f"#{det.detection_id} {det.label} ({det.matching_score:.0f}%)"
        (tw, th), baseline = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, base_font_scale, text_thickness
        )

        pad_x = max(5, int(5 * dim_scale))
        pad_y = max(3, int(3 * dim_scale))
        tag_h = th + baseline + 2 * pad_y
        box_top = y - tag_h

        if box_top < 0:
            bg_y1 = y
            bg_y2 = min(img_h, y + tag_h)
            text_y = y + th + pad_y
        else:
            bg_y1 = box_top
            bg_y2 = y
            text_y = y - baseline - pad_y

        bg_x2 = min(img_w, x + tw + 2 * pad_x)
        cv2.rectangle(canvas, (x, bg_y1), (bg_x2, bg_y2), color, thickness=-1)
        cv2.putText(
            canvas,
            label_text,
            (x + pad_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            base_font_scale,
            (255, 255, 255),
            text_thickness,
            cv2.LINE_AA,
        )

    if show_banner:
        banner_scale = base_font_scale * 1.05
        sub_scale = base_font_scale * 0.78
        line1 = (
            f"Apples: {detection_result.apple_count}  |  "
            f"Oranges: {detection_result.orange_count}  |  "
            f"Unknown: {detection_result.unknown_count}  |  "
            f"Total: {detection_result.total_count}"
        )
        if detection_result.total_count == 0:
            line2 = "No fruits detected | Classical CV (HSV + Contours)"
        else:
            line2 = "Score = Heuristic Match % (Classical CV, non-ML)"

        (_, h1), b1 = cv2.getTextSize(
            line1, cv2.FONT_HERSHEY_SIMPLEX, banner_scale, text_thickness
        )
        (_, h2), b2 = cv2.getTextSize(
            line2, cv2.FONT_HERSHEY_SIMPLEX, sub_scale, max(1, text_thickness - 1)
        )
        pad = max(10, int(10 * dim_scale))
        banner_h = h1 + b1 + h2 + b2 + 3 * pad
        header = np.full((banner_h, img_w, 3), (24, 24, 24), dtype=np.uint8)

        cv2.putText(
            header,
            line1,
            (pad, pad + h1),
            cv2.FONT_HERSHEY_SIMPLEX,
            banner_scale,
            (255, 255, 255),
            text_thickness,
            cv2.LINE_AA,
        )
        cv2.putText(
            header,
            line2,
            (pad, 2 * pad + h1 + b1 + h2),
            cv2.FONT_HERSHEY_SIMPLEX,
            sub_scale,
            (200, 225, 255),
            max(1, text_thickness - 1),
            cv2.LINE_AA,
        )
        canvas = np.vstack([header, canvas])

    return canvas


def create_diagnostic_grid(
    working_bgr: np.ndarray,
    seg_result: SegmentationResult,
    detection_result: DetectionResult,
    vis_cfg: dict[str, Any],
) -> np.ndarray:
    """Build a 2x2 diagnostic image: input, apple mask, orange mask, and overlay."""
    h, w = working_bgr.shape[:2]

    def _label_tile(tile: np.ndarray, title: str) -> np.ndarray:
        out = tile.copy()
        cv2.rectangle(out, (0, 0), (min(w, 340), 32), (25, 25, 25), -1)
        cv2.putText(
            out,
            title,
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return out

    # Colorized masks for clear inspection
    apple_vis = np.zeros_like(working_bgr)
    apple_vis[seg_result.apple_mask > 0] = (50, 50, 235)

    orange_vis = np.zeros_like(working_bgr)
    orange_vis[seg_result.orange_mask > 0] = (0, 150, 255)

    combined_overlay = working_bgr.copy()
    mask_tint = np.zeros_like(working_bgr)
    mask_tint[seg_result.apple_mask > 0] = (40, 40, 230)
    mask_tint[seg_result.orange_mask > 0] = (0, 140, 255)
    has_mask = seg_result.combined_mask > 0
    combined_overlay[has_mask] = cv2.addWeighted(
        working_bgr, 0.55, mask_tint, 0.45, 0.0
    )[has_mask]

    color_map = vis_cfg.get(
        "colors",
        {"Apple": [40, 40, 230], "Orange": [0, 140, 255], "Unknown": [170, 170, 170]},
    )
    for det in detection_result.detections:
        wx, wy, ww, wh = det.working_bbox
        color = tuple(int(c) for c in color_map.get(det.label, [170, 170, 170]))
        cv2.rectangle(combined_overlay, (wx, wy), (wx + ww, wy + wh), color, 2)
        cv2.putText(
            combined_overlay,
            f"#{det.detection_id} {det.label}",
            (wx, max(18, wy - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    tile_tl = _label_tile(working_bgr, "1. Working Input")
    tile_tr = _label_tile(apple_vis, f"2. Apple Mask ({seg_result.apple_components} comp)")
    tile_bl = _label_tile(orange_vis, f"3. Orange Mask ({seg_result.orange_components} comp)")
    tile_br = _label_tile(
        combined_overlay, f"4. Combined + Detections ({detection_result.total_count})"
    )

    top_row = np.hstack([tile_tl, tile_tr])
    bot_row = np.hstack([tile_bl, tile_br])
    grid = np.vstack([top_row, bot_row])

    # Keep diagnostic grid compact on disk
    max_grid_dim = 1600
    gh, gw = grid.shape[:2]
    if max(gh, gw) > max_grid_dim:
        s = max_grid_dim / float(max(gh, gw))
        grid = cv2.resize(
            grid, (int(round(gw * s)), int(round(gh * s))), interpolation=cv2.INTER_AREA
        )
    return grid


def save_visualization_outputs(
    output_path: str | Path,
    original_image: np.ndarray,
    working_bgr: np.ndarray,
    seg_result: SegmentationResult,
    detection_result: DetectionResult,
    vis_cfg: dict[str, Any],
) -> SavedOutputs:
    """Write annotated image, masks, and combined diagnostic image to output directory."""
    out_path = Path(output_path)
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = out_path.stem
    apple_mask_path = out_dir / f"{stem}_apple_mask.png"
    orange_mask_path = out_dir / f"{stem}_orange_mask.png"
    diagnostic_path = out_dir / f"{stem}_diagnostic.png"

    annotated = draw_annotated_image(original_image, detection_result, vis_cfg)
    diagnostic = create_diagnostic_grid(working_bgr, seg_result, detection_result, vis_cfg)

    if not cv2.imwrite(str(out_path), annotated):
        raise IOError(f"Failed to write annotated image to {out_path}")
    if not cv2.imwrite(str(apple_mask_path), seg_result.apple_mask):
        raise IOError(f"Failed to write apple mask to {apple_mask_path}")
    if not cv2.imwrite(str(orange_mask_path), seg_result.orange_mask):
        raise IOError(f"Failed to write orange mask to {orange_mask_path}")
    if not cv2.imwrite(str(diagnostic_path), diagnostic):
        raise IOError(f"Failed to write diagnostic image to {diagnostic_path}")

    return SavedOutputs(
        annotated_path=out_path,
        apple_mask_path=apple_mask_path,
        orange_mask_path=orange_mask_path,
        diagnostic_path=diagnostic_path,
    )
