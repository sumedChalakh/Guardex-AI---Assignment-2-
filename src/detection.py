"""Classical contour-based detection, optional watershed separation, classification, and scoring."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from src.segmentation import SegmentationResult, create_apple_mask, create_orange_mask


@dataclass
class Detection:
    """Single detected fruit candidate with geometry, class label, and heuristic score."""

    detection_id: int
    label: str  # "Apple", "Orange", or "Unknown"
    bbox: tuple[int, int, int, int]  # (x, y, w, h) in original image coordinates
    working_bbox: tuple[int, int, int, int]  # (x, y, w, h) in working image coordinates
    area: float  # area in working image pixels
    circularity: float
    aspect_ratio: float
    solidity: float
    apple_overlap: float
    orange_overlap: float
    mean_hsv: tuple[float, float, float]
    matching_score: float  # 0.0 to 100.0 heuristic score (non-ML)
    from_watershed: bool = False
    touching_unseparated: bool = False
    score_breakdown: dict[str, float] = field(default_factory=dict)


@dataclass
class DetectionResult:
    """Full output of the detection and classification stage."""

    detections: list[Detection]
    apple_count: int
    orange_count: int
    unknown_count: int
    total_count: int
    watershed_splits: int
    unseparated_warnings: list[str]
    rejected_candidates: int


def compute_contour_metrics(contour: np.ndarray) -> dict[str, float]:
    """Compute geometric descriptors for a single OpenCV contour."""
    area = float(cv2.contourArea(contour))
    x, y, w, h = cv2.boundingRect(contour)
    aspect_ratio = float(w) / float(h) if h > 0 else 0.0

    perimeter = float(cv2.arcLength(contour, True))
    circularity = (
        (4.0 * math.pi * area) / (perimeter * perimeter) if perimeter > 0.0 else 0.0
    )

    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    solidity = area / hull_area if hull_area > 0.0 else 0.0

    return {
        "area": area,
        "x": float(x),
        "y": float(y),
        "w": float(w),
        "h": float(h),
        "aspect_ratio": aspect_ratio,
        "perimeter": perimeter,
        "circularity": circularity,
        "solidity": solidity,
    }


def _passes_shape_filter(
    metrics: dict[str, float],
    min_area: float,
    max_area: float,
    det_cfg: dict[str, Any],
) -> bool:
    """Check whether contour geometry satisfies plausible fruit bounds."""
    area = metrics["area"]
    if area < min_area or area > max_area:
        return False

    if metrics["circularity"] < float(det_cfg.get("min_circularity", 0.42)):
        return False

    ar = metrics["aspect_ratio"]
    if ar < float(det_cfg.get("min_aspect_ratio", 0.55)) or ar > float(
        det_cfg.get("max_aspect_ratio", 1.85)
    ):
        return False

    if metrics["solidity"] < float(det_cfg.get("min_solidity", 0.72)):
        return False

    return True


def _should_attempt_watershed(
    metrics: dict[str, float],
    median_single_area: float | None,
    watershed_cfg: dict[str, Any],
) -> bool:
    """Decide whether a contour is likely a merged/touching cluster needing watershed."""
    if not watershed_cfg.get("enabled", True):
        return False

    min_sub = float(watershed_cfg.get("min_subregion_area", 350))
    if metrics["area"] < 2.0 * min_sub:
        return False

    solidity_thresh = float(watershed_cfg.get("trigger_solidity_below", 0.86))
    ar_low, ar_high = watershed_cfg.get("trigger_aspect_ratio_outside", [0.72, 1.38])
    area_mult = float(watershed_cfg.get("trigger_area_multiplier", 1.65))

    is_concave = metrics["solidity"] < solidity_thresh
    is_elongated = metrics["aspect_ratio"] < float(ar_low) or metrics["aspect_ratio"] > float(ar_high)
    is_oversized = (
        median_single_area is not None
        and metrics["area"] >= area_mult * median_single_area
    )

    return is_concave or is_elongated or is_oversized


def _select_distant_peaks(
    dist_map: np.ndarray,
    threshold_ratio: float,
    cfg_min_peak_dist: int,
    min_separation_ratio: float = 0.85,
) -> list[tuple[int, int]]:
    """Extract well-separated local maxima from a distance transform map."""
    max_val = float(dist_map.max())
    if max_val <= 0.0:
        return []

    # Scale minimum center distance relative to estimated fruit radius (max_val)
    effective_min_dist = max(
        10, int(round(max(cfg_min_peak_dist, min_separation_ratio * max_val)))
    )
    nms_size = max(7, min(51, int(round(0.45 * effective_min_dist))))
    if nms_size % 2 == 0:
        nms_size += 1

    dilated = cv2.dilate(
        dist_map, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (nms_size, nms_size))
    )
    peak_mask = (
        (dist_map == dilated) & (dist_map >= threshold_ratio * max_val)
    ).astype(np.uint8)

    num_labels, _, _, centroids = cv2.connectedComponentsWithStats(peak_mask)
    raw_peaks: list[tuple[float, int, int]] = []
    for label_idx in range(1, num_labels):
        cx, cy = int(round(centroids[label_idx][0])), int(round(centroids[label_idx][1]))
        cx = max(0, min(dist_map.shape[1] - 1, cx))
        cy = max(0, min(dist_map.shape[0] - 1, cy))
        raw_peaks.append((float(dist_map[cy, cx]), cx, cy))

    # Greedy suppression by peak height so close maxima collapse into one seed
    raw_peaks.sort(key=lambda item: item[0], reverse=True)
    selected: list[tuple[int, int]] = []
    min_dist_sq = effective_min_dist * effective_min_dist
    for _, px, py in raw_peaks:
        if all((px - sx) ** 2 + (py - sy) ** 2 >= min_dist_sq for sx, sy in selected):
            selected.append((px, py))

    return selected


def _try_watershed_split(
    contour: np.ndarray,
    class_mask: np.ndarray,
    working_bgr: np.ndarray,
    watershed_cfg: dict[str, Any],
) -> tuple[list[np.ndarray] | None, bool]:
    """Attempt classical distance-transform + watershed separation on a merged blob.

    Preserves interior background gaps inside the ROI mask and partitions along
    narrow touch waists using distance-transform peaks and cv2.watershed.

    Returns:
        (list_of_subcontours, split_succeeded). Returns (None, False) if the
        region cannot be reliably split into at least two valid sub-regions.
    """
    img_h, img_w = working_bgr.shape[:2]
    x, y, w, h = cv2.boundingRect(contour)
    pad = 12
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(img_w, x + w + pad)
    y1 = min(img_h, y + h + pad)

    outer_roi = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    shifted_contour = contour - np.array([[[x0, y0]]], dtype=contour.dtype)
    cv2.drawContours(outer_roi, [shifted_contour], -1, 255, thickness=cv2.FILLED)

    # Intersect with original binary mask so inter-fruit background gaps remain 0
    roi_mask = cv2.bitwise_and(class_mask[y0:y1, x0:x1], outer_roi)

    dist = cv2.distanceTransform(roi_mask, cv2.DIST_L2, 5)
    peaks = _select_distant_peaks(
        dist,
        threshold_ratio=float(watershed_cfg.get("distance_threshold_ratio", 0.45)),
        cfg_min_peak_dist=int(watershed_cfg.get("min_peak_distance", 25)),
        min_separation_ratio=float(watershed_cfg.get("min_peak_separation_ratio", 0.85)),
    )
    if len(peaks) < 2:
        return None, False

    markers = np.zeros(roi_mask.shape, dtype=np.int32)
    markers[roi_mask == 0] = 1  # Background outside the mask

    seed_radius = max(3, int(round(0.15 * float(dist.max()))))
    for idx, (px, py) in enumerate(peaks):
        seed_layer = np.zeros_like(roi_mask)
        cv2.circle(seed_layer, (px, py), seed_radius, 255, thickness=-1)
        seed_layer = cv2.bitwise_and(seed_layer, roi_mask)
        if np.any(seed_layer):
            markers[seed_layer > 0] = idx + 2

    # Build a mask-bounded gradient barrier so glossy highlights/blushes do not
    # trap watershed inside a single fruit, while background stays strictly outside
    ws_surface = np.where(roi_mask > 0, 128, 0).astype(np.uint8)
    ws_bgr = cv2.cvtColor(ws_surface, cv2.COLOR_GRAY2BGR)
    ws_markers = cv2.watershed(ws_bgr, markers)

    min_sub_area = float(watershed_cfg.get("min_subregion_area", 350))
    sub_contours: list[np.ndarray] = []
    for idx in range(len(peaks)):
        label_id = idx + 2
        region_mask = np.where(
            (ws_markers == label_id) & (roi_mask > 0), 255, 0
        ).astype(np.uint8)
        found, _ = cv2.findContours(
            region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not found:
            continue
        largest = max(found, key=cv2.contourArea)
        sub_metrics = compute_contour_metrics(largest)
        if sub_metrics["area"] >= min_sub_area and sub_metrics["solidity"] >= 0.65:
            restored = largest + np.array([[[x0, y0]]], dtype=largest.dtype)
            sub_contours.append(restored)

    if len(sub_contours) < 2:
        return None, False

    return sub_contours, True


def _compute_region_hue_fractions(
    hsv_roi: np.ndarray,
    region_mask_roi: np.ndarray,
    seg_cfg: dict[str, Any],
) -> tuple[float, float]:
    """Measure fraction of pixels inside the region matching apple vs orange hue intervals."""
    pixel_count = int(np.count_nonzero(region_mask_roi))
    if pixel_count == 0:
        return 0.0, 0.0

    apple_cfg = seg_cfg.get("apple", {})
    orange_cfg = seg_cfg.get("orange", {})

    apple_raw = create_apple_mask(hsv_roi, apple_cfg)
    orange_raw = create_orange_mask(hsv_roi, orange_cfg)

    apple_hits = int(np.count_nonzero((apple_raw > 0) & (region_mask_roi > 0)))
    orange_hits = int(np.count_nonzero((orange_raw > 0) & (region_mask_roi > 0)))
    return apple_hits / float(pixel_count), orange_hits / float(pixel_count)


def _classify_and_score(
    contour: np.ndarray,
    metrics: dict[str, float],
    hsv_image: np.ndarray,
    seg_result: SegmentationResult,
    seg_cfg: dict[str, Any],
    cls_cfg: dict[str, Any],
) -> tuple[str, float, float, float, tuple[float, float, float], dict[str, float]]:
    """Classify a candidate region using mask overlap + region HSV stats and compute heuristic score."""
    x = int(metrics["x"])
    y = int(metrics["y"])
    w = int(metrics["w"])
    h = int(metrics["h"])

    roi_mask = np.zeros((h, w), dtype=np.uint8)
    shifted = contour - np.array([[[x, y]]], dtype=contour.dtype)
    cv2.drawContours(roi_mask, [shifted], -1, 255, thickness=cv2.FILLED)

    pixel_count = int(np.count_nonzero(roi_mask))
    if pixel_count == 0:
        return "Unknown", 0.0, 0.0, 0.0, (0.0, 0.0, 0.0), {}

    apple_roi = seg_result.apple_mask[y : y + h, x : x + w]
    orange_roi = seg_result.orange_mask[y : y + h, x : x + w]
    hsv_roi = hsv_image[y : y + h, x : x + w]

    apple_overlap = float(np.count_nonzero((apple_roi > 0) & (roi_mask > 0))) / pixel_count
    orange_overlap = float(np.count_nonzero((orange_roi > 0) & (roi_mask > 0))) / pixel_count

    apple_hue_frac, orange_hue_frac = _compute_region_hue_fractions(
        hsv_roi, roi_mask, seg_cfg
    )

    mean_vals = cv2.mean(hsv_roi, mask=roi_mask)
    mean_hsv = (
        round(float(mean_vals[0]), 1),
        round(float(mean_vals[1]), 1),
        round(float(mean_vals[2]), 1),
    )

    # Combine cleaned-mask overlap and raw-HSV hue fraction inside the contour
    apple_evidence = 0.70 * apple_overlap + 0.30 * apple_hue_frac
    orange_evidence = 0.70 * orange_overlap + 0.30 * orange_hue_frac

    min_overlap = float(cls_cfg.get("min_mask_overlap", 0.35))
    margin = float(cls_cfg.get("ambiguity_margin", 0.12))

    best_evidence = max(apple_evidence, orange_evidence)
    second_evidence = min(apple_evidence, orange_evidence)
    evidence_gap = best_evidence - second_evidence

    if best_evidence < min_overlap or evidence_gap < margin:
        label = "Unknown"
        dominant_overlap = max(apple_overlap, orange_overlap)
    elif apple_evidence >= orange_evidence:
        label = "Apple"
        dominant_overlap = apple_overlap
    else:
        label = "Orange"
        dominant_overlap = orange_overlap

    # Transparent heuristic matching score (0 - 100%)
    weights = cls_cfg.get("score_weights", {})
    w_color = float(weights.get("color_overlap", 0.45))
    w_circ = float(weights.get("circularity", 0.25))
    w_solid = float(weights.get("solidity", 0.15))
    w_sep = float(weights.get("color_separation", 0.15))

    weight_sum = max(1e-6, w_color + w_circ + w_solid + w_sep)

    s_color = min(1.0, max(0.0, dominant_overlap))
    s_circ = min(1.0, max(0.0, metrics["circularity"] / 0.85))
    s_solid = min(1.0, max(0.0, metrics["solidity"] / 0.95))
    s_sep = min(1.0, max(0.0, evidence_gap / 0.65))

    raw_score = (
        w_color * s_color + w_circ * s_circ + w_solid * s_solid + w_sep * s_sep
    ) / weight_sum
    matching_score = round(min(100.0, max(0.0, raw_score * 100.0)), 1)

    breakdown = {
        "color_overlap": round(s_color * 100.0, 1),
        "circularity": round(s_circ * 100.0, 1),
        "solidity": round(s_solid * 100.0, 1),
        "color_separation": round(s_sep * 100.0, 1),
    }

    return (
        label,
        matching_score,
        round(apple_overlap, 3),
        round(orange_overlap, 3),
        mean_hsv,
        breakdown,
    )


def _bbox_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """Compute Intersection-over-Union between two (x, y, w, h) bounding boxes."""
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    inter = float((ix2 - ix1) * (iy2 - iy1))
    union = float(aw * ah + bw * bh - inter)
    return inter / union if union > 0.0 else 0.0


def _scale_bbox_to_original(
    bbox: tuple[int, int, int, int],
    scale: float,
    original_shape: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Project a working-image bounding box back onto original image dimensions."""
    x, y, w, h = bbox
    orig_h, orig_w = original_shape
    if scale <= 0.0 or math.isclose(scale, 1.0):
        return (
            max(0, min(orig_w - 1, x)),
            max(0, min(orig_h - 1, y)),
            max(1, min(orig_w - x, w)),
            max(1, min(orig_h - y, h)),
        )

    ox = max(0, min(orig_w - 1, int(round(x / scale))))
    oy = max(0, min(orig_h - 1, int(round(y / scale))))
    ow = max(1, min(orig_w - ox, int(round(w / scale))))
    oh = max(1, min(orig_h - oy, int(round(h / scale))))
    return (ox, oy, ow, oh)


def detect_objects(
    working_bgr: np.ndarray,
    hsv_image: np.ndarray,
    seg_result: SegmentationResult,
    config: dict[str, Any],
    scale: float = 1.0,
    original_shape: tuple[int, int] | None = None,
) -> DetectionResult:
    """Detect, optionally separate via watershed, classify, and score fruits."""
    det_cfg = config.get("detection", {})
    ws_cfg = config.get("watershed", {})
    seg_cfg = config.get("segmentation", {})
    cls_cfg = config.get("classification", {})

    work_h, work_w = working_bgr.shape[:2]
    orig_shape = original_shape if original_shape is not None else (work_h, work_w)
    img_area = float(work_h * work_w)

    min_area = max(
        float(det_cfg.get("min_area", 400)),
        float(det_cfg.get("min_area_ratio", 0.002)) * img_area,
    )
    max_area = float(det_cfg.get("max_area_ratio", 0.45)) * img_area
    iou_thresh = float(det_cfg.get("cross_class_iou_threshold", 0.45))

    raw_candidates: list[tuple[np.ndarray, bool, bool]] = []
    warnings: list[str] = []
    watershed_splits = 0
    rejected_candidates = 0

    for mask_name, mask in (
        ("apple_mask", seg_result.apple_mask),
        ("orange_mask", seg_result.orange_mask),
    ):
        if not np.any(mask):
            continue

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            continue

        all_metrics = [compute_contour_metrics(c) for c in contours]
        # Estimate single-fruit area from compact contours in this mask
        ar_low, ar_high = ws_cfg.get("trigger_aspect_ratio_outside", [0.72, 1.38])
        sol_thresh = float(ws_cfg.get("trigger_solidity_below", 0.86))
        single_areas = [
            m["area"]
            for m in all_metrics
            if min_area <= m["area"] <= max_area
            and m["solidity"] >= sol_thresh
            and float(ar_low) <= m["aspect_ratio"] <= float(ar_high)
        ]
        median_single_area = (
            float(np.median(single_areas)) if len(single_areas) >= 2 else None
        )

        for contour, metrics in zip(contours, all_metrics):
            if metrics["area"] < min_area:
                rejected_candidates += 1
                continue

            if _should_attempt_watershed(metrics, median_single_area, ws_cfg):
                split_parts, succeeded = _try_watershed_split(
                    contour, mask, working_bgr, ws_cfg
                )
                if succeeded and split_parts is not None:
                    watershed_splits += 1
                    for part in split_parts:
                        raw_candidates.append((part, True, False))
                    continue
                elif metrics["area"] <= max_area:
                    warnings.append(
                        f"Potentially touching region in {mask_name} "
                        f"(area={int(metrics['area'])}, solidity={metrics['solidity']:.2f}) "
                        f"could not be reliably split by watershed; kept as single region."
                    )
                    raw_candidates.append((contour, False, True))
                    continue
                else:
                    rejected_candidates += 1
                    continue

            if metrics["area"] > max_area:
                rejected_candidates += 1
                continue

            raw_candidates.append((contour, False, False))

    scored_detections: list[Detection] = []
    for contour, from_ws, unsep in raw_candidates:
        metrics = compute_contour_metrics(contour)
        if not _passes_shape_filter(metrics, min_area, max_area, det_cfg):
            rejected_candidates += 1
            continue

        (
            label,
            score,
            apple_ov,
            orange_ov,
            mean_hsv,
            breakdown,
        ) = _classify_and_score(
            contour, metrics, hsv_image, seg_result, seg_cfg, cls_cfg
        )

        work_bbox = (
            int(metrics["x"]),
            int(metrics["y"]),
            int(metrics["w"]),
            int(metrics["h"]),
        )
        orig_bbox = _scale_bbox_to_original(work_bbox, scale, orig_shape)

        scored_detections.append(
            Detection(
                detection_id=0,
                label=label,
                bbox=orig_bbox,
                working_bbox=work_bbox,
                area=round(metrics["area"], 1),
                circularity=round(metrics["circularity"], 3),
                aspect_ratio=round(metrics["aspect_ratio"], 3),
                solidity=round(metrics["solidity"], 3),
                apple_overlap=apple_ov,
                orange_overlap=orange_ov,
                mean_hsv=mean_hsv,
                matching_score=score,
                from_watershed=from_ws,
                touching_unseparated=unsep,
                score_breakdown=breakdown,
            )
        )

    # Deduplicate overlapping detections across masks (highest score wins)
    scored_detections.sort(
        key=lambda d: (d.label != "Unknown", d.matching_score, d.area),
        reverse=True,
    )
    kept: list[Detection] = []
    for det in scored_detections:
        if any(_bbox_iou(det.working_bbox, prev.working_bbox) > iou_thresh for prev in kept):
            continue
        kept.append(det)

    # Order detections predictably (top-to-bottom row bands, then left-to-right)
    kept.sort(key=lambda d: (d.bbox[1] // 60, d.bbox[0]))
    for idx, det in enumerate(kept, start=1):
        det.detection_id = idx

    apple_count = sum(1 for d in kept if d.label == "Apple")
    orange_count = sum(1 for d in kept if d.label == "Orange")
    unknown_count = sum(1 for d in kept if d.label == "Unknown")

    return DetectionResult(
        detections=kept,
        apple_count=apple_count,
        orange_count=orange_count,
        unknown_count=unknown_count,
        total_count=len(kept),
        watershed_splits=watershed_splits,
        unseparated_warnings=warnings,
        rejected_candidates=rejected_candidates,
    )
