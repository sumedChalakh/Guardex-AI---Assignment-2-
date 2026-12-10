"""CLI entrypoint and end-to-end classical CV fruit detection pipeline."""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from src.detection import DetectionResult, detect_objects
from src.preprocessing import PreprocessedData, load_image, preprocess_image
from src.segmentation import SegmentationResult, segment_fruits
from src.visualization import SavedOutputs, save_visualization_outputs


@dataclass
class PipelineResult:
    """Complete result returned by run_pipeline."""

    input_path: Path
    preprocessed: PreprocessedData
    segmentation: SegmentationResult
    detection: DetectionResult
    outputs: SavedOutputs
    processing_time_ms: float


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML configuration file."""
    path = Path(config_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML configuration structure in {path}")
    return data


def run_pipeline(
    input_path: str | Path,
    output_path: str | Path | None = None,
    config_path: str | Path = "config/settings.yaml",
) -> PipelineResult:
    """Execute the full classical CV pipeline on a single input image."""
    in_path = Path(input_path)
    out_path = (
        Path(output_path)
        if output_path is not None
        else Path("output") / f"detected_{in_path.stem}.jpg"
    )

    if in_path.resolve() == out_path.resolve():
        raise ValueError(
            "Output path cannot match input path; original input image must not be overwritten."
        )

    config = load_config(config_path)
    original_image = load_image(in_path)

    start_time = time.perf_counter()
    preprocessed = preprocess_image(original_image, config.get("preprocessing", {}))
    segmentation = segment_fruits(
        preprocessed.hsv_image, config.get("segmentation", {})
    )
    detection = detect_objects(
        working_bgr=preprocessed.working_bgr,
        hsv_image=preprocessed.hsv_image,
        seg_result=segmentation,
        config=config,
        scale=preprocessed.scale,
        original_shape=preprocessed.original_shape,
    )
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    outputs = save_visualization_outputs(
        output_path=out_path,
        original_image=preprocessed.original_image,
        working_bgr=preprocessed.working_bgr,
        seg_result=segmentation,
        detection_result=detection,
        vis_cfg=config.get("visualization", {}),
    )

    return PipelineResult(
        input_path=in_path,
        preprocessed=preprocessed,
        segmentation=segmentation,
        detection=detection,
        outputs=outputs,
        processing_time_ms=round(elapsed_ms, 2),
    )


def _format_report(result: PipelineResult, debug: bool = False) -> str:
    """Format concise CLI summary report."""
    orig_h, orig_w = result.preprocessed.original_shape
    det = result.detection
    lines = [
        f"Input image: {result.input_path}",
        f"Image dimensions: {orig_w}x{orig_h} (W x H)",
        f"Apple detections: {det.apple_count}",
        f"Orange detections: {det.orange_count}",
        f"Unknown detections: {det.unknown_count}",
        f"Total detections: {det.total_count}",
        f"Processing time: {result.processing_time_ms:.2f} ms",
        f"Output image path: {result.outputs.annotated_path}",
    ]

    if det.total_count == 0:
        lines.append("Note: No fruits detected matching the configured HSV and shape thresholds.")

    if det.unseparated_warnings:
        for warn in det.unseparated_warnings:
            lines.append(f"Warning: {warn}")

    if debug:
        work_h, work_w = result.preprocessed.working_shape
        lines.extend(
            [
                "",
                "--- Debug Details ---",
                f"Working dimensions: {work_w}x{work_h} (scale={result.preprocessed.scale:.3f})",
                f"CLAHE contrast normalization applied: {result.preprocessed.normalization_applied}",
                f"Watershed splits performed: {det.watershed_splits}",
                f"Rejected noise/shape candidates: {det.rejected_candidates}",
                f"Apple mask saved: {result.outputs.apple_mask_path}",
                f"Orange mask saved: {result.outputs.orange_mask_path}",
                f"Diagnostic grid saved: {result.outputs.diagnostic_path}",
            ]
        )
        for item in det.detections:
            lines.append(
                f"  #{item.detection_id} {item.label:<7} | "
                f"score={item.matching_score:5.1f}% | "
                f"bbox={item.bbox} | area={item.area:.0f} | "
                f"circ={item.circularity:.2f} sol={item.solidity:.2f} ar={item.aspect_ratio:.2f} | "
                f"ov(A={item.apple_overlap:.2f}, O={item.orange_overlap:.2f}) | "
                f"mean_hsv={item.mean_hsv} | ws={item.from_watershed}"
            )

    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Classical Computer Vision Fruit Detector (Apples & Oranges, Non-ML)"
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to input image (.jpg, .jpeg, .png).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output path for annotated image (default: output/detected_<name>.jpg).",
    )
    parser.add_argument(
        "--config",
        default="config/settings.yaml",
        help="Path to YAML configuration file (default: config/settings.yaml).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print detailed per-detection geometry, HSV stats, and diagnostic paths.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        result = run_pipeline(
            input_path=args.input,
            output_path=args.output,
            config_path=args.config,
        )
    except (FileNotFoundError, ValueError, IOError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(_format_report(result, debug=args.debug))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
