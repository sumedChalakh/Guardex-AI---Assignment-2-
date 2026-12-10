"""Image loading, validation, and classical preprocessing utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


@dataclass
class PreprocessedData:
    """Container for original and preprocessed image representations."""

    original_image: np.ndarray
    working_bgr: np.ndarray
    blurred_bgr: np.ndarray
    hsv_image: np.ndarray
    scale: float
    original_shape: tuple[int, int]  # (height, width)
    working_shape: tuple[int, int]  # (height, width)
    normalization_applied: bool


def load_image(image_path: str | Path) -> np.ndarray:
    """Load and validate an input image (JPG, JPEG, or PNG) in BGR format.

    Args:
        image_path: Path to the image file.

    Returns:
        Image array in BGR uint8 format.

    Raises:
        FileNotFoundError: If the path does not exist or is not a file.
        ValueError: If the extension is unsupported or the file cannot be decoded.
    """
    path = Path(image_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Input image not found: {path}")

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported image format '{path.suffix}'. Supported formats: {supported}"
        )

    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.size == 0:
        raise ValueError(f"Failed to decode image (file may be corrupted): {path}")

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        # Composite transparent pixels over white to avoid black-edge artifacts
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        bgr = image[:, :, :3].astype(np.float32)
        white = np.full_like(bgr, 255.0)
        image = np.clip(bgr * alpha + white * (1.0 - alpha), 0, 255).astype(np.uint8)
    elif image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Unsupported image channel layout: shape={image.shape}")

    return image


def resize_preserving_aspect(
    image: np.ndarray, max_dimension: int
) -> tuple[np.ndarray, float]:
    """Resize image if its largest side exceeds max_dimension.

    Args:
        image: Input BGR image.
        max_dimension: Target upper bound for width and height.

    Returns:
        Tuple of (working_image, scale_factor).
    """
    height, width = image.shape[:2]
    if max_dimension <= 0 or max(height, width) <= max_dimension:
        return image.copy(), 1.0

    scale = max_dimension / float(max(height, width))
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
    return resized, scale


def _normalize_v_channel(
    hsv_image: np.ndarray,
    mode: str,
    auto_std_threshold: float,
    clip_limit: float,
    tile_grid_size: tuple[int, int],
) -> tuple[np.ndarray, bool]:
    """Optionally apply gentle CLAHE contrast normalization on the HSV V channel."""
    mode_normalized = str(mode).lower().strip()
    if mode_normalized == "off":
        return hsv_image, False

    v_channel = hsv_image[:, :, 2]
    v_std = float(np.std(v_channel))

    should_apply = mode_normalized == "always" or (
        mode_normalized == "auto" and v_std < auto_std_threshold
    )
    if not should_apply:
        return hsv_image, False

    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=(int(tile_grid_size[0]), int(tile_grid_size[1])),
    )
    normalized_hsv = hsv_image.copy()
    normalized_hsv[:, :, 2] = clahe.apply(v_channel)
    return normalized_hsv, True


def preprocess_image(
    image: np.ndarray, config: dict[str, Any]
) -> PreprocessedData:
    """Run resizing, Gaussian smoothing, HSV conversion, and optional normalization.

    Args:
        image: Original BGR image (left unmodified).
        config: Preprocessing section from settings.yaml.

    Returns:
        PreprocessedData containing resized BGR, smoothed BGR, and HSV images.
    """
    if image is None or image.size == 0:
        raise ValueError("Cannot preprocess an empty image.")

    orig_h, orig_w = image.shape[:2]
    max_dim = int(config.get("max_dimension", 1280))
    working_bgr, scale = resize_preserving_aspect(image, max_dim)

    kernel_size = int(config.get("gaussian_kernel_size", 5))
    sigma = float(config.get("gaussian_sigma", 0.0))
    if kernel_size >= 3:
        if kernel_size % 2 == 0:
            kernel_size += 1
        blurred_bgr = cv2.GaussianBlur(
            working_bgr, (kernel_size, kernel_size), sigmaX=sigma
        )
    else:
        blurred_bgr = working_bgr

    hsv_image = cv2.cvtColor(blurred_bgr, cv2.COLOR_BGR2HSV)

    norm_mode = config.get("normalization_mode", "auto")
    auto_std = float(config.get("auto_contrast_std_threshold", 45.0))
    clip_limit = float(config.get("clahe_clip_limit", 1.8))
    tile_grid = tuple(config.get("clahe_tile_grid_size", [8, 8]))
    hsv_image, norm_applied = _normalize_v_channel(
        hsv_image, norm_mode, auto_std, clip_limit, tile_grid
    )

    work_h, work_w = working_bgr.shape[:2]
    return PreprocessedData(
        original_image=image,
        working_bgr=working_bgr,
        blurred_bgr=blurred_bgr,
        hsv_image=hsv_image,
        scale=scale,
        original_shape=(orig_h, orig_w),
        working_shape=(work_h, work_w),
        normalization_applied=norm_applied,
    )
