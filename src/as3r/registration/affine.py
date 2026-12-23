from __future__ import annotations

import cv2
import numpy as np

from .base import RegistrationResult
from .diagnostics import calculate_landmark_diagnostics

from as3r.geometry.transform import validate_affine_correspondences




def register_affine(
    moving: np.ndarray,
    reference: np.ndarray,
    *,
    moving_points: np.ndarray,
    reference_points: np.ndarray,
    method: str,
    ransac_reproj_threshold: float = 3.0,
    max_iters: int = 2000,
    confidence: float = 0.99,
    refine_iters: int = 10,
) -> RegistrationResult:
    """
    Register a moving image to a reference image using
    corresponding points and RANSAC affine estimation.
    """

    # 1. Validate corresponding points

    moving_points, reference_points = validate_affine_correspondences(
        moving_points=moving_points,
        reference_points=reference_points,
        min_points=3,
    )

    if not np.isfinite(ransac_reproj_threshold):
        raise ValueError(
            "ransac_reproj_threshold must be finite."
        )

    if ransac_reproj_threshold <= 0:
        raise ValueError(
            "ransac_reproj_threshold must be positive."
        )

    if max_iters <= 0:
        raise ValueError("max_iters must be positive.")

    if not 0 < confidence < 1:
        raise ValueError(
            "confidence must be between 0 and 1."
        )

    if refine_iters < 0:
        raise ValueError(
            "refine_iters cannot be negative."
        )

    if np.iscomplexobj(moving):
        raise TypeError("moving must contain real values.")

    if np.iscomplexobj(reference):
        raise TypeError("reference must contain real values.")

    # 2. Estimate affine transformation using RANSAC

    matrix, inliers = cv2.estimateAffine2D(
        moving_points,
        reference_points,
        None,
        cv2.RANSAC,
        float(ransac_reproj_threshold),
        int(max_iters),
        float(confidence),
        int(refine_iters),
    )

    if matrix is None:
        raise RuntimeError(
            "Failed to estimate affine transformation. "
            "Check the corresponding points."
        )

    matrix = np.asarray(
        matrix,
        dtype=np.float64,
    )

    if inliers is None:
        raise RuntimeError(
            "RANSAC did not return an inlier mask."
        )

    inlier_mask = inliers.ravel().astype(bool)

    if np.count_nonzero(inlier_mask) < 3:
        raise RuntimeError(
            "At least three inlier points are required."
        )

    # 3. Calculate registration diagnostics

    diagnostics = calculate_landmark_diagnostics(
        moving_points=moving_points,
        reference_points=reference_points,
        transform=matrix,
        inlier_mask=inlier_mask,
    )

    # 4. Prepare moving image

    moving_float = moving.astype(
        np.float64,
        copy=False,
    )

    valid_pixels = np.isfinite(moving_float)

    moving_values = np.where(
        valid_pixels,
        moving_float,
        0.0,
    )

    moving_weights = valid_pixels.astype(
        np.float64
    )

    # 5. Warp moving image into reference coordinates

    height, width = reference.shape

    warped_values = cv2.warpAffine(
        moving_values,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    warped_weights = cv2.warpAffine(
        moving_weights,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    # 6. Normalize interpolated values

    overlap_mask = (
        (warped_weights >= (1.0 - 1e-6)) & np.isfinite(reference)
    )
    registered_image = np.full(
        (height, width),
        np.nan,
        dtype=np.float64,
    )

    registered_image[overlap_mask] = (
        warped_values[overlap_mask]
        / warped_weights[overlap_mask]
    )

    if not np.any(overlap_mask):
        raise RuntimeError(
            "No valid overlapping region was found."
        )

    # 7. Build registration metadata

    metadata = {
        **diagnostics,

        "ransac_reproj_threshold": float(
            ransac_reproj_threshold
        ),
    }

    # 8. Return registration result

    return RegistrationResult(
        registered_moving=registered_image,
        transform=matrix,
        overlap_mask=overlap_mask,
        method=method,
        metadata=metadata,
    )