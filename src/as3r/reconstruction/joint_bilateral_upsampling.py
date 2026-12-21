from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates

from as3r.io.afm import AFMData
from as3r.io.sem import SEMData


@dataclass(frozen=True)
class JointBilateralUpsamplingResult:
    """
    Container for joint bilateral upsampling results.
    """

    height_map: np.ndarray
    x_coordinates: np.ndarray
    y_coordinates: np.ndarray
    valid_mask: np.ndarray


def joint_bilateral_upsampling(
    afm: AFMData,
    sem: SEMData,
    afm_to_sem_transform: np.ndarray,
    *,
    scale_factor: int = 2,
    radius: int = 2,
    sigma_spatial: float = 1.0,
    sigma_range: float = 0.1,
) -> JointBilateralUpsamplingResult:
    """
    Reconstruct a high-resolution AFM height map
    using SEM-guided joint bilateral upsampling.
    """

    # ==========================================
    # 1. Extract input data
    # ==========================================

    height_map = np.asarray(
        afm.height_map,
        dtype=np.float64,
    )

    sem_image = np.asarray(
        sem.image,
        dtype=np.float64,
    )

    transform = np.asarray(
        afm_to_sem_transform,
        dtype=np.float64,
    )

    if height_map.ndim != 2 or sem_image.ndim != 2:
        raise ValueError(
            "AFM and SEM data must be 2D arrays."
        )

    if min(height_map.shape) < 2:
        raise ValueError(
            "AFM height map must be at least 2 x 2."
        )

    if (
        afm.valid_mask.shape != height_map.shape
        or sem.valid_mask.shape != sem_image.shape
    ):
        raise ValueError("Invalid mask dimensions.")

    afm_valid = (
        np.asarray(afm.valid_mask, dtype=bool)
        & np.isfinite(height_map)
    )

    sem_valid = (
        np.asarray(sem.valid_mask, dtype=bool)
        & np.isfinite(sem_image)
    )

    if not afm_valid.any() or not sem_valid.any():
        raise ValueError("No valid input pixels.")

    # ==========================================
    # 2. Validate parameters
    # ==========================================

    if transform.shape != (2, 3):
        raise ValueError(
            "Affine transform must have shape (2, 3)."
        )

    if not np.isfinite(transform).all():
        raise ValueError("Invalid affine transform.")

    if abs(np.linalg.det(transform[:, :2])) < 1e-12:
        raise ValueError("Affine transform is singular.")

    if not isinstance(scale_factor, int) or scale_factor < 2:
        raise ValueError("scale_factor must be an integer >= 2.")

    if not isinstance(radius, int) or radius < 1:
        raise ValueError("radius must be a positive integer.")

    if (
        not np.isfinite(sigma_spatial)
        or not np.isfinite(sigma_range)
        or sigma_spatial <= 0
        or sigma_range <= 0
    ):
        raise ValueError("Sigma values must be finite and positive.")

    # ==========================================
    # 3. Normalize SEM intensities
    # ==========================================

    valid_intensities = sem_image[sem_valid]

    intensity_min = valid_intensities.min()
    intensity_max = valid_intensities.max()

    guide = np.zeros_like(sem_image)

    if intensity_max > intensity_min:
        guide[sem_valid] = (
            valid_intensities - intensity_min
        ) / (
            intensity_max - intensity_min
        )

    sem_valid_float = sem_valid.astype(np.float64)

    # ==========================================
    # 4. Sample SEM at original AFM positions
    # ==========================================

    height, width = height_map.shape

    source_y, source_x = np.indices(
        height_map.shape,
        dtype=np.float64,
    )

    source_guide, source_guide_valid = _sample_sem(
        guide,
        sem_valid_float,
        transform,
        source_x,
        source_y,
    )

    source_valid = afm_valid & source_guide_valid

    if not source_valid.any():
        raise ValueError("No valid AFM-SEM overlap.")

    safe_height = np.where(
        source_valid,
        height_map,
        0.0,
    )

    # ==========================================
    # 5. Generate high-resolution AFM grid
    # ==========================================

    target_height = (height - 1) * scale_factor + 1
    target_width = (width - 1) * scale_factor + 1

    target_y = np.linspace(
        0,
        height - 1,
        target_height,
    )

    target_x = np.linspace(
        0,
        width - 1,
        target_width,
    )

    reconstructed = np.full(
        (target_height, target_width),
        np.nan,
        dtype=np.float64,
    )

    # ==========================================
    # 6. Joint bilateral upsampling
    # ==========================================

    block_rows = 64

    for start in range(0, target_height, block_rows):

        stop = min(start + block_rows, target_height)

        grid_x, grid_y = np.meshgrid(
            target_x,
            target_y[start:stop],
        )

        target_guide, target_valid = _sample_sem(
            guide,
            sem_valid_float,
            transform,
            grid_x,
            grid_y,
        )

        center_x = np.rint(grid_x).astype(np.int64)
        center_y = np.rint(grid_y).astype(np.int64)

        numerator = np.zeros_like(grid_x)
        denominator = np.zeros_like(grid_x)

        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):

                qx = center_x + dx
                qy = center_y + dy

                inside = (
                    (qx >= 0)
                    & (qx < width)
                    & (qy >= 0)
                    & (qy < height)
                )

                qx = np.clip(qx, 0, width - 1)
                qy = np.clip(qy, 0, height - 1)

                valid = (
                    inside
                    & source_valid[qy, qx]
                    & target_valid
                )

                spatial_distance = (
                    (grid_x - qx) ** 2
                    + (grid_y - qy) ** 2
                )

                intensity_distance = (
                    target_guide - source_guide[qy, qx]
                ) ** 2

                spatial_weight = np.exp(
                    -spatial_distance
                    / (2 * sigma_spatial ** 2)
                )

                range_weight = np.exp(
                    -intensity_distance
                    / (2 * sigma_range ** 2)
                )

                weight = np.where(
                    valid,
                    spatial_weight * range_weight,
                    0.0,
                )

                numerator += weight * safe_height[qy, qx]
                denominator += weight

        np.divide(
            numerator,
            denominator,
            out=reconstructed[start:stop],
            where=denominator > 0,
        )

    # ==========================================
    # 7. Generate physical coordinates
    # ==========================================

    x_coordinates = np.interp(
        target_x,
        np.arange(width),
        afm.x_coordinates,
    )

    y_coordinates = np.interp(
        target_y,
        np.arange(height),
        afm.y_coordinates,
    )

    # ==========================================
    # 8. Return reconstruction result
    # ==========================================

    return JointBilateralUpsamplingResult(
        height_map=reconstructed,
        x_coordinates=x_coordinates,
        y_coordinates=y_coordinates,
        valid_mask=np.isfinite(reconstructed),
    )


def _sample_sem(
    image: np.ndarray,
    valid_mask: np.ndarray,
    transform: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sample SEM intensities at transformed AFM positions
    using bilinear interpolation.
    """

    sem_x = (
        transform[0, 0] * x
        + transform[0, 1] * y
        + transform[0, 2]
    )

    sem_y = (
        transform[1, 0] * x
        + transform[1, 1] * y
        + transform[1, 2]
    )

    sampled = map_coordinates(
        image,
        [sem_y, sem_x],
        order=1,
        mode="constant",
        cval=0.0,
        prefilter=False,
    )

    support = map_coordinates(
        valid_mask,
        [sem_y, sem_x],
        order=1,
        mode="constant",
        cval=0.0,
        prefilter=False,
    )

    valid = support >= 1.0 - 1e-8

    return sampled, valid