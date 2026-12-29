from __future__ import annotations

from dataclasses import replace

import numpy as np
from as3r.geometry.sampling import bilinear_sample
from as3r.geometry.transform import (
    validate_affine_transform,
    apply_affine_transform,
)

from .base import (
    BaseReconstruction,
    ReconstructionResult,
)

from as3r.io.afm import AFMData
from as3r.io.sem import SEMData


class JointBilateralUpsampling(BaseReconstruction):
    """
    Reconstruct a high-resolution AFM height map
    using SEM-guided joint bilateral upsampling.
    """

    name = "joint_bilateral_upsampling"

    def __init__(
        self,
        scale_factor: int = 2,
        radius: int = 2,
        sigma_spatial: float = 1.0,
        sigma_range: float = 0.1,
    ) -> None:

        self.scale_factor = scale_factor
        self.radius = radius
        self.sigma_spatial = sigma_spatial
        self.sigma_range = sigma_range

    def _reconstruct(
        self,
        afm: AFMData,
        sem: SEMData,
        afm_to_sem_transform: np.ndarray,
    ) -> ReconstructionResult:

        reconstructed_afm = joint_bilateral_upsampling(
            afm=afm,
            sem=sem,
            afm_to_sem_transform=afm_to_sem_transform,
            scale_factor=self.scale_factor,
            radius=self.radius,
            sigma_spatial=self.sigma_spatial,
            sigma_range=self.sigma_range,
        )

        transform = afm_to_sem_transform.copy()

        transform[:, :2] /= self.scale_factor

        return ReconstructionResult(
            afm=reconstructed_afm,
            afm_to_sem_transform=transform,
            method=self.name,
            metadata={
                "guidance_source": "SEM",
                "parameters": {
                    "scale_factor": self.scale_factor,
                    "radius": self.radius,
                    "sigma_spatial": self.sigma_spatial,
                    "sigma_range": self.sigma_range,
                },
            },
        )


def joint_bilateral_upsampling(
    afm: AFMData,
    sem: SEMData,
    afm_to_sem_transform: np.ndarray,
    *,
    scale_factor: int = 2,
    radius: int = 2,
    sigma_spatial: float = 1.0,
    sigma_range: float = 0.1,
) -> AFMData:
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

    transform = validate_affine_transform(
        afm_to_sem_transform
    )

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
        sem_valid,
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
            sem_valid,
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

    return replace(
        afm,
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

    sem_x, sem_y = apply_affine_transform(
        transform=transform,
        x=x,
        y=y,
    )

    return bilinear_sample(
        image=image,
        valid_mask=valid_mask,
        x=sem_x,
        y=sem_y,
        require_all_neighbors=False,
        fill_value=0.0,
    )