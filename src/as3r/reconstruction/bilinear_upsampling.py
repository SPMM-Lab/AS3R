from __future__ import annotations

from dataclasses import replace

import numpy as np

from as3r.geometry.sampling import bilinear_sample
from as3r.io.afm import AFMData
from as3r.io.sem import SEMData

from .base import (
    BaseReconstruction,
    ReconstructionResult,
)


class BilinearUpsampling(BaseReconstruction):
    """
    Reconstruct a high-resolution AFM height map
    using bilinear interpolation.
    """

    name = "bilinear_upsampling"
    requires_sem = False

    def __init__(
        self,
        scale_factor: int = 2,
    ) -> None:

        self.scale_factor = scale_factor

    def _reconstruct(
        self,
        afm: AFMData,
        sem: SEMData | None,
        afm_to_sem_transform: np.ndarray | None,
    ) -> ReconstructionResult:

        reconstructed_afm = bilinear_upsampling(
            afm=afm,
            scale_factor=self.scale_factor,
        )

        transform = None

        if afm_to_sem_transform is not None:

            transform = afm_to_sem_transform.copy()

            transform[:, :2] /= self.scale_factor

        return ReconstructionResult(
            afm=reconstructed_afm,
            afm_to_sem_transform=transform,
            method=self.name,
            metadata={
                "parameters": {
                    "scale_factor": self.scale_factor,
                },
            },
        )


def bilinear_upsampling(
    afm: AFMData,
    *,
    scale_factor: int = 2,
) -> AFMData:
    """
    Upsample an AFM height map using bilinear interpolation
    without SEM guidance.
    """

    # ==========================================
    # 1. Validate Parameters
    # ==========================================

    if not isinstance(scale_factor, int) or scale_factor < 2:
        raise ValueError(
            "scale_factor must be an integer >= 2."
        )

    height, width = afm.height_map.shape

    # ==========================================
    # 2. Generate High-resolution AFM Grid
    # ==========================================

    target_height = (height - 1) * scale_factor + 1
    target_width = (width - 1) * scale_factor + 1

    target_x = np.linspace(
        0,
        width - 1,
        target_width,
    )

    target_y = np.linspace(
        0,
        height - 1,
        target_height,
    )

    x, y = np.meshgrid(
        target_x,
        target_y,
    )

    # ==========================================
    # 3. Bilinear Interpolation
    # ==========================================

    reconstructed, valid_mask = bilinear_sample(
        image=afm.height_map,
        valid_mask=afm.valid_mask,
        x=x,
        y=y,
        require_all_neighbors=False,
    )

    # ==========================================
    # 4. Generate Physical Coordinates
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
    # 5. Return Reconstruction Result
    # ==========================================

    return replace(
        afm,
        height_map=reconstructed,
        x_coordinates=x_coordinates,
        y_coordinates=y_coordinates,
        valid_mask=valid_mask,
    )