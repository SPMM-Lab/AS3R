from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from as3r.io.afm import AFMData
from as3r.io.sem import SEMData
from as3r.geometry.transform import (
    validate_affine_transform,
)


@dataclass(frozen=True)
class ReconstructionResult:
    """
    Store the result of AFM height map reconstruction.
    """

    afm: AFMData
    afm_to_sem_transform: np.ndarray | None
    method: str
    metadata: dict[str, Any] = field(
        default_factory=dict
    )


class BaseReconstruction(ABC):
    """
    Base class for AFM height map reconstruction algorithms.

    The output transformation maps reconstructed AFM
    pixel coordinates to SEM pixel coordinates.
    """

    name = "base"
    requires_sem = True

    def reconstruct(
        self,
        afm: AFMData,
        sem: SEMData | None = None,
        afm_to_sem_transform: np.ndarray | None = None,
    ) -> ReconstructionResult:
        """
        Reconstruct an AFM height map.
        """

        self._validate_afm(afm)

        if self.requires_sem and sem is None:
            raise ValueError(
                f"{self.name} requires SEM data."
            )

        if (sem is None) != (afm_to_sem_transform is None):
            raise ValueError(
                "SEM data and AFM-to-SEM transform "
                "must be provided together."
            )

        transform = None

        if sem is not None:

            if sem.image.ndim != 2 or sem.image.size == 0:
                raise ValueError(
                    "SEM image must be a non-empty 2D array."
                )

            if sem.valid_mask.shape != sem.image.shape:
                raise ValueError("Invalid SEM mask shape.")

            transform = validate_affine_transform(
                afm_to_sem_transform
            )

        result = self._reconstruct(
            afm=afm,
            sem=sem,
            afm_to_sem_transform=transform,
        )

        if not isinstance(result, ReconstructionResult):
            raise TypeError(
                "_reconstruct must return a ReconstructionResult."
            ) 

        self._validate_afm(result.afm)

        if transform is not None:

            if result.afm_to_sem_transform is None:
                raise ValueError(
                    "Reconstruction result must provide "
                    "an AFM-to-SEM transform."
                )

            validate_affine_transform(
                result.afm_to_sem_transform
            )

        elif result.afm_to_sem_transform is not None:
            raise ValueError(
                "Unexpected AFM-to-SEM transform."
            )

        return result

    @abstractmethod
    def _reconstruct(
        self,
        afm: AFMData,
        sem: SEMData | None,
        afm_to_sem_transform: np.ndarray | None,
    ) -> ReconstructionResult:
        """
        Implement the actual reconstruction algorithm.
        """

    @staticmethod
    def _validate_afm(
        afm: AFMData,
    ) -> None:
        """
        Validate AFM height map data.
        """

        height_map = afm.height_map

        if height_map.ndim != 2:
            raise ValueError(
                "AFM height map must be a 2D array."
            )

        height, width = height_map.shape

        if min(height, width) < 2:
            raise ValueError(
                "AFM height map must be at least 2 x 2."
            )

        if afm.valid_mask.shape != height_map.shape:
            raise ValueError("Invalid AFM mask shape.")

        if afm.x_coordinates.shape != (width,):
            raise ValueError("Invalid AFM X coordinates.")

        if afm.y_coordinates.shape != (height,):
            raise ValueError("Invalid AFM Y coordinates.")

        valid_mask = (
            afm.valid_mask
            & np.isfinite(height_map)
        )

        if not valid_mask.any():
            raise ValueError(
                "AFM contains no valid height measurements."
            )