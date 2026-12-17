from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class RegistrationResult:
    """
    Store the result of an image registration.
    """

    registered_moving: np.ndarray
    transform: np.ndarray
    overlap_mask: np.ndarray
    method: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.registered_moving = np.asarray(self.registered_moving)
        self.transform = np.asarray(self.transform, dtype=np.float64)
        self.overlap_mask = np.asarray(self.overlap_mask, dtype=bool)

        if self.registered_moving.ndim != 2:
            raise ValueError("registered_moving must be a 2D array.")

        if self.transform.shape not in ((2, 3), (3, 3)):
            raise ValueError("transform must be a 2x3 or 3x3 matrix.")

        if not np.isfinite(self.transform).all():
            raise ValueError("transform contains invalid values.")

        if self.overlap_mask.shape != self.registered_moving.shape:
            raise ValueError(
                "overlap_mask and registered_moving must have the same shape."
            )

        if not self.method:
            raise ValueError("method cannot be empty.")


class BaseRegistration(ABC):
    """
    Base class for all image registration algorithms.

    Coordinate convention:
        Transform moving image coordinates into reference image coordinates.

    The registered image has the same spatial dimensions as the reference.
    """

    name = "base"

    def register(
        self,
        moving: np.ndarray,
        reference: np.ndarray,
        **kwargs: Any,
    ) -> RegistrationResult:
        """
        Register moving image to reference image.
        """

        moving = self._validate_image(moving, "moving")
        reference = self._validate_image(reference, "reference")

        result = self._register(
            moving=moving,
            reference=reference,
            **kwargs,
        )

        if not isinstance(result, RegistrationResult):
            raise TypeError(
                "_register must return a RegistrationResult."
            )

        if result.registered_moving.shape != reference.shape:
            raise ValueError(
                "registered_moving must have the same shape as reference."
            )

        return result

    @abstractmethod
    def _register(
        self,
        moving: np.ndarray,
        reference: np.ndarray,
        **kwargs: Any,
    ) -> RegistrationResult:
        """
        Implement the actual registration algorithm.
        """

    @staticmethod
    def _validate_image(
        image: np.ndarray,
        name: str,
    ) -> np.ndarray:
        """
        Validate an input image.
        """

        image = np.asarray(image)

        if image.ndim != 2:
            raise ValueError(f"{name} must be a 2D array.")

        if image.size == 0:
            raise ValueError(f"{name} cannot be empty.")

        if not np.issubdtype(image.dtype, np.number):
            raise TypeError(f"{name} must contain numeric values.")

        if not np.isfinite(image).any():
            raise ValueError(f"{name} contains no finite values.")

        return image