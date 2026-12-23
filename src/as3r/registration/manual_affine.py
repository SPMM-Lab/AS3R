from __future__ import annotations

import numpy as np

from .base import BaseRegistration, RegistrationResult
from .affine import register_affine


class ManualAffineRegistration(BaseRegistration):
    """
    Register an AFM image to an SEM image using
    manually selected corresponding points.
    """

    name = "manual_affine"

    def _register(
        self,
        moving: np.ndarray,
        reference: np.ndarray,
        *,
        moving_points: np.ndarray,
        reference_points: np.ndarray,
        ransac_reproj_threshold: float = 3.0,
        max_iters: int = 2000,
        confidence: float = 0.99,
        refine_iters: int = 10,
    ) -> RegistrationResult:

        return register_affine(
            moving=moving,
            reference=reference,
            moving_points=moving_points,
            reference_points=reference_points,
            method=self.name,
            ransac_reproj_threshold=ransac_reproj_threshold,
            max_iters=max_iters,
            confidence=confidence,
            refine_iters=refine_iters,
        )