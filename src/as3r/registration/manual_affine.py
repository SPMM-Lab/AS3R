from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .base import BaseRegistration, RegistrationResult


class ManualAffineRegistration(BaseRegistration):
    """
    Register an AFM image to an SEM image using manually selected
    corresponding points and RANSAC-based affine transformation.

    Coordinate convention:
        moving_points: coordinates in the AFM image.
        reference_points: corresponding coordinates in the SEM image.

    The output image has the same dimensions as the SEM image.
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

        # 1. Validate corresponding points
        moving_points = self._validate_points(
            moving_points,
            "moving_points",
        )

        reference_points = self._validate_points(
            reference_points,
            "reference_points",
        )

        if len(moving_points) != len(reference_points):
            raise ValueError(
                "moving_points and reference_points "
                "must contain the same number of points."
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
                "Check the selected corresponding points."
            )

        matrix = np.asarray(matrix, dtype=np.float64)

        if inliers is None:
            raise RuntimeError(
                "RANSAC did not return an inlier mask."
            )

        inlier_mask = inliers.ravel().astype(bool)

        if np.count_nonzero(inlier_mask) < 3:
            raise RuntimeError(
                "At least three inlier points are required."
            )

        # 3. Calculate registration error
        predicted_points = cv2.transform(
            moving_points.reshape(-1, 1, 2),
            matrix,
        ).reshape(-1, 2)

        errors = np.linalg.norm(
            predicted_points - reference_points,
            axis=1,
        )

        rmse = float(
            np.sqrt(np.mean(errors[inlier_mask] ** 2))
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

        moving_weights = valid_pixels.astype(np.float64)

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
        overlap_mask = warped_weights >= (1.0 - 1e-6)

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

        # 7. Build registration result
        metadata: dict[str, Any] = {
            "num_points": len(moving_points),
            "num_inliers": int(np.count_nonzero(inlier_mask)),
            "rmse_pixels": rmse,
            "ransac_reproj_threshold": float(
                ransac_reproj_threshold
            ),
            "inlier_mask": inlier_mask.tolist(),
        }

        return RegistrationResult(
            registered_moving=registered_image,
            transform=matrix,
            overlap_mask=overlap_mask,
            method=self.name,
            metadata=metadata,
        )

    @staticmethod
    def _validate_points(
        points: np.ndarray,
        name: str,
    ) -> np.ndarray:
        """
        Validate 2D corresponding point coordinates.

        Each point uses (x, y) pixel coordinates.
        """

        points = np.asarray(
            points,
            dtype=np.float64,
        )

        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError(
                f"{name} must have shape (N, 2)."
            )

        if len(points) < 3:
            raise ValueError(
                f"{name} must contain at least three points."
            )

        if not np.isfinite(points).all():
            raise ValueError(
                f"{name} contains invalid coordinates."
            )

        centered_points = points - points.mean(axis=0)

        if np.linalg.matrix_rank(centered_points) < 2:
            raise ValueError(
                f"{name} must contain at least three "
                "non-collinear points."
            )

        return np.ascontiguousarray(points)