from __future__ import annotations

import cv2
import numpy as np

from .base import BaseRegistration, RegistrationResult
from .manual_affine import ManualAffineRegistration


class VisMatchRegistration(BaseRegistration):
    """
    Register an AFM image to an SEM image using VisMatch.

    VisMatch automatically detects corresponding points.
    The existing AS3R affine registration algorithm is used
    to estimate the transformation and warp the AFM height map.
    """

    name = "vismatch"

    def __init__(
        self,
        matcher_name: str = "minima-loftr",
        device: str = "cuda",
        max_image_size: int | None = None,
    ) -> None:

        # Load VisMatch only when this backend is requested.
        try:
            from vismatch import get_matcher

        except ImportError as exc:
            raise ImportError(
                "VisMatch or one of its dependencies is unavailable. "
                "Install it using: pip install -e '.[vismatch]'"
            ) from exc

        if max_image_size is not None and max_image_size <= 0:
            raise ValueError(
                "max_image_size must be positive or None."
            )

        self.matcher_name = matcher_name
        self.device = device
        self.max_image_size = max_image_size

        # Initialize the VisMatch matcher.
        self.matcher = get_matcher(
            matcher_name,
            device=device,
        )

        # Disable VisMatch homography estimation.
        self.matcher.skip_ransac = True

        # Reuse the existing AS3R affine registration.
        self.affine_registration = ManualAffineRegistration()

    def _register(
        self,
        moving: np.ndarray,
        reference: np.ndarray,
        *,
        ransac_reproj_threshold: float = 3.0,
        max_iters: int = 2000,
        confidence: float = 0.99,
        refine_iters: int = 10,
    ) -> RegistrationResult:

        import torch

        # 1. Prepare images for VisMatch.
        moving_image = self._prepare_image(moving)

        reference_image = self._prepare_image(reference)

        moving_tensor = torch.from_numpy(
            moving_image
        ).to(self.device)

        reference_tensor = torch.from_numpy(
            reference_image
        ).to(self.device)

        # 2. Automatically match corresponding points.
        with torch.no_grad():

            matches = self.matcher(
                moving_tensor,
                reference_tensor,
            )

        moving_points = np.asarray(
            matches["matched_kpts0"],
            dtype=np.float64,
        )

        reference_points = np.asarray(
            matches["matched_kpts1"],
            dtype=np.float64,
        )

        if (
            moving_points.ndim != 2
            or moving_points.shape[1] != 2
            or reference_points.shape != moving_points.shape
        ):
            raise RuntimeError(
                "VisMatch returned invalid corresponding points."
            )

        # 3. Restore coordinates to the original image sizes.
        moving_points = self._restore_points(
            moving_points,
            original_shape=moving.shape,
            resized_shape=moving_image.shape[1:],
        )

        reference_points = self._restore_points(
            reference_points,
            original_shape=reference.shape,
            resized_shape=reference_image.shape[1:],
        )

        # 4. Remove invalid corresponding points.
        valid_mask = (
            self._valid_points(moving_points, moving.shape)
            & self._valid_points(reference_points, reference.shape)
        )

        moving_points = moving_points[valid_mask]
        reference_points = reference_points[valid_mask]

        if len(moving_points) < 4:
            raise RuntimeError(
                "VisMatch found fewer than four valid "
                "corresponding points."
            )

        # 5. Estimate affine transformation using AS3R.
        result = self.affine_registration.register(
            moving=moving,
            reference=reference,
            moving_points=moving_points,
            reference_points=reference_points,
            ransac_reproj_threshold=ransac_reproj_threshold,
            max_iters=max_iters,
            confidence=confidence,
            refine_iters=refine_iters,
        )

        if result.metadata["num_inliers"] < 4:
            raise RuntimeError(
                "Fewer than four affine inliers were found."
            )

        # 6. Collect metadata.
        metadata = {
            **result.metadata,
            "matcher_name": self.matcher_name,
            "device": self.device,
            "max_image_size": self.max_image_size,
            "num_matches": len(moving_points),
            "inlier_ratio": (
                result.metadata["num_inliers"]
                / len(moving_points)
            ),
            "moving_points": moving_points.tolist(),
            "reference_points": reference_points.tolist(),
            "transformation_type": "affine",
        }

        # 7. Return the unified registration result.
        return RegistrationResult(
            registered_moving=result.registered_moving,
            transform=result.transform,
            overlap_mask=result.overlap_mask,
            method=self.name,
            metadata=metadata,
        )

    def _prepare_image(
        self,
        image: np.ndarray,
    ) -> np.ndarray:
        """
        Convert a 2D AFM or SEM image into a normalized
        three-channel image for VisMatch.
        """

        if np.iscomplexobj(image):
            raise TypeError("Image must contain real values.")

        image = np.asarray(
            image,
            dtype=np.float64,
        )

        valid_mask = np.isfinite(image)

        valid_values = image[valid_mask]

        if valid_values.size == 0:
            raise ValueError(
                "Image contains no valid pixels."
            )

        image_min = valid_values.min()
        image_max = valid_values.max()

        if image_max <= image_min:
            raise ValueError(
                "Cannot match a constant image."
            )

        # Normalize valid pixels to [0, 1].
        normalized = np.zeros(
            image.shape,
            dtype=np.float32,
        )

        normalized[valid_mask] = (
            (valid_values - image_min)
            / (image_max - image_min)
        )

        # Resize while preserving the aspect ratio.
        if self.max_image_size is not None:

            height, width = normalized.shape

            scale = min(
                1.0,
                self.max_image_size / max(height, width),
            )

            if scale < 1.0:

                new_width = max(1, round(width * scale))
                new_height = max(1, round(height * scale))

                normalized = cv2.resize(
                    normalized,
                    (new_width, new_height),
                    interpolation=cv2.INTER_AREA,
                )

        # Convert (H, W) to (3, H, W).
        image_chw = np.repeat(
            normalized[None, :, :],
            3,
            axis=0,
        )

        return np.ascontiguousarray(
            image_chw,
            dtype=np.float32,
        )

    @staticmethod
    def _restore_points(
        points: np.ndarray,
        original_shape: tuple[int, int],
        resized_shape: tuple[int, int],
    ) -> np.ndarray:
        """
        Restore matching coordinates to the original image.
        """

        original_h, original_w = original_shape
        resized_h, resized_w = resized_shape

        scale = np.array([
            original_w / resized_w,
            original_h / resized_h,
        ])

        # Account for pixel-center coordinates during resizing.
        return (points + 0.5) * scale - 0.5

    @staticmethod
    def _valid_points(
        points: np.ndarray,
        image_shape: tuple[int, int],
    ) -> np.ndarray:
        """
        Check whether points are inside the image.
        """

        height, width = image_shape

        return (
            np.isfinite(points).all(axis=1)
            & (points[:, 0] >= 0)
            & (points[:, 0] < width)
            & (points[:, 1] >= 0)
            & (points[:, 1] < height)
        )