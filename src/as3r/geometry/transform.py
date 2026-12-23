from __future__ import annotations

import numpy as np

from numpy.typing import ArrayLike

def validate_affine_transform(
    transform: np.ndarray,
) -> np.ndarray:
    """
    Validate a 2x3 affine transformation matrix.
    """

    transform = np.asarray(
        transform,
        dtype=np.float64,
    )

    if transform.shape != (2, 3):
        raise ValueError(
            "Affine transformation must have shape (2, 3)."
        )

    if not np.isfinite(transform).all():
        raise ValueError(
            "Affine transformation contains invalid values."
        )

    if abs(np.linalg.det(transform[:, :2])) < 1e-12:
        raise ValueError(
            "Affine transformation is singular."
        )

    return transform


def apply_affine_transform(
    transform: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply a validated 2x3 affine transformation to
    pixel coordinates.

    Coordinates follow the convention:
        x = column index
        y = row index

    The transformation must be validated before calling
    this function.

    Returns:
        Transformed X and Y coordinates.
    """

    x = np.asarray(
        x,
        dtype=np.float64,
    )

    y = np.asarray(
        y,
        dtype=np.float64,
    )

    if x.shape != y.shape:
        raise ValueError(
            "Coordinate arrays must have matching shapes."
        )

    transformed_x = (
        transform[0, 0] * x
        + transform[0, 1] * y
        + transform[0, 2]
    )

    transformed_y = (
        transform[1, 0] * x
        + transform[1, 1] * y
        + transform[1, 2]
    )

    return transformed_x, transformed_y

def validate_affine_correspondences(
    moving_points: ArrayLike,
    reference_points: ArrayLike,
    *,
    moving_shape: tuple[int, int] | None = None,
    reference_shape: tuple[int, int] | None = None,
    min_points: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Validate corresponding points for affine registration.

    Coordinates follow the (x, y) pixel convention.
    Image boundaries are checked when image shapes are provided.
    """

    if min_points < 3:
        raise ValueError(
            "Affine registration requires at least three points."
        )

    validated = []

    for name, points, image_shape in (
        ("moving_points", moving_points, moving_shape),
        ("reference_points", reference_points, reference_shape),
    ):

        try:
            points = np.asarray(
                points,
                dtype=np.float64,
            )

        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{name} must be a numeric array."
            ) from exc

        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError(
                f"{name} must have shape (N, 2)."
            )

        if len(points) < min_points:
            raise ValueError(
                f"{name} must contain at least {min_points} points."
            )

        if not np.isfinite(points).all():
            raise ValueError(
                f"{name} contains invalid coordinates."
            )

        if image_shape is not None:

            height, width = image_shape

            if (
                np.any(points[:, 0] < 0)
                or np.any(points[:, 0] > width - 1)
                or np.any(points[:, 1] < 0)
                or np.any(points[:, 1] > height - 1)
            ):
                raise ValueError(
                    f"{name} contains points outside the image."
                )

        centered = points - points.mean(axis=0)

        if np.linalg.matrix_rank(centered) < 2:
            raise ValueError(
                f"{name} must contain non-collinear points."
            )

        validated.append(
            np.ascontiguousarray(points)
        )

    moving_points, reference_points = validated

    if len(moving_points) != len(reference_points):
        raise ValueError(
            "Moving and reference points must have "
            "the same number of elements."
        )

    return moving_points, reference_points