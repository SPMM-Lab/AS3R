from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from as3r.geometry.transform import (
    validate_affine_transform,
    apply_affine_transform,
)


def calculate_landmark_diagnostics(
    moving_points: np.ndarray,
    reference_points: np.ndarray,
    transform: np.ndarray,
    inlier_mask: np.ndarray,
) -> dict[str, Any]:

    moving_points = np.asarray(
        moving_points,
        dtype=np.float64,
    )

    reference_points = np.asarray(
        reference_points,
        dtype=np.float64,
    )

    transform = validate_affine_transform(
        transform
    )

    inlier_mask = np.asarray(
        inlier_mask,
        dtype=bool,
    ).ravel()

    if (
        moving_points.ndim != 2
        or moving_points.shape[1] != 2
        or reference_points.shape != moving_points.shape
        or len(moving_points) == 0
    ):
        raise ValueError(
            "Corresponding points must have matching shape (N, 2)."
        )

    if len(inlier_mask) != len(moving_points):
        raise ValueError(
            "Inlier mask and point count do not match."
        )

    # 1. Predict reference point coordinates
    predicted_x, predicted_y = apply_affine_transform(
        transform=transform,
        x=moving_points[:, 0],
        y=moving_points[:, 1],
    )

    predicted_points = np.column_stack([
        predicted_x,
        predicted_y,
    ])

    # 2. Calculate reprojection residuals
    residuals = np.linalg.norm(
        predicted_points - reference_points,
        axis=1,
    )

    # 3. Calculate all-point RMSE
    all_points_rmse = float(
        np.sqrt(np.mean(residuals ** 2))
    )

    # 4. Calculate inlier RMSE
    inlier_rmse = None

    if inlier_mask.any():

        inlier_rmse = float(
            np.sqrt(
                np.mean(residuals[inlier_mask] ** 2)
            )
        )

    # 5. Return registration diagnostics
    return {
        "num_points": len(moving_points),

        "num_inliers": int(inlier_mask.sum()),

        "inlier_ratio": float(inlier_mask.mean()),

        "rmse_pixels": inlier_rmse,

        "inlier_rmse_pixels": inlier_rmse,

        "all_points_rmse_pixels": all_points_rmse,

        "moving_points": moving_points.tolist(),

        "reference_points": reference_points.tolist(),

        "predicted_reference_points": (
            predicted_points.tolist()
        ),

        "landmark_residuals_pixels": residuals.tolist(),

        "inlier_mask": inlier_mask.tolist(),
    }


def save_landmark_residuals_csv(
    diagnostics: dict[str, Any],
    path: str | Path,
) -> Path:

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    moving_points = np.asarray(
        diagnostics["moving_points"]
    )

    reference_points = np.asarray(
        diagnostics["reference_points"]
    )

    predicted_points = np.asarray(
        diagnostics["predicted_reference_points"]
    )

    residuals = np.asarray(
        diagnostics["landmark_residuals_pixels"]
    )

    inlier_mask = np.asarray(
        diagnostics["inlier_mask"],
        dtype=bool,
    )

    residual_table = np.column_stack([
        np.arange(1, len(moving_points) + 1),
        inlier_mask.astype(int),
        moving_points,
        reference_points,
        predicted_points,
        residuals,
    ])

    np.savetxt(
        path,
        residual_table,
        delimiter=",",
        fmt=[
            "%d",
            "%d",
            "%.6f",
            "%.6f",
            "%.6f",
            "%.6f",
            "%.6f",
            "%.6f",
            "%.6f",
        ],
        header=(
            "point_index,inlier,"
            "afm_x,afm_y,"
            "sem_x,sem_y,"
            "predicted_sem_x,predicted_sem_y,"
            "residual_pixels"
        ),
        comments="",
    )

    return path