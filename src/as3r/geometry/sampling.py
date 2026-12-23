from __future__ import annotations

import numpy as np


def bilinear_sample(
    image: np.ndarray,
    valid_mask: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    require_all_neighbors: bool = True,
    fill_value: float = np.nan,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sample a 2D image using bilinear interpolation.

    Coordinate convention:
        x = column index
        y = row index

    Args:
        image: Input 2D image.
        valid_mask: Mask of valid image pixels.
        x: Sampling X coordinates.
        y: Sampling Y coordinates.
        require_all_neighbors:
            If True, all four neighboring pixels must be valid.
            Otherwise, the valid interpolation support must
            be approximately one.
        fill_value: Value assigned to invalid samples.

    Returns:
        sampled_values: Interpolated values.
        valid_samples: Valid sampling mask.
    """

    # 1. Validate input data

    image = np.asarray(
        image,
        dtype=np.float64,
    )

    valid_mask = np.asarray(
        valid_mask,
        dtype=bool,
    )

    x = np.asarray(
        x,
        dtype=np.float64,
    )

    y = np.asarray(
        y,
        dtype=np.float64,
    )

    if image.ndim != 2 or image.size == 0:
        raise ValueError(
            "Image must be a non-empty 2D array."
        )

    if valid_mask.shape != image.shape:
        raise ValueError(
            "Valid mask shape must match image shape."
        )

    if x.shape != y.shape:
        raise ValueError(
            "Sampling coordinates must have matching shapes."
        )

    height, width = image.shape

    # 2. Check coordinate boundaries

    inside = (
        np.isfinite(x)
        & np.isfinite(y)
        & (x >= 0)
        & (x <= width - 1)
        & (y >= 0)
        & (y <= height - 1)
    )

    safe_x = np.where(
        inside,
        x,
        0.0,
    )

    safe_y = np.where(
        inside,
        y,
        0.0,
    )

    # 3. Find neighboring pixels

    x0 = np.floor(safe_x).astype(np.int64)
    y0 = np.floor(safe_y).astype(np.int64)

    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)

    # 4. Calculate interpolation weights

    dx = safe_x - x0
    dy = safe_y - y0

    neighbors = (
        (y0, x0, (1 - dx) * (1 - dy)),
        (y0, x1, dx * (1 - dy)),
        (y1, x0, (1 - dx) * dy),
        (y1, x1, dx * dy),
    )

    # 5. Perform bilinear interpolation

    sampled_values = np.zeros(
        x.shape,
        dtype=np.float64,
    )

    support = np.zeros(
        x.shape,
        dtype=np.float64,
    )

    all_neighbors_valid = np.ones(
        x.shape,
        dtype=bool,
    )

    for rows, cols, weights in neighbors:

        values = image[rows, cols]

        neighbor_valid = (
            valid_mask[rows, cols]
            & np.isfinite(values)
        )

        safe_values = np.where(
            neighbor_valid,
            values,
            0.0,
        )

        sampled_values += weights * safe_values

        support += weights * neighbor_valid

        all_neighbors_valid &= neighbor_valid

    # 6. Determine valid samples

    if require_all_neighbors:

        valid_samples = (
            inside
            & all_neighbors_valid
        )

    else:

        valid_samples = (
            inside
            & (support >= 1.0 - 1e-8)
        )

    # 7. Fill invalid samples

    sampled_values = np.where(
        valid_samples,
        sampled_values,
        fill_value,
    )

    return sampled_values, valid_samples