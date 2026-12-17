from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SEMData:
    """
    Container for SEM image data.

    Attributes:
        image: 2D SEM grayscale image.
        valid_mask: Mask indicating valid pixels.
        source_path: Original SEM file path.
        pixel_size_x: Physical pixel size along X, if known.
        pixel_size_y: Physical pixel size along Y, if known.
        intensity_unit: Unit of the original intensity values.
    """

    image: np.ndarray
    valid_mask: np.ndarray
    source_path: Path
    pixel_size_x: float | None = None
    pixel_size_y: float | None = None
    intensity_unit: str | None = None


def load_sem_csv(
    path: str | Path,
) -> SEMData:
    """
    Load an SEM grayscale image from a CSV file.

    The CSV file is expected to contain a 2D numeric matrix.

    Empty trailing columns are automatically removed.

    Original pixel intensity values are preserved.
    No normalization or image enhancement is performed.

    Args:
        path: Path to the SEM CSV file.

    Returns:
        SEMData containing the SEM image.
    """

    path = Path(path)

    # 1. Check whether the file exists
    if not path.is_file():
        raise FileNotFoundError(
            f"SEM CSV file not found: {path}"
        )

    # 2. Load CSV data
    try:
        image = np.genfromtxt(
            path,
            delimiter=",",
            dtype=np.float64,
            ndmin=2,
            encoding="utf-8-sig",
            autostrip=True,
            invalid_raise=True,
        )

    except (OSError, ValueError) as exc:
        raise ValueError(
            f"Cannot parse SEM CSV file: {path}"
        ) from exc

    # 3. Validate image dimensions
    if image.ndim != 2 or image.size == 0:
        raise ValueError(
            "SEM CSV must contain a non-empty 2D matrix."
        )

    # 4. Remove completely empty trailing columns
    while (
        image.shape[1] > 1
        and np.isnan(image[:, -1]).all()
    ):
        image = image[:, :-1]

    # 5. Check image size
    if image.shape[0] < 2 or image.shape[1] < 2:
        raise ValueError(
            "SEM image must be at least 2 x 2 pixels."
        )

    # 6. Generate valid pixel mask
    valid_mask = np.isfinite(image)

    if not valid_mask.any():
        raise ValueError(
            "SEM CSV contains no valid pixel values."
        )

    # 7. Return SEM data
    return SEMData(
        image=image,
        valid_mask=valid_mask,
        source_path=path.resolve(),
    )