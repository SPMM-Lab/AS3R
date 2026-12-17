from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class AFMData:
    """
    Container for AFM height-map data.

    Attributes:
        x_coordinates: Original X coordinates.
        y_coordinates: Original Y coordinates.
        height_map: 2D AFM height map.
        valid_mask: Mask indicating valid height measurements.
        source_path: Original data file path.
        height_unit: Physical unit of height, if known.
        scan_direction: Scan direction represented by the data.
    """

    x_coordinates: np.ndarray
    y_coordinates: np.ndarray
    height_map: np.ndarray
    valid_mask: np.ndarray
    source_path: Path
    height_unit: str | None = None
    scan_direction: str = "trace"


def load_afm_xyz(
    path: str | Path,
    *,
    forward_scan_only: bool = True,
    forward_scan_half: Literal["first", "last"] = "first",
) -> AFMData:
    """
    Load AFM data from a three-column XYZ text file.

    The expected columns are:
        X coordinate, Y coordinate, Z height.

    For the current dataset, the Y direction contains two
    consecutive scan regions:

        First half: Forward scan (Trace).
        Second half: Backward scan (Retrace).

    Args:
        path: Path to the AFM TXT file.
        forward_scan_only: Whether to retain only forward scan.
        forward_scan_half: Which half contains forward scan.

    Returns:
        AFMData containing the reconstructed height map.
    """

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"AFM file not found: {path}"
        )

    # 1. Load XYZ data
    try:
        raw_data = np.loadtxt(
            path,
            dtype=np.float64,
            ndmin=2,
        )
    except ValueError as exc:
        raise ValueError(
            f"Cannot parse AFM XYZ file: {path}"
        ) from exc

    # 2. Validate data dimensions
    if raw_data.shape[1] != 3:
        raise ValueError(
            "AFM XYZ file must contain exactly three columns: "
            "X, Y, Z."
        )

    if not np.isfinite(raw_data[:, :2]).all():
        raise ValueError(
            "X and Y coordinates must contain finite values."
        )

    if not np.isfinite(raw_data[:, 2]).any():
        raise ValueError(
            "AFM data contains no valid height measurements."
        )

    # 3. Extract unique coordinates
    x_coordinates = np.unique(raw_data[:, 0])
    y_coordinates = np.unique(raw_data[:, 1])

    if len(x_coordinates) < 2 or len(y_coordinates) < 2:
        raise ValueError(
            "AFM data must contain at least two X and Y coordinates."
        )

    # 4. Check coordinate spacing
    if not _is_uniformly_spaced(x_coordinates):
        raise ValueError(
            "X coordinates are not uniformly spaced."
        )

    if not _is_uniformly_spaced(y_coordinates):
        raise ValueError(
            "Y coordinates are not uniformly spaced."
        )

    # 5. Convert coordinates into array indices
    x_indices = np.searchsorted(
        x_coordinates,
        raw_data[:, 0],
    )

    y_indices = np.searchsorted(
        y_coordinates,
        raw_data[:, 1],
    )

    height_map = np.full(
        (len(y_coordinates), len(x_coordinates)),
        np.nan,
        dtype=np.float64,
    )

    observed = np.zeros(
        height_map.shape,
        dtype=bool,
    )

    # 6. Check duplicate coordinate pairs
    if np.unique(
        np.column_stack((y_indices, x_indices)),
        axis=0,
    ).shape[0] != len(raw_data):
        raise ValueError(
            "Duplicate X-Y coordinate pairs were found."
        )

    # 7. Reconstruct 2D height map
    height_map[y_indices, x_indices] = raw_data[:, 2]
    observed[y_indices, x_indices] = True

    valid_mask = observed & np.isfinite(height_map)

    # 8. Extract forward scan
    scan_direction = "combined"

    if forward_scan_only:

        if len(y_coordinates) % 2 != 0:
            raise ValueError(
                "Y dimension must be even to split "
                "forward and backward scans."
            )

        split_index = len(y_coordinates) // 2

        if forward_scan_half == "first":

            height_map = height_map[:split_index, :]
            y_coordinates = y_coordinates[:split_index]
            valid_mask = valid_mask[:split_index, :]

        elif forward_scan_half == "last":

            height_map = height_map[split_index:, :]
            y_coordinates = y_coordinates[split_index:]

            valid_mask = valid_mask[split_index:, :]

        else:
            raise ValueError(
                "forward_scan_half must be 'first' or 'last'."
            )

        scan_direction = "trace"

    return AFMData(
        x_coordinates=x_coordinates,
        y_coordinates=y_coordinates,
        height_map=height_map,
        valid_mask=valid_mask,
        source_path=path.resolve(),
        height_unit=None,
        scan_direction=scan_direction,
    )


def _is_uniformly_spaced(
    coordinates: np.ndarray,
) -> bool:
    """
    Check whether coordinates have approximately uniform spacing.
    """

    differences = np.diff(coordinates)

    return bool(
        np.all(differences > 0)
        and np.allclose(
            differences,
            differences[0],
            rtol=1e-6,
            atol=1e-9,
        )
    )