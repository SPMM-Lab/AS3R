from __future__ import annotations

from dataclasses import replace
from typing import Literal

import numpy as np

from as3r.io.afm import AFMData


def select_afm_region(
    afm: AFMData,
    region: Literal["first", "last", "all"] = "all",
) -> AFMData:
    """
    Select a region from an AFM height map.

    Args:
        afm: Original AFM data.
        region: Region to retain.
            first: First half along the Y axis.
            last: Second half along the Y axis.
            all: Complete AFM height map.
        scan_direction: Physical scan direction of the selected half,
            if known.

    Returns:
        AFMData containing the selected region.
    """

    if region not in ("first", "last", "all"):
        raise ValueError(
            "region must be 'first', 'last', or 'all'."
        )

    if region == "all":
        return afm

    height = afm.height_map.shape[0]

    if height < 4 or height % 2 != 0:
        raise ValueError(
            "The AFM height map must contain an even number "
            "of rows and at least four rows to split into halves."
        )

    split_index = height // 2

    if region == "first":
        rows = slice(0, split_index)
    else:
        rows = slice(split_index, None)

    height_map = afm.height_map[rows, :].copy()
    y_coordinates = afm.y_coordinates[rows].copy()
    valid_mask = afm.valid_mask[rows, :].copy()

    if not np.any(valid_mask & np.isfinite(height_map)):
        raise ValueError(
            "The selected AFM region contains no valid measurements."
        )

    return replace(
        afm,
        height_map=height_map,
        y_coordinates=y_coordinates,
        valid_mask=valid_mask,
    )