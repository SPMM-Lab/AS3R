from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from as3r.io.afm import AFMData


@dataclass(frozen=True)
class SurfaceMesh:
    """
    Container for a 3D triangular surface mesh.

    Attributes:
        vertices: 3D vertex coordinates, shape (N, 3).
        faces: Triangle indices, shape (M, 3).
        source_shape: Source height-map shape (H, W).
        pixel_coordinates: Source pixel coordinates (x, y),
            shape (N, 2).
    """

    vertices: np.ndarray
    faces: np.ndarray
    source_shape: tuple[int, int]
    pixel_coordinates: np.ndarray


def height_map_to_mesh(
    afm: AFMData,
) -> SurfaceMesh:
    """
    Convert an AFM height map into a triangular surface mesh.

    Each valid AFM pixel becomes a 3D vertex:

        vertex = (x, y, height)

    Each valid grid cell is divided into two triangles.

    Cells containing invalid pixels are excluded.

    Args:
        afm: AFMData containing the source height map.

    Returns:
        SurfaceMesh containing vertices and triangular faces.
    """

    # ==========================================
    # 1. Extract AFM data
    # ==========================================

    height_map = np.asarray(
        afm.height_map,
        dtype=np.float64,
    )

    x_coordinates = np.asarray(
        afm.x_coordinates,
        dtype=np.float64,
    )

    y_coordinates = np.asarray(
        afm.y_coordinates,
        dtype=np.float64,
    )

    valid_mask = np.asarray(
        afm.valid_mask,
        dtype=bool,
    )

    # ==========================================
    # 2. Validate dimensions
    # ==========================================

    if height_map.ndim != 2:
        raise ValueError(
            "AFM height map must be a 2D array."
        )

    height, width = height_map.shape

    if valid_mask.shape != height_map.shape:
        raise ValueError(
            "AFM valid mask shape does not match "
            "height map shape."
        )

    if len(x_coordinates) != width:
        raise ValueError(
            "X coordinate length does not match "
            "height map width."
        )

    if len(y_coordinates) != height:
        raise ValueError(
            "Y coordinate length does not match "
            "height map height."
        )

    if height < 2 or width < 2:
        raise ValueError(
            "AFM height map must be at least 2 x 2."
        )

    if (
        not np.isfinite(x_coordinates).all()
        or not np.isfinite(y_coordinates).all()
    ):
        raise ValueError(
            "AFM coordinates contain invalid values."
        )

    if (
        np.any(np.diff(x_coordinates) <= 0)
        or np.any(np.diff(y_coordinates) <= 0)
    ):
        raise ValueError(
            "AFM coordinates must be strictly increasing."
        )

    # ==========================================
    # 3. Generate valid pixel mask
    # ==========================================

    valid_mask = (
        valid_mask
        & np.isfinite(height_map)
    )

    if not valid_mask.any():
        raise ValueError(
            "AFM height map contains no valid pixels."
        )

    # ==========================================
    # 4. Generate 3D coordinates
    # ==========================================

    rows, cols = np.nonzero(valid_mask)

    pixel_coordinates = np.column_stack([
        cols,
        rows,
    ])

    vertices = np.column_stack([
        x_coordinates[cols],
        y_coordinates[rows],
        height_map[rows, cols],
    ])

    # ==========================================
    # 5. Generate vertex index map
    # ==========================================

    vertex_indices = np.full(
        height_map.shape,
        -1,
        dtype=np.int64,
    )

    vertex_indices[valid_mask] = np.arange(
        valid_mask.sum(),
        dtype=np.int64,
    )

    # ==========================================
    # 6. Generate triangular faces
    # ==========================================

    v00 = vertex_indices[:-1, :-1]
    v01 = vertex_indices[:-1, 1:]

    v10 = vertex_indices[1:, :-1]
    v11 = vertex_indices[1:, 1:]

    # A cell is valid only when all four
    # corner vertices are valid.

    valid_cells = (
        (v00 >= 0)
        & (v01 >= 0)
        & (v10 >= 0)
        & (v11 >= 0)
    )

    # First triangle
    faces_1 = np.column_stack([
        v00[valid_cells],
        v01[valid_cells],
        v11[valid_cells],
    ])

    # Second triangle
    faces_2 = np.column_stack([
        v00[valid_cells],
        v11[valid_cells],
        v10[valid_cells],
    ])

    faces = np.concatenate([
        faces_1,
        faces_2,
    ], axis=0)

    if len(faces) == 0:
        raise ValueError(
            "No valid triangular faces could be generated."
        )

    # ==========================================
    # 7. Return surface mesh
    # ==========================================

    return SurfaceMesh(
        vertices=vertices,
        faces=faces,
        source_shape=height_map.shape,
        pixel_coordinates=pixel_coordinates,
    )


