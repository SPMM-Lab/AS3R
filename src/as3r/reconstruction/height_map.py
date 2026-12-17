from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from as3r.io.afm import AFMData


@dataclass(frozen=True)
class SurfaceMesh:
    """
    Container for a 3D surface meshs.

    Attributes:
        vertices: 3D vertex coordinates, shape (N, 3).
        faces: Triangle indices, shape (M, 3).
        source_shape: Original AFM height-map shape.
    """

    vertices: np.ndarray
    faces: np.ndarray
    source_shape: tuple[int, int]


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
        afm: AFMData containing the original height map.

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

    x_grid, y_grid = np.meshgrid(
        x_coordinates,
        y_coordinates,
        indexing="xy",
    )

    vertices = np.column_stack([
        x_grid[valid_mask],
        y_grid[valid_mask],
        height_map[valid_mask],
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
    )


def save_mesh_ply(
    mesh: SurfaceMesh,
    path: str | Path,
    *,
    height_unit: str | None = None,
    lateral_unit: str | None = None,
) -> Path:
    """
    Save a triangular surface mesh in ASCII PLY format.

    Args:
        mesh: SurfaceMesh.
        path: Output PLY file path.
        height_unit: Physical unit of height, if known.
        lateral_unit: Physical unit of X/Y coordinates, if known.

    Returns:
        Path to the saved PLY file.
    """

    path = Path(path)

    if (
        mesh.vertices.ndim != 2
        or mesh.vertices.shape[1] != 3
    ):
        raise ValueError(
            "Vertices must have shape (N, 3)."
        )

    if (
        mesh.faces.ndim != 2
        or mesh.faces.shape[1] != 3
    ):
        raise ValueError(
            "Faces must have shape (M, 3)."
        )

    if not np.isfinite(mesh.vertices).all():
        raise ValueError(
            "Mesh vertices contain invalid values."
        )

    if (
        np.any(mesh.faces < 0)
        or np.any(mesh.faces >= len(mesh.vertices))
    ):
        raise ValueError(
            "Mesh contains invalid face indices."
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ==========================================
    # 1. Write PLY header
    # ==========================================

    with path.open(
        "w",
        encoding="ascii",
    ) as file:

        file.write("ply\n")
        file.write("format ascii 1.0\n")

        file.write("comment Generated by AS3R\n")

        file.write(
            f"comment height_unit "
            f"{height_unit or 'unknown'}\n"
        )

        file.write(
            f"comment lateral_unit "
            f"{lateral_unit or 'unknown'}\n"
        )

        file.write(
            f"element vertex {len(mesh.vertices)}\n"
        )

        file.write("property double x\n")
        file.write("property double y\n")
        file.write("property double z\n")
        file.write("property double height\n")

        file.write(
            f"element face {len(mesh.faces)}\n"
        )

        file.write(
            "property list uchar int vertex_indices\n"
        )

        file.write("end_header\n")

        # ==========================================
        # 2. Write vertices
        # ==========================================

        vertex_data = np.column_stack([
            mesh.vertices,
            mesh.vertices[:, 2],
        ])

        np.savetxt(
            file,
            vertex_data,
            fmt="%.10g",
        )

        # ==========================================
        # 3. Write triangular faces
        # ==========================================

        face_data = np.column_stack([
            np.full(
                len(mesh.faces),
                3,
                dtype=np.int64,
            ),
            mesh.faces,
        ])

        np.savetxt(
            file,
            face_data,
            fmt="%d",
        )

    return path.resolve()