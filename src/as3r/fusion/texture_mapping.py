from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from as3r.io.afm import AFMData
from as3r.io.sem import SEMData

from as3r.reconstruction.height_map import (
    height_map_to_mesh,
)

@dataclass(frozen=True)
class TexturedSurfaceMesh:
    """
    Container for an AFM 3D surface with SEM texture.

    Attributes:
        vertices: 3D coordinates, shape (N, 3).
        faces: Triangle indices, shape (M, 3).
        colors: RGB vertex colors, shape (N, 3).
        sem_intensity: Original sampled SEM intensities.
        texture_coordinates: Corresponding SEM pixel coordinates.
        source_shape: Original AFM height-map shape.
        source_vertex_count: Number of original AFM mesh vertices.
        source_face_count: Number of original AFM mesh faces.
    """

    vertices: np.ndarray
    faces: np.ndarray
    colors: np.ndarray
    sem_intensity: np.ndarray
    texture_coordinates: np.ndarray

    source_shape: tuple[int, int]

    source_vertex_count: int
    source_face_count: int


def map_sem_texture_to_afm(
    afm: AFMData,
    sem: SEMData,
    afm_to_sem_transform: np.ndarray,
    *,
    intensity_percentiles: tuple[float, float] = (1.0, 99.0),
) -> TexturedSurfaceMesh:
    """
    Map SEM grayscale information onto an AFM 3D surface.

    The AFM image provides the 3D geometry.

    The SEM image provides grayscale vertex colors.

    The affine transformation maps AFM pixel coordinates
    to SEM pixel coordinates.

    AFM height values and physical coordinates are preserved.

    Vertices outside the valid SEM region are excluded.
    Faces containing excluded vertices are also removed.

    Args:
        afm: Original AFM data.
        sem: Original SEM data.
        afm_to_sem_transform: 2x3 affine transformation matrix.
        intensity_percentiles: Percentiles used for RGB display scaling.

    Returns:
        TexturedSurfaceMesh.
    """

    # ==========================================
    # 1. Validate input data
    # ==========================================

    transform = np.asarray(
        afm_to_sem_transform,
        dtype=np.float64,
    )

    if transform.shape != (2, 3):
        raise ValueError(
            "Affine transformation must have shape (2, 3)."
        )

    if not np.isfinite(transform).all():
        raise ValueError(
            "Transformation matrix contains invalid values."
        )

    if abs(np.linalg.det(transform[:, :2])) < 1e-12:
        raise ValueError(
            "Affine transformation is singular."
        )

    sem_image = np.asarray(
        sem.image,
        dtype=np.float64,
    )

    sem_valid_mask = (
        np.asarray(sem.valid_mask, dtype=bool)
        & np.isfinite(sem_image)
    )

    if sem_image.ndim != 2:
        raise ValueError(
            "SEM image must be a 2D grayscale image."
        )

    if sem_valid_mask.shape != sem_image.shape:
        raise ValueError(
            "SEM valid mask shape does not match SEM image."
        )

    if not sem_valid_mask.any():
        raise ValueError(
            "SEM image contains no valid pixels."
        )

    low_percentile, high_percentile = intensity_percentiles

    if not (
        0 <= low_percentile < high_percentile <= 100
    ):
        raise ValueError(
            "Invalid intensity percentiles."
        )

    # ==========================================
    # 2. Generate original AFM surface mesh
    # ==========================================

    mesh = height_map_to_mesh(afm)

    vertices = mesh.vertices

    faces = mesh.faces

    source_vertex_count = len(vertices)

    source_face_count = len(faces)

    # ==========================================
    # 3. Get original AFM pixel coordinates
    # ==========================================

    afm_valid_mask = (
        np.asarray(afm.valid_mask, dtype=bool)
        & np.isfinite(afm.height_map)
    )

    rows, cols = np.nonzero(
        afm_valid_mask
    )

    if len(rows) != source_vertex_count:
        raise RuntimeError(
            "AFM vertex count does not match valid pixel count."
        )

    # IMPORTANT:
    # Registration coordinates use pixel indices.
    #
    # x = column index
    # y = row index
    #
    # They are not physical AFM coordinates.

    afm_pixel_coordinates = np.column_stack([
        cols,
        rows,
        np.ones(len(rows)),
    ])

    # ==========================================
    # 4. Transform AFM pixels into SEM coordinates
    # ==========================================

    sem_coordinates = (
        afm_pixel_coordinates @ transform.T
    )

    sem_x = sem_coordinates[:, 0]

    sem_y = sem_coordinates[:, 1]

    # ==========================================
    # 5. Sample SEM grayscale intensities
    # ==========================================

    sampled_intensity, texture_valid_mask = (
        _bilinear_sample(
            image=sem_image,
            valid_mask=sem_valid_mask,
            x=sem_x,
            y=sem_y,
        )
    )

    if texture_valid_mask.sum() < 3:
        raise ValueError(
            "Insufficient AFM vertices overlap valid SEM pixels."
        )

    # ==========================================
    # 6. Convert SEM intensities to RGB
    # ==========================================

    valid_sem_values = sem_image[
        sem_valid_mask
    ]

    intensity_low, intensity_high = np.percentile(
        valid_sem_values,
        [
            low_percentile,
            high_percentile,
        ],
    )

    if intensity_high > intensity_low:

        normalized_intensity = np.clip(
            (
                sampled_intensity[texture_valid_mask]
                - intensity_low
            )
            / (
                intensity_high - intensity_low
            ),
            0,
            1,
        )

    else:

        normalized_intensity = np.zeros(
            texture_valid_mask.sum(),
            dtype=np.float64,
        )

    gray_values = np.rint(
        normalized_intensity * 255
    ).astype(np.uint8)

    colors = np.repeat(
        gray_values[:, None],
        3,
        axis=1,
    )

    # ==========================================
    # 7. Keep vertices with valid SEM texture
    # ==========================================

    textured_vertices = vertices[
        texture_valid_mask
    ]

    textured_intensity = sampled_intensity[
        texture_valid_mask
    ]

    textured_coordinates = sem_coordinates[
        texture_valid_mask
    ]

    # ==========================================
    # 8. Filter invalid faces
    # ==========================================

    valid_faces = texture_valid_mask[
        faces
    ].all(axis=1)

    filtered_faces = faces[
        valid_faces
    ]

    if len(filtered_faces) == 0:
        raise ValueError(
            "No valid triangular faces remain after texture mapping."
        )

    # ==========================================
    # 9. Remap vertex indices
    # ==========================================

    vertex_remap = np.full(
        source_vertex_count,
        -1,
        dtype=np.int64,
    )

    vertex_remap[texture_valid_mask] = np.arange(
        texture_valid_mask.sum(),
        dtype=np.int64,
    )

    textured_faces = vertex_remap[
        filtered_faces
    ]

    # ==========================================
    # 10. Return textured surface
    # ==========================================

    return TexturedSurfaceMesh(
        vertices=textured_vertices,
        faces=textured_faces,
        colors=colors,
        sem_intensity=textured_intensity,
        texture_coordinates=textured_coordinates,
        source_shape=afm.height_map.shape,
        source_vertex_count=source_vertex_count,
        source_face_count=source_face_count,
    )


def _bilinear_sample(
    image: np.ndarray,
    valid_mask: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sample a 2D image using bilinear interpolation.

    Coordinates follow the convention:

        x = column
        y = row

    All four neighboring pixels must be valid.

    Returns:
        sampled_values: Interpolated image values.
        valid_samples: Valid sampling mask.
    """

    height, width = image.shape

    x = np.asarray(
        x,
        dtype=np.float64,
    )

    y = np.asarray(
        y,
        dtype=np.float64,
    )

    # ==========================================
    # 1. Check coordinate boundaries
    # ==========================================

    inside = (
        np.isfinite(x)
        & np.isfinite(y)
        & (x >= 0)
        & (x <= width - 1)
        & (y >= 0)
        & (y <= height - 1)
    )

    # Replace invalid coordinates temporarily
    # to make array indexing safe.

    safe_x = np.where(
        np.isfinite(x),
        x,
        0,
    )

    safe_y = np.where(
        np.isfinite(y),
        y,
        0,
    )

    safe_x = np.clip(
        safe_x,
        0,
        width - 1,
    )

    safe_y = np.clip(
        safe_y,
        0,
        height - 1,
    )

    # ==========================================
    # 2. Find four neighboring pixels
    # ==========================================

    x0 = np.floor(
        safe_x
    ).astype(np.int64)

    y0 = np.floor(
        safe_y
    ).astype(np.int64)

    x1 = np.minimum(
        x0 + 1,
        width - 1,
    )

    y1 = np.minimum(
        y0 + 1,
        height - 1,
    )

    # ==========================================
    # 3. Check neighboring pixels
    # ==========================================

    valid_samples = (
        inside
        & valid_mask[y0, x0]
        & valid_mask[y0, x1]
        & valid_mask[y1, x0]
        & valid_mask[y1, x1]
    )

    # ==========================================
    # 4. Calculate interpolation weights
    # ==========================================

    dx = safe_x - x0

    dy = safe_y - y0

    # ==========================================
    # 5. Get four neighboring intensities
    # ==========================================

    i00 = image[y0, x0]

    i01 = image[y0, x1]

    i10 = image[y1, x0]

    i11 = image[y1, x1]

    # ==========================================
    # 6. Bilinear interpolation
    # ==========================================

    sampled_values = np.full(
        len(x),
        np.nan,
        dtype=np.float64,
    )

    interpolated = (
        (1 - dx) * (1 - dy) * i00
        + dx * (1 - dy) * i01
        + (1 - dx) * dy * i10
        + dx * dy * i11
    )

    sampled_values[valid_samples] = (
        interpolated[valid_samples]
    )

    return sampled_values, valid_samples


def save_textured_mesh_ply(
    mesh: TexturedSurfaceMesh,
    path: str | Path,
    *,
    height_unit: str | None = None,
    lateral_unit: str | None = None,
) -> Path:
    """
    Save an SEM-textured AFM mesh in ASCII PLY format.

    Vertex properties include:

        x, y, z
        red, green, blue
        sem_intensity
        sem_x, sem_y

    Args:
        mesh: TexturedSurfaceMesh.
        path: Output PLY path.
        height_unit: Physical unit of AFM height.
        lateral_unit: Physical unit of AFM X/Y coordinates.

    Returns:
        Saved file path.
    """

    path = Path(path)

    vertices = np.asarray(
        mesh.vertices,
        dtype=np.float64,
    )

    faces = np.asarray(
        mesh.faces,
        dtype=np.int64,
    )

    colors = np.asarray(
        mesh.colors,
    )

    sem_intensity = np.asarray(
        mesh.sem_intensity,
        dtype=np.float64,
    )

    texture_coordinates = np.asarray(
        mesh.texture_coordinates,
        dtype=np.float64,
    )

    # ==========================================
    # 1. Validate mesh
    # ==========================================

    vertex_count = len(vertices)

    if vertices.shape != (vertex_count, 3):
        raise ValueError(
            "Vertices must have shape (N, 3)."
        )

    if colors.shape != (vertex_count, 3):
        raise ValueError(
            "Colors must have shape (N, 3)."
        )

    if sem_intensity.shape != (vertex_count,):
        raise ValueError(
            "SEM intensity count does not match vertices."
        )

    if texture_coordinates.shape != (vertex_count, 2):
        raise ValueError(
            "Texture coordinate shape is invalid."
        )

    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(
            "Faces must have shape (M, 3)."
        )

    if not np.isfinite(vertices).all():
        raise ValueError(
            "Mesh contains invalid vertex coordinates."
        )

    if not np.isfinite(sem_intensity).all():
        raise ValueError(
            "SEM intensity contains invalid values."
        )

    if not np.isfinite(texture_coordinates).all():
        raise ValueError(
            "Texture coordinates contain invalid values."
        )

    if (
        np.any(colors < 0)
        or np.any(colors > 255)
        or not np.issubdtype(colors.dtype, np.integer)
    ):
        raise ValueError(
            "RGB colors must be integers between 0 and 255."
        )

    if (
        np.any(faces < 0)
        or np.any(faces >= vertex_count)
    ):
        raise ValueError(
            "Mesh contains invalid face indices."
        )

    # ==========================================
    # 2. Create output directory
    # ==========================================

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ==========================================
    # 3. Prepare vertex data
    # ==========================================

    vertex_data = np.column_stack([
        vertices,
        colors,
        sem_intensity,
        texture_coordinates,
    ])

    # ==========================================
    # 4. Write PLY file
    # ==========================================

    with path.open(
        "w",
        encoding="ascii",
    ) as file:

        file.write("ply\n")

        file.write("format ascii 1.0\n")

        file.write("comment Generated by AS3R\n")

        file.write("comment geometry_source AFM\n")

        file.write("comment texture_source SEM\n")

        file.write(
            f"comment height_unit {height_unit or 'unknown'}\n"
        )

        file.write(
            f"comment lateral_unit {lateral_unit or 'unknown'}\n"
        )

        file.write(
            f"element vertex {len(vertices)}\n"
        )

        file.write("property double x\n")

        file.write("property double y\n")

        file.write("property double z\n")

        file.write("property uchar red\n")

        file.write("property uchar green\n")

        file.write("property uchar blue\n")

        file.write("property double sem_intensity\n")

        file.write("property double sem_x\n")

        file.write("property double sem_y\n")

        file.write(
            f"element face {len(faces)}\n"
        )

        file.write(
            "property list uchar int vertex_indices\n"
        )

        file.write("end_header\n")

        # Write vertices.

        np.savetxt(
            file,
            vertex_data,
            fmt=[
                "%.10g",
                "%.10g",
                "%.10g",
                "%d",
                "%d",
                "%d",
                "%.10g",
                "%.10g",
                "%.10g",
            ],
        )

        # Write triangular faces.

        face_data = np.column_stack([
            np.full(
                len(faces),
                3,
                dtype=np.int64,
            ),
            faces,
        ])

        np.savetxt(
            file,
            face_data,
            fmt="%d",
        )

    return path.resolve()