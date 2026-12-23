from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from as3r.io.sem import SEMData

from as3r.reconstruction.height_map import SurfaceMesh

from as3r.geometry.sampling import bilinear_sample

from as3r.geometry.transform import (
    validate_affine_transform,
    apply_affine_transform,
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


def map_sem_texture_to_mesh(
    mesh: SurfaceMesh,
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

    transform = validate_affine_transform(
        afm_to_sem_transform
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
    # 2. Extract AFM surface mesh
    # ==========================================

    vertices = mesh.vertices

    faces = mesh.faces

    source_vertex_count = len(vertices)

    source_face_count = len(faces)

    pixel_coordinates = mesh.pixel_coordinates

    if pixel_coordinates.shape != (source_vertex_count, 2):
        raise ValueError(
            "Pixel coordinates must have shape (N, 2) "
            "and match the number of mesh vertices."
        )

    # ==========================================
    # 3. Transform AFM pixels into SEM coordinates
    # ==========================================

    sem_x, sem_y = apply_affine_transform(
        transform=transform,
        x=pixel_coordinates[:, 0],
        y=pixel_coordinates[:, 1],
    )

    sem_coordinates = np.column_stack([
        sem_x,
        sem_y,
    ])

    # ==========================================
    # 5. Sample SEM grayscale intensities
    # ==========================================

    sampled_intensity, texture_valid_mask = (
        bilinear_sample(
            image=sem_image,
            valid_mask=sem_valid_mask,
            x=sem_x,
            y=sem_y,
            require_all_neighbors=True,
            fill_value=np.nan,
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
        source_shape=mesh.source_shape,
        source_vertex_count=source_vertex_count,
        source_face_count=source_face_count,
    )


