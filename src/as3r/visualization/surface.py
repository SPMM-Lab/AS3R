from __future__ import annotations

from pathlib import Path

import numpy as np

from matplotlib import colormaps
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.figure import Figure

from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from as3r.reconstruction.height_map import SurfaceMesh

from as3r.fusion.texture_mapping import TexturedSurfaceMesh


def _validate_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
):
    """
    Validate triangular mesh data.
    """

    vertices = np.asarray(
        vertices,
        dtype=np.float64,
    )

    faces = np.asarray(faces)

    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(
            "Vertices must have shape (N, 3)."
        )

    if len(vertices) == 0:
        raise ValueError(
            "Mesh contains no vertices."
        )

    if not np.isfinite(vertices).all():
        raise ValueError(
            "Mesh vertices contain invalid values."
        )

    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(
            "Faces must have shape (M, 3)."
        )

    if len(faces) == 0:
        raise ValueError(
            "Mesh contains no triangular faces."
        )

    if not np.issubdtype(faces.dtype, np.integer):
        raise TypeError(
            "Face indices must be integers."
        )

    faces = faces.astype(
        np.int64,
        copy=False,
    )

    if (
        np.any(faces < 0)
        or np.any(faces >= len(vertices))
    ):
        raise ValueError(
            "Mesh contains invalid face indices."
        )

    return vertices, faces


def _prepare_axes(
    ax,
    vertices: np.ndarray,
    *,
    title: str,
    height_unit: str | None,
    lateral_unit: str | None,
    elev: float,
    azim: float,
):
    """
    Configure 3D axes and viewing angle.
    """

    x = vertices[:, 0]
    y = vertices[:, 1]
    z = vertices[:, 2]

    ax.set_title(
        title,
        pad=20,
    )

    ax.set_xlabel(
        f"X ({lateral_unit or 'raw coordinates'})",
        labelpad=10,
    )

    ax.set_ylabel(
        f"Y ({lateral_unit or 'raw coordinates'})",
        labelpad=10,
    )

    ax.set_zlabel(
        f"Height ({height_unit or 'raw units'})",
        labelpad=10,
    )

    ax.set_xlim(
        x.min(),
        x.max(),
    )

    ax.set_ylim(
        y.min(),
        y.max(),
    )

    ax.set_zlim(
        z.min(),
        z.max(),
    )

    # Keep the displayed axis proportions
    # consistent with the coordinate ranges.

    axis_ranges = np.ptp(
        vertices,
        axis=0,
    )

    axis_ranges = np.maximum(
        axis_ranges,
        1e-12,
    )

    ax.set_box_aspect(
        axis_ranges,
    )

    # Set observation angle.

    ax.view_init(
        elev=elev,
        azim=azim,
    )

    ax.grid(True)


def save_afm_surface_png(
    mesh: SurfaceMesh,
    path: str | Path,
    *,
    title: str = "AFM 3D Surface",
    height_unit: str | None = None,
    lateral_unit: str | None = None,
    cmap: str = "viridis",
    elev: float = 30,
    azim: float = -60,
    dpi: int = 200,
) -> Path:
    """
    Save an AFM 3D surface visualization.

    Triangle colors represent AFM height values.

    Args:
        mesh: Original AFM surface mesh.
        path: Output PNG path.
        title: Figure title.
        height_unit: Physical height unit.
        lateral_unit: Physical lateral coordinate unit.
        cmap: Matplotlib colormap.
        elev: Viewing elevation angle.
        azim: Viewing azimuth angle.
        dpi: Image resolution.

    Returns:
        Saved PNG path.
    """

    # 1. Validate mesh.

    vertices, faces = _validate_mesh(
        mesh.vertices,
        mesh.faces,
    )

    # 2. Extract triangle coordinates.

    triangles = vertices[faces]

    # 3. Calculate mean height of each triangle.

    face_heights = np.mean(
        triangles[:, :, 2],
        axis=1,
    )

    height_min = float(
        vertices[:, 2].min()
    )

    height_max = float(
        vertices[:, 2].max()
    )

    if height_min == height_max:

        height_min -= 0.5
        height_max += 0.5

    norm = Normalize(
        vmin=height_min,
        vmax=height_max,
    )

    color_map = colormaps[cmap]

    face_colors = color_map(
        norm(face_heights)
    )

    # 4. Create figure.

    fig = Figure(
        figsize=(11, 9),
        dpi=dpi,
    )

    ax = fig.add_subplot(
        111,
        projection="3d",
    )

    # 5. Create triangular surface.

    collection = Poly3DCollection(
        triangles,
        facecolors=face_colors,
        edgecolors="none",
        linewidths=0,
        antialiased=False,
    )

    ax.add_collection3d(
        collection
    )

    # 6. Configure axes.

    _prepare_axes(
        ax,
        vertices,
        title=title,
        height_unit=height_unit,
        lateral_unit=lateral_unit,
        elev=elev,
        azim=azim,
    )

    # 7. Add height colorbar.

    scalar_map = ScalarMappable(
        norm=norm,
        cmap=color_map,
    )

    scalar_map.set_array(
        vertices[:, 2]
    )

    fig.colorbar(
        scalar_map,
        ax=ax,
        shrink=0.65,
        pad=0.12,
        label=f"AFM Height ({height_unit or 'raw units'})",
    )

    fig.tight_layout()

    # 8. Save image.

    path = Path(path)

    if path.suffix.lower() != ".png":
        path = path.with_suffix(".png")

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        path,
        dpi=dpi,
        bbox_inches="tight",
    )

    fig.clear()

    return path.resolve()


def save_textured_surface_png(
    mesh: TexturedSurfaceMesh,
    path: str | Path,
    *,
    title: str = "AFM-SEM Textured 3D Surface",
    height_unit: str | None = None,
    lateral_unit: str | None = None,
    elev: float = 30,
    azim: float = -60,
    dpi: int = 200,
) -> Path:
    """
    Save an AFM 3D surface with SEM grayscale texture.

    Geometry comes from AFM.

    Triangle colors come from SEM.

    Args:
        mesh: Textured AFM surface mesh.
        path: Output PNG path.
        title: Figure title.
        height_unit: Physical height unit.
        lateral_unit: Physical lateral coordinate unit.
        elev: Viewing elevation angle.
        azim: Viewing azimuth angle.
        dpi: Image resolution.

    Returns:
        Saved PNG path.
    """

    # 1. Validate mesh.

    vertices, faces = _validate_mesh(
        mesh.vertices,
        mesh.faces,
    )

    colors = np.asarray(
        mesh.colors,
    )

    if colors.shape != (len(vertices), 3):
        raise ValueError(
            "RGB colors must have shape (N, 3)."
        )

    if not np.issubdtype(
        colors.dtype,
        np.integer,
    ):
        raise TypeError(
            "RGB colors must contain integers."
        )

    if (
        np.any(colors < 0)
        or np.any(colors > 255)
    ):
        raise ValueError(
            "RGB values must be between 0 and 255."
        )

    # 2. Get triangle coordinates.

    triangles = vertices[faces]

    # 3. Calculate mean RGB color of each triangle.

    face_colors = np.mean(
        colors[faces].astype(np.float64),
        axis=1,
    ) / 255.0

    # 4. Create figure.

    fig = Figure(
        figsize=(11, 9),
        dpi=dpi,
    )

    ax = fig.add_subplot(
        111,
        projection="3d",
    )

    # 5. Draw textured mesh.

    collection = Poly3DCollection(
        triangles,
        facecolors=face_colors,
        edgecolors="none",
        linewidths=0,
        antialiased=False,
    )

    ax.add_collection3d(
        collection
    )

    # 6. Configure axes.

    _prepare_axes(
        ax,
        vertices,
        title=title,
        height_unit=height_unit,
        lateral_unit=lateral_unit,
        elev=elev,
        azim=azim,
    )

    # 7. Add SEM grayscale colorbar.

    gray_map = colormaps["gray"]

    gray_norm = Normalize(
        vmin=0,
        vmax=255,
    )

    scalar_map = ScalarMappable(
        norm=gray_norm,
        cmap=gray_map,
    )

    scalar_map.set_array(
        colors[:, 0]
    )

    fig.colorbar(
        scalar_map,
        ax=ax,
        shrink=0.65,
        pad=0.12,
        label="SEM Display Intensity (0-255)",
    )

    fig.tight_layout()

    # 8. Save image.

    path = Path(path)

    if path.suffix.lower() != ".png":
        path = path.with_suffix(".png")

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        path,
        dpi=dpi,
        bbox_inches="tight",
    )

    fig.clear()

    return path.resolve()