# 3D Surface Visualization

## 1. Overview

AS3R provides visualization functions for displaying AFM-derived 3D surface meshes and AFM–SEM fused surface meshes.

The module supports two visualization modes:

1. AFM surface visualization, where triangle colors represent AFM height values.
2. AFM–SEM textured surface visualization, where triangle colors are derived from SEM grayscale information.

Both functions generate static 3D surface figures and export them as PNG images.

**Implementation:** `src/as3r/visualization/surface.py`

**Category:** Visualization

**Library:** Matplotlib

## 2. Motivation

Three-dimensional surface meshes provide an explicit geometric representation of AFM measurements.

However, numerical mesh data are not always convenient for visual inspection.

AS3R provides visualization functions to:

- Display AFM surface geometry.
- Represent height variations using color maps.
- Display SEM grayscale information on AFM-derived surfaces.
- Export publication-ready PNG figures.
- Provide coordinate axes and colorbars for interpretation.

The visualization module does not modify the original mesh geometry or perform additional reconstruction.

## 3. Mesh Validation

### 3.1 _validate_mesh()

The `_validate_mesh()` function checks the structural validity of triangular mesh data.

The expected input formats are:

\[
V\in\mathbb{R}^{N\times3}
\]

\[
F\in\mathbb{Z}^{M\times3}
\]

where:

- \(V\): Vertex coordinates.
- \(F\): Triangle vertex indices.

The validation includes:

- Vertex array dimensionality.
- Non-empty vertex data.
- Finite vertex coordinates.
- Face array dimensionality.
- Non-empty triangular faces.
- Integer face indices.
- Valid face index ranges.

The function returns validated NumPy arrays.

## 4. 3D Axis Configuration

### 4.1 _prepare_axes()

The `_prepare_axes()` function configures the 3D plotting environment.

Its responsibilities include:

- Setting the figure title.
- Configuring X, Y, and Z axis labels.
- Setting coordinate limits.
- Calculating axis ranges.
- Configuring the 3D box aspect ratio.
- Setting the observation angle.
- Enabling coordinate grid lines.

The axis aspect ratio is calculated from the numerical coordinate ranges:

\[
Aspect=
(R_x,R_y,R_z)
\]

where:

\[
R_x=x_{\max}-x_{\min}
\]

\[
R_y=y_{\max}-y_{\min}
\]

\[
R_z=z_{\max}-z_{\min}
\]

This preserves the relative numerical coordinate ranges in the displayed 3D box.

The implementation does not automatically convert different physical units into a common unit.

## 5. AFM Surface Visualization

### 5.1 save_afm_surface_png()

The `save_afm_surface_png()` function visualizes an AFM triangular mesh.

**Input:** `SurfaceMesh`

**Output:** PNG image

### 5.2 Triangle Height Calculation

The 3D coordinates of each triangular face are extracted from the vertex and face arrays.

The mean height of each triangle is calculated as:

\[
h_i=
\frac{z_{i,1}+z_{i,2}+z_{i,3}}{3}
\]

This value determines the color assigned to the corresponding triangular face.

### 5.3 Height Normalization

The minimum and maximum vertex heights define the normalization range.

\[
h_{norm}=
\frac{h-h_{\min}}
{h_{\max}-h_{\min}}
\]

The implementation uses Matplotlib's `Normalize` class.

When all vertex heights are identical, the normalization range is expanded to avoid a zero-width interval.

### 5.4 Colormap Mapping

The normalized triangle heights are mapped to colors using a Matplotlib colormap.

The default colormap is `viridis`.

Each triangular face receives one color based on its mean vertex height.

The colors represent AFM height variations rather than SEM texture information.

### 5.5 3D Rendering

The triangular surface is rendered using Matplotlib's `Poly3DCollection`.

Triangle coordinates and face colors are provided to the collection.

Triangle edges are disabled to produce a continuous-looking surface.

A height colorbar is added to explain the relationship between displayed colors and AFM height values.

## 6. AFM–SEM Surface Visualization

### 6.1 save_textured_surface_png()

The `save_textured_surface_png()` function visualizes a `TexturedSurfaceMesh`.

**Input:** `TexturedSurfaceMesh`

**Output:** PNG image

The geometry is provided by AFM, while the display colors are derived from SEM grayscale information.

### 6.2 RGB Color Validation

The function checks that the RGB color array satisfies:

\[
C\in\mathbb{Z}^{N\times3}
\]

All color values must lie within:

\[
0\leq C_{i,j}\leq255
\]

### 6.3 Triangle Color Calculation

The RGB color of each triangular face is calculated by averaging its three vertex colors:

\[
C_{face}=
\frac{C_1+C_2+C_3}{3}
\]

The resulting RGB values are converted to the range [0, 1] for Matplotlib rendering.

Each triangular face receives a single average color.

The implementation does not perform per-pixel texture interpolation within each triangle.

### 6.4 SEM Grayscale Colorbar

The visualization uses Matplotlib's grayscale colormap.

The normalization range is:

\[
[0,255]
\]

The first RGB channel is used to generate the colorbar.

This is appropriate for the current grayscale texture representation, where all three RGB channels contain identical values.

The colorbar represents display intensity rather than calibrated SEM acquisition units.

## 7. Figure Export

Both visualization functions export static PNG images.

The main export parameters include:

| Parameter | Default | Description |
|---|---:|---|
| `dpi` | 200 | Output image resolution |
| `figsize` | 11 × 9 | Figure dimensions in inches |
| `elev` | 30 | Vertical viewing angle |
| `azim` | -60 | Horizontal viewing angle |

The output directory is created automatically if it does not exist.

If the supplied output path does not end with `.png`, the extension is replaced with `.png`.

The functions return the absolute path of the saved image.

## 8. Usage Examples

### 8.1 Visualizing an AFM Surface

```python
from as3r.io.afm import load_afm_xyz

from as3r.reconstruction.height_map import (
    height_map_to_mesh,
)

from as3r.visualization.surface import (
    save_afm_surface_png,
)

# Load AFM data.
afm = load_afm_xyz(
    "path/to/afm_data.txt"
)

# Generate a triangular surface mesh.
mesh = height_map_to_mesh(afm)

# Save the AFM surface visualization.
output_path = save_afm_surface_png(
    mesh,
    "outputs/afm_surface.png",
    height_unit="nm",
    lateral_unit="um",
)

print("Saved:", output_path)
```

### 8.2 Visualizing an AFM–SEM Fused Surface

```python
from as3r.visualization.surface import (
    save_textured_surface_png,
)

output_path = save_textured_surface_png(
    textured_mesh,
    "outputs/afm_sem_surface.png",
    height_unit="nm",
    lateral_unit="um",
)

print("Saved:", output_path)
```

## 9. Advantages

- Provides a consistent visualization interface for AFM and AFM–SEM meshes.
- Supports height-based color mapping.
- Supports SEM-derived RGB vertex colors.
- Provides coordinate axes and colorbars.
- Supports configurable viewing angles.
- Allows control over output resolution.
- Automatically creates output directories.
- Does not require modification of the original mesh data.

## 10. Limitations

- Generates static PNG figures rather than interactive 3D models.
- Uses face-level colors instead of continuous per-pixel texture rendering.
- The displayed geometry depends on the input mesh resolution.
- The numerical axis aspect ratio does not account for different physical units.
- The textured visualization assumes grayscale-derived RGB colors.
- The visualization module does not generate surface normals.
- It does not perform additional mesh reconstruction or smoothing.
- Rendering performance may become limited for very large triangular meshes.

## 11. Implementation Provenance

This module is an AS3R-specific implementation of 3D surface visualization.

It uses Matplotlib components for:

- 3D polygon rendering through `Poly3DCollection`.
- Numerical normalization through `Normalize`.
- Colormap selection through `colormaps`.
- Colorbar generation through `ScalarMappable`.
- Figure construction and PNG export through `Figure`.

Mesh validation, triangle color calculation, axis configuration, and visualization workflows are implemented within AS3R.

No external 3D reconstruction algorithm or third-party mesh visualization implementation is directly incorporated.

## 12. Related Modules

- `src/as3r/reconstruction/height_map.py`: AFM height-map-to-mesh conversion.
- `src/as3r/fusion/texture_mapping.py`: SEM grayscale mapping onto AFM mesh vertices.
- `src/as3r/io/afm.py`: AFM data loading.
- `src/as3r/io/sem.py`: SEM data loading.