# SEM Texture Mapping onto AFM 3D Surfaces

## 1. Overview

AS3R implements a SEM-to-AFM texture mapping method that transfers grayscale information from a Scanning Electron Microscopy (SEM) image onto an Atomic Force Microscopy (AFM) 3D surface.

The AFM image provides the geometric information, while the SEM image provides the visual intensity information.

An affine transformation establishes the correspondence between AFM and SEM pixel coordinates. Bilinear interpolation is then used to sample SEM intensities at the transformed AFM vertex locations.

The sampled intensities are converted into RGB vertex colors and associated with the AFM triangular mesh.

**Implementation:** `src/as3r/fusion/texture_mapping.py`

**Category:** Fusion

**Method:** Affine Coordinate Mapping with Bilinear Sampling and Vertex Color Mapping

## 2. Motivation

AFM and SEM provide complementary information about material surfaces.

- AFM provides quantitative three-dimensional surface height measurements.
- SEM provides high-resolution grayscale information about surface morphology.

Combining these modalities allows SEM image information to be visualized on an AFM-derived three-dimensional surface.

In this implementation:

- AFM provides the 3D geometry.
- SEM provides the vertex color information.
- An affine transformation establishes the spatial correspondence.

The method preserves the original AFM vertex coordinates and height values.

It does not estimate additional height measurements or increase the spatial resolution of the AFM height map.

## 3. Data Structure

### 3.1 TexturedSurfaceMesh

AS3R defines a `TexturedSurfaceMesh` dataclass to store the fused surface representation.

| Attribute | Type | Description |
|---|---|---|
| `vertices` | `numpy.ndarray` | AFM 3D vertex coordinates, shape `(N, 3)` |
| `faces` | `numpy.ndarray` | Triangular face indices, shape `(M, 3)` |
| `colors` | `numpy.ndarray` | RGB vertex colors, shape `(N, 3)` |
| `sem_intensity` | `numpy.ndarray` | Sampled original SEM intensities |
| `texture_coordinates` | `numpy.ndarray` | Corresponding SEM pixel coordinates |
| `source_shape` | `tuple[int, int]` | Original AFM height-map dimensions |
| `source_vertex_count` | `int` | Original AFM mesh vertex count |
| `source_face_count` | `int` | Original AFM mesh face count |

The AFM geometry and SEM appearance information are stored separately.

The output vertex coordinates retain the original AFM geometry.

## 4. Mathematical Formulation

### 4.1 Affine Coordinate Mapping

The affine transformation maps AFM image coordinates to SEM image coordinates.

\[
\begin{bmatrix}
x_{SEM}\\
y_{SEM}
\end{bmatrix}
=
\begin{bmatrix}
a_{11}&a_{12}\\
a_{21}&a_{22}
\end{bmatrix}
\begin{bmatrix}
x_{AFM}\\
y_{AFM}
\end{bmatrix}
+
\begin{bmatrix}
t_x\\
t_y
\end{bmatrix}
\]

The AFM coordinates use pixel indices:

\[
x_{AFM}=\text{column index}
\]

\[
y_{AFM}=\text{row index}
\]

The transformation matrix is supplied externally and is not estimated by this module.

### 4.2 Bilinear Interpolation

The transformed SEM coordinates are generally non-integer pixel positions.

Bilinear interpolation estimates the intensity at each transformed coordinate using its four neighboring pixels.

Let:

\[
dx=x-x_0
\]

\[
dy=y-y_0
\]

The interpolated intensity is:

\[
\begin{aligned}
I(x,y)=&
(1-dx)(1-dy)I_{00}\\
&+dx(1-dy)I_{01}\\
&+(1-dx)dyI_{10}\\
&+dxdyI_{11}
\end{aligned}
\]

where \(I_{00}\), \(I_{01}\), \(I_{10}\), and \(I_{11}\) represent the four neighboring SEM pixel intensities.

The implementation requires all four neighboring pixels to be valid.

Coordinates outside the SEM image boundaries are rejected.

### 4.3 Intensity Normalization

The sampled SEM intensities are converted into 8-bit grayscale values.

The normalization limits are determined from the valid pixels of the entire SEM image.

By default, the 1st and 99th percentiles are used:

\[
I_{low}=P_1(I_{SEM})
\]

\[
I_{high}=P_{99}(I_{SEM})
\]

The normalized intensity is:

\[
I_{norm}=
\operatorname{clip}
\left(
\frac{I-I_{low}}{I_{high}-I_{low}},
0,1
\right)
\]

The corresponding grayscale value is:

\[
G=\operatorname{round}(255I_{norm})
\]

If the upper percentile is not greater than the lower percentile, the implementation assigns zero intensity to all valid samples.

### 4.4 RGB Vertex Colors

The normalized grayscale value is replicated across three color channels:

\[
C_i=(G_i,G_i,G_i)
\]

Thus, each AFM vertex receives an RGB color derived from its corresponding SEM intensity.

## 5. Algorithm Workflow

The implementation consists of the following stages:

1. Validate the AFM-to-SEM affine transformation.
2. Validate the SEM image and its validity mask.
3. Generate the original AFM triangular mesh.
4. Extract valid AFM pixel coordinates.
5. Transform AFM pixel coordinates into SEM coordinates.
6. Sample SEM intensities using bilinear interpolation.
7. Normalize sampled intensities and generate RGB vertex colors.
8. Remove vertices without valid SEM samples.
9. Remove faces containing invalid vertices.
10. Remap the remaining face indices.
11. Construct a `TexturedSurfaceMesh` object.

## 6. Invalid Region Handling

A transformed AFM vertex is considered valid when:

- Its transformed SEM coordinates are finite.
- Its coordinates lie within the SEM image boundaries.
- All four neighboring SEM pixels used by bilinear interpolation are valid.

Vertices that fail these conditions are excluded.

A triangular face is retained only when all three of its vertices have valid SEM texture information.

This strategy ensures that every retained triangle has complete vertex color information.

However, it may reduce the final mesh coverage near invalid SEM regions and image boundaries.

## 7. Vertex Color Mapping

The current implementation uses per-vertex RGB colors rather than a conventional UV texture image.

Each AFM mesh vertex stores:

- Original AFM coordinates.
- Sampled SEM intensity.
- RGB display color.
- Corresponding SEM pixel coordinates.

The `texture_coordinates` attribute stores SEM pixel coordinates rather than normalized UV coordinates.

No separate texture image or UV-mapped material is generated.

## 8. PLY Export

### 8.1 save_textured_mesh_ply()

The fused mesh is exported using ASCII PLY format.

Each vertex contains nine properties:

| Property | Description |
|---|---|
| `x` | AFM X coordinate |
| `y` | AFM Y coordinate |
| `z` | AFM height |
| `red` | Red color channel |
| `green` | Green color channel |
| `blue` | Blue color channel |
| `sem_intensity` | Original sampled SEM intensity |
| `sem_x` | SEM pixel X coordinate |
| `sem_y` | SEM pixel Y coordinate |

The triangular faces are stored using three vertex indices.

The output file also contains comments identifying AFM as the geometry source and SEM as the texture source.

Optional height and lateral units are stored as metadata comments.

These unit labels do not perform numerical unit conversion.

## 9. Usage Example

```python
from as3r.io.afm import load_afm_xyz
from as3r.io.sem import load_sem_csv

from as3r.fusion.texture_mapping import (
    map_sem_texture_to_afm,
    save_textured_mesh_ply,
)

# Load AFM and SEM data.
afm = load_afm_xyz(
    "path/to/afm_data.txt"
)

sem = load_sem_csv(
    "path/to/sem_image.csv"
)

# Use an affine transformation estimated by a registration method.
textured_mesh = map_sem_texture_to_afm(
    afm=afm,
    sem=sem,
    afm_to_sem_transform=transform,
)

print("Vertices:", textured_mesh.vertices.shape)
print("Faces:", textured_mesh.faces.shape)
print("Colors:", textured_mesh.colors.shape)

# Export the textured mesh.
output_path = save_textured_mesh_ply(
    textured_mesh,
    "outputs/sem_textured_afm.ply",
    height_unit="nm",
    lateral_unit="um",
)

print("Saved:", output_path)
```

The transformation must map AFM pixel coordinates into SEM pixel coordinates.

## 10. Advantages

- Does not require model training.
- Preserves the original AFM geometric coordinates.
- Integrates SEM grayscale information with AFM 3D geometry.
- Supports subpixel intensity sampling.
- Supports invalid-pixel handling.
- Stores original sampled SEM intensities separately from display colors.
- Produces a standard triangular mesh with vertex colors.
- Supports ASCII PLY export.

## 11. Limitations

- Depends on the accuracy of the supplied affine transformation.
- Uses image-pixel coordinates rather than calibrated physical coordinates.
- Does not improve AFM height-map resolution.
- Does not reconstruct missing height measurements.
- Uses bilinear interpolation, which may smooth high-frequency image details.
- Requires all four neighboring SEM pixels to be valid.
- Removes vertices outside the valid SEM sampling region.
- Removes faces containing excluded vertices.
- Uses global SEM intensity percentiles for color normalization.
- Supports grayscale vertex colors rather than full-color textures.
- Does not generate normalized UV coordinates or a separate texture image.
- Does not perform nonlinear or local deformation correction.

## 12. Implementation Provenance

This module is an AS3R-specific implementation of SEM-to-AFM vertex color mapping.

The implementation uses:

- NumPy for numerical operations and coordinate transformations.
- An externally estimated affine transformation for AFM-to-SEM coordinate mapping.
- A custom NumPy implementation of bilinear interpolation.
- NumPy percentile calculations for intensity normalization.
- Project-specific vertex filtering and face index remapping.
- Project-specific ASCII PLY serialization.

The affine mapping and interpolation techniques are established methods in image mapping and resampling.

No external texture mapping implementation or third-party fusion algorithm is directly incorporated into this module.

## 13. References

Heckbert, P. S. (1989). *Fundamentals of Texture Mapping and Image Warping*. Technical Report UCB/CSD-89-516, University of California, Berkeley.

This reference provides theoretical background on geometric mappings, texture mapping, image warping, and image resampling.

## 14. Related Modules

- `src/as3r/io/afm.py`: AFM XYZ data loading.
- `src/as3r/io/sem.py`: SEM CSV data loading.
- `src/as3r/registration/manual_affine.py`: AFM-to-SEM affine transformation estimation.
- `src/as3r/reconstruction/height_map.py`: AFM height-map-to-mesh conversion.
- `src/as3r/visualization/surface.py`: 3D surface visualization.