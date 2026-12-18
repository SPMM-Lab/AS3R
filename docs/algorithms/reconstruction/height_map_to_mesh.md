# Height Map to Mesh Conversion

## 1. Overview

AS3R provides a height-map-to-mesh conversion method that transforms a two-dimensional AFM height map into a three-dimensional triangular surface mesh.

Each valid height-map pixel is represented as a 3D vertex, and neighboring vertices are connected to form triangular faces.

The resulting mesh can be exported in ASCII PLY format for subsequent visualization and geometric processing.

**Implementation:** `src/as3r/reconstruction/height_map.py`

**Category:** Reconstruction / Surface Mesh Generation

**Method:** Structured Grid Triangulation

## 2. Motivation

AFM measurements are commonly represented as two-dimensional height maps.

Although height maps contain quantitative surface information, many 3D visualization and geometric processing applications operate on polygonal meshes.

Converting an AFM height map into a triangular mesh provides an explicit geometric representation of the measured surface.

The conversion preserves the original spatial coordinates and height measurements without introducing additional height information.

## 3. Data Structure

### 3.1 SurfaceMesh

AS3R defines a `SurfaceMesh` dataclass to store the generated triangular mesh.

| Attribute | Type | Description |
|---|---|---|
| `vertices` | `numpy.ndarray` | 3D vertex coordinates, shape `(N, 3)` |
| `faces` | `numpy.ndarray` | Triangle vertex indices, shape `(M, 3)` |
| `source_shape` | `tuple[int, int]` | Original height-map dimensions |

Each vertex is represented as:

\[
V_i=(x_i,y_i,z_i)
\]

where:

- \(x_i\): Horizontal spatial coordinate.
- \(y_i\): Vertical spatial coordinate.
- \(z_i\): Measured AFM height.

Each triangular face contains three vertex indices.

## 4. Mathematical Formulation

### 4.1 Height Map Representation

Let the original AFM height map be:

\[
H\in\mathbb{R}^{N_y\times N_x}
\]

The spatial coordinate vectors are:

\[
X=(x_0,x_1,\ldots,x_{N_x-1})
\]

\[
Y=(y_0,y_1,\ldots,y_{N_y-1})
\]

The corresponding 3D vertex is:

\[
V_{j,i}=(x_i,y_j,H_{j,i})
\]

A vertex is generated only when its corresponding height-map pixel is valid.

### 4.2 Vertex Index Mapping

A two-dimensional vertex index map is constructed.

For valid pixels, the map stores their corresponding vertex indices.

Invalid pixels are assigned:

\[
K_{j,i}=-1
\]

This mapping allows neighboring height-map pixels to be connected using their corresponding vertex indices.

### 4.3 Triangular Face Generation

Each grid cell is defined by four neighboring vertices:

\[
v_{00},v_{01},v_{10},v_{11}
\]

The cell is considered valid only when all four corner vertices are valid.

Each valid cell is divided into two triangles using the diagonal connecting \(v_{00}\) and \(v_{11}\).

The resulting triangles are:

\[
F_1=(v_{00},v_{01},v_{11})
\]

\[
F_2=(v_{00},v_{11},v_{10})
\]

This process is repeated across the height map.

For a completely valid height map, the maximum number of triangular faces is:

\[
N_f=2(N_y-1)(N_x-1)
\]

Invalid grid cells are excluded from the mesh.

## 5. Algorithm Workflow

The implementation consists of the following stages:

1. Extract the AFM height map, spatial coordinates, and validity mask.
2. Validate image dimensions and spatial coordinates.
3. Combine the original validity mask with finite-height checks.
4. Generate 3D vertex coordinates.
5. Construct a two-dimensional vertex index map.
6. Identify valid grid cells.
7. Divide each valid cell into two triangles.
8. Construct a `SurfaceMesh` object.

## 6. Invalid Pixel Handling

Invalid height measurements are excluded from the generated mesh.

A valid pixel must satisfy:

\[
M_{j,i}
=
M_{original,j,i}
\land
isfinite(H_{j,i})
\]

A grid cell is retained only when all four corner vertices are valid.

This conservative strategy prevents triangles from crossing invalid measurement regions.

However, it may exclude an entire grid cell even when one of its two possible triangles could otherwise be constructed.

Valid vertices that are not referenced by any triangle may remain in the vertex array.

## 7. PLY Export

### 7.1 save_mesh_ply()

AS3R exports the generated triangular mesh using ASCII PLY format.

The output contains:

- Vertex coordinates.
- Vertex height values.
- Triangular face indices.
- Optional unit information in PLY comments.

### 7.2 Vertex Properties

Each vertex contains four numerical properties:

| Property | Description |
|---|---|
| `x` | X coordinate |
| `y` | Y coordinate |
| `z` | Z coordinate |
| `height` | Height value, identical to `z` |

The height property is stored separately as an additional vertex attribute.

### 7.3 Face Properties

Each face is represented by three vertex indices.

The PLY face record begins with the number of vertices in the face:

```text
3 vertex_index_1 vertex_index_2 vertex_index_3
```

### 7.4 Unit Information

The export function accepts optional:

- `height_unit`
- `lateral_unit`

These values are written as PLY comments.

They provide metadata only and do not perform numerical unit conversion.

## 8. Usage Example

```python
from as3r.io.afm import load_afm_xyz

from as3r.reconstruction.height_map import (
    height_map_to_mesh,
    save_mesh_ply,
)

# Load AFM data.
afm = load_afm_xyz(
    "path/to/afm_data.txt"
)

# Convert the height map into a triangular mesh.
mesh = height_map_to_mesh(afm)

print("Vertices:", mesh.vertices.shape)

print("Faces:", mesh.faces.shape)

# Export the mesh.
output_path = save_mesh_ply(
    mesh,
    "outputs/afm_surface.ply",
    height_unit="nm",
    lateral_unit="um",
)

print("Saved mesh:", output_path)
```

The specified units must match the units of the original numerical coordinates. No automatic conversion is performed.

## 9. Advantages

- Simple and computationally efficient.
- Preserves original AFM spatial coordinates.
- Retains measured height values.
- Supports invalid-pixel masking.
- Does not require model training.
- Generates a standard triangular mesh representation.
- Supports ASCII PLY export.

## 10. Limitations

- Does not increase AFM height-map resolution.
- Does not estimate missing height measurements.
- Does not perform surface smoothing or denoising.
- Uses a fixed diagonal for quadrilateral triangulation.
- Excludes entire grid cells when any corner is invalid.
- Does not generate vertex normals.
- Does not generate texture coordinates or vertex colors.
- Does not automatically convert physical units.
- Does not perform geometric calibration.

## 11. Implementation Provenance

This module is an AS3R-specific implementation of structured height-field triangulation.

The implementation uses NumPy for:

- Coordinate grid generation.
- Vertex construction.
- Vertex index mapping.
- Validity mask processing.
- Triangle face construction.
- Numerical validation.
- PLY data serialization.

The triangular mesh construction is implemented directly within AS3R.

No external surface reconstruction algorithm or third-party mesh reconstruction implementation is directly incorporated.

The method does not implement Delaunay triangulation, Marching Cubes, Poisson surface reconstruction, or neural implicit surface reconstruction.

## 12. Related Modules

- `src/as3r/io/afm.py`: AFM XYZ data loading and height-map construction.
- `src/as3r/fusion/texture_mapping.py`: SEM texture mapping onto 3D surface meshes.
- `src/as3r/visualization/surface.py`: 3D surface visualization.