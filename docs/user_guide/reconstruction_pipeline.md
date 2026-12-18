# AS3R AFM–SEM Reconstruction Pipeline

## 1. Overview

The AS3R reconstruction pipeline integrates AFM data loading, SEM data loading, affine transformation loading, AFM surface reconstruction, SEM texture mapping, and experiment metadata management.

The pipeline converts an AFM height map into a 3D surface mesh and maps SEM grayscale information onto the resulting geometry.

The pipeline coordinates existing AS3R modules rather than implementing new reconstruction or registration algorithms.

**Implementation:** `src/as3r/scripts/run_pipeline.py`

**Category:** User Guide / Reconstruction Pipeline

## 2. Workflow Architecture

The pipeline consists of the following stages:

1. Load project configuration.
2. Collect AFM, SEM, and registration matrix paths.
3. Load AFM and SEM data.
4. Validate and load the affine transformation matrix.
5. Create an experiment output directory.
6. Convert the AFM height map into a 3D mesh.
7. Map SEM grayscale texture onto the AFM surface.
8. Save 3D models and visualization images.
9. Save experiment metadata.

The transformation direction is:

\[
AFM\rightarrow SEM
\]

The pipeline requires a previously generated registration matrix. It does not perform registration itself.

## 3. Input Data

The pipeline requires three input files.

| Input | Description |
|---|---|
| AFM TXT | Original AFM measurement data |
| SEM CSV | SEM grayscale image |
| transform.npy | Previously estimated AFM-to-SEM affine transformation |

The AFM loader retains only the forward scan.

Users can specify whether the forward scan is located in the first or last half of the input file.

## 4. Configuration Management

The pipeline uses:

```python
from as3r.config import get_config
```

The configuration object provides:

- Project root.
- Research data directory.
- Processed data directory.
- Experimental output directory.

The pipeline validates directory separation, checks the raw data directory, and creates writable directories.

The reconstruction results are stored under:

```text
storage/
└── outputs/
    └── reconstruction/
```

## 5. Registration Matrix Loading

### 5.1 load_transform()

The `load_transform()` function loads the previously estimated affine transformation matrix using NumPy.

The expected matrix shape is:

\[
T\in\mathbb{R}^{2\times3}
\]

The function performs three validation checks:

1. Matrix shape must be `(2, 3)`.
2. All matrix values must be finite.
3. The linear transformation component must be nonsingular.

The linear component is:

\[
A=
\begin{bmatrix}
a_{11}&a_{12}\\
a_{21}&a_{22}
\end{bmatrix}
\]

The singularity check is based on:

\[
|\det(A)|\geq 10^{-12}
\]

The validated transformation is subsequently used for SEM texture mapping.

This function validates the numerical matrix structure but does not verify whether the matrix belongs to the selected AFM–SEM image pair.

## 6. AFM and SEM Data Loading

### 6.1 load_input_data()

AFM data are loaded using:

```python
load_afm_xyz(
    afm_path,
    forward_scan_only=True,
    forward_scan_half=forward_scan_half,
)
```

The loader provides the AFM height map, spatial coordinates, validity mask, and height unit.

SEM data are loaded using:

```python
load_sem_csv(sem_path)
```

The resulting SEM data object provides the grayscale image and validity mask.

Both datasets are passed to subsequent reconstruction and fusion stages.

## 7. Experiment Directory Management

### 7.1 create_run_directory()

Each execution creates an independent timestamped experiment directory.

The directory name uses the following format:

```text
run_YYYYMMDD_HHMMSS_microseconds
```

This helps prevent different experimental runs from overwriting one another.

## 8. AFM 3D Surface Reconstruction

### 8.1 reconstruct_afm()

The function converts the AFM height map into a 3D surface mesh using:

```python
height_map_to_mesh(afm)
```

The resulting mesh consists of:

- Vertices: 3D spatial coordinates.
- Faces: Triangular surface elements.

The height field can be represented as:

\[
S(x,y)=(x,y,H(x,y))
\]

where \(H(x,y)\) represents the measured AFM height.

### 8.2 Mesh Export

The generated mesh is saved using:

```python
save_mesh_ply()
```

Output:

```text
afm_surface.ply
```

The mesh is also rendered as a PNG visualization:

```text
afm_surface.png
```

This stage converts the existing AFM height representation into a 3D geometric representation. It does not perform height-map super-resolution.

## 9. SEM Texture Mapping

### 9.1 fuse_sem_texture()

SEM texture mapping is performed using:

```python
map_sem_texture_to_afm(
    afm=afm,
    sem=sem,
    afm_to_sem_transform=transform,
)
```

The affine transformation maps AFM image coordinates to corresponding SEM image coordinates.

SEM grayscale information is then sampled and associated with the AFM 3D geometry.

The resulting object is a textured 3D mesh.

### 9.2 Texture Coverage Ratio

The pipeline calculates:

\[
Coverage=
\frac{N_{\text{textured vertices}}}
{N_{\text{original AFM vertices}}}
\]

This metric represents the fraction of original AFM vertices retained in the textured mesh.

It is a vertex-based coverage measure rather than an image-area overlap measurement or a direct registration accuracy metric.

### 9.3 Textured Mesh Export

The textured mesh is saved as:

```text
afm_sem_textured_surface.ply
```

A corresponding visualization is saved as:

```text
afm_sem_textured_surface.png
```

## 10. Experiment Metadata

### 10.1 save_metadata()

The pipeline records experimental information in:

```text
pipeline_metadata.json
```

The metadata include:

**Project information**
- Project name.
- Experiment timestamp.
- Pipeline description.

**Configuration**
- Project directory.
- Storage directory.
- Raw data directory.
- Processed data directory.
- Output directory.

**Input information**
- AFM file path.
- SEM file path.
- Registration matrix path.
- AFM forward scan selection.

**Registration information**
- Registration method.
- Transformation direction.
- Coordinate convention.
- Transformation matrix.

**AFM information**
- Height map dimensions.
- Number of valid pixels.
- Height unit.
- Minimum and maximum heights.

**SEM information**
- Image dimensions.
- Number of valid pixels.

**Reconstruction information**
- Geometry source.
- Original vertex count.
- Original face count.

**Fusion information**
- Texture source.
- Texture sampling method.
- Textured vertex count.
- Textured face count.
- Vertex coverage ratio.

**Output information**
- Experiment directory.
- Generated files.

The metadata also record important limitations of the current pipeline.

## 11. Main Execution

The `main()` function coordinates the complete workflow.

Its execution sequence is:

1. Load and validate project configuration.
2. Obtain AFM, SEM, and transformation file paths.
3. Select the AFM forward scan region.
4. Create a timestamped experiment directory.
5. Load AFM and SEM data.
6. Load and validate the affine transformation.
7. Save a copy of the transformation matrix.
8. Reconstruct the AFM 3D surface.
9. Map SEM texture onto the AFM surface.
10. Save experiment metadata.
11. Print the experiment summary.

## 12. Generated Outputs

Each experiment generates the following files:

| File | Description |
|---|---|
| `transform.npy` | Copy of the affine transformation matrix |
| `afm_surface.ply` | Original AFM 3D surface mesh |
| `afm_surface.png` | AFM surface visualization |
| `afm_sem_textured_surface.ply` | AFM mesh with SEM texture |
| `afm_sem_textured_surface.png` | Textured surface visualization |
| `pipeline_metadata.json` | Experimental metadata |

## 13. Algorithm Classification

The pipeline combines the following algorithmic components:

| Component | Implementation Module | Category |
|---|---|---|
| Height Map to Mesh | `reconstruction/height_map.py` | Reconstruction |
| Manual Affine Registration | `registration/manual_affine.py` | Registration |
| Bilinear Texture Sampling | `fusion/texture_mapping.py` | Fusion |
| 3D Surface Rendering | `visualization/surface.py` | Visualization |

The pipeline itself is an orchestration layer and should not be treated as a separate scientific reconstruction algorithm.

Algorithmic origins and implementation details should be documented in their respective modules.

## 14. Limitations

The current pipeline has several limitations:

- AFM geometry is derived from the original AFM measurements.
- SEM texture mapping does not increase AFM height resolution.
- Interpolated texture values do not represent new SEM measurements.
- The pipeline requires a previously generated registration matrix.
- The transformation matrix is selected manually.
- Matrix validation does not establish correspondence with the selected input image pair.
- The current pipeline does not perform height-map super-resolution.
- The processed data directory is not directly used for storing pipeline outputs.

Therefore, the current implementation provides AFM surface reconstruction and SEM texture visualization rather than SEM-guided AFM height-map super-resolution.

## 15. Implementation Provenance

This pipeline is an AS3R-specific implementation that integrates existing project modules.

Its main dependencies include:

- AS3R AFM and SEM data loaders.
- AS3R height-map reconstruction module.
- AS3R affine registration module.
- AS3R texture mapping module.
- AS3R visualization module.
- NumPy for numerical operations and array storage.
- Python JSON support for experimental metadata.

The pipeline does not directly reimplement an external scientific algorithm.

The underlying algorithmic methods and their references should be documented separately in the corresponding registration, reconstruction, and fusion modules.