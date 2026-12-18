# AS3R Public API and Processing Pipeline

## 1. Overview

AS3R provides high-level Python APIs for AFM–SEM image registration and 3D surface processing.

The public API separates registration from reconstruction and fusion into two independent operations:

1. `register_pair()`: Registers an AFM image to a SEM image using manually selected landmarks.
2. `reconstruct_pair()`: Generates an AFM triangular mesh and maps SEM grayscale information onto the AFM surface using a previously estimated affine transformation.

This separation allows users to reuse registration results without repeating the landmark selection and registration process.

**Implementation:** `src/as3r/api.py`

**Category:** Public API / Pipeline Orchestration

## 2. Architecture

The API coordinates the following internal modules:

| Module | Responsibility |
|---|---|
| `io/afm.py` | AFM XYZ data loading |
| `io/sem.py` | SEM CSV data loading |
| `registration/landmarks.py` | Landmark loading and management |
| `registration/manual_affine.py` | Manual landmark-based affine registration |
| `reconstruction/height_map.py` | AFM height-map-to-mesh conversion |
| `fusion/texture_mapping.py` | SEM texture mapping onto AFM geometry |
| `visualization/surface.py` | 3D surface visualization |

The API does not independently implement these algorithms. It coordinates their execution and manages inputs, outputs, and metadata.

## 3. Result Data Structures

### 3.1 ReconstructionResult

`ReconstructionResult` stores the outputs of `reconstruct_pair()`.

| Attribute | Description |
|---|---|
| `output_dir` | Reconstruction output directory |
| `afm_mesh_path` | AFM triangular mesh |
| `textured_mesh_path` | AFM–SEM textured mesh |
| `transform_path` | Saved affine transformation matrix |
| `metadata_path` | Pipeline metadata JSON |
| `afm_visualization_path` | AFM surface PNG, if generated |
| `textured_visualization_path` | Textured surface PNG, if generated |
| `afm_vertex_count` | Original AFM mesh vertex count |
| `afm_face_count` | Original AFM mesh face count |
| `textured_vertex_count` | Textured mesh vertex count |
| `textured_face_count` | Textured mesh face count |
| `texture_coverage` | Fraction of AFM vertices with valid SEM texture |

### 3.2 PairRegistrationResult

`PairRegistrationResult` stores the outputs of `register_pair()`.

| Attribute | Description |
|---|---|
| `transform` | AFM-to-SEM affine transformation matrix |
| `registered_afm` | Registered AFM image |
| `overlap_mask` | Valid overlapping region |
| `metadata` | Registration metadata |
| `output_dir` | Registration output directory |
| `transform_path` | Saved transformation matrix |
| `registered_afm_path` | Saved registered AFM array |
| `overlap_mask_path` | Saved overlap mask |
| `metadata_path` | Registration metadata JSON |

All result structures use frozen Python dataclasses.

## 4. Internal Utility Functions

### 4.1 _validate_input_file()

Validates an input file path.

The function:

- Expands user-directory notation.
- Checks whether the file exists.
- Ensures that the path points to a file.
- Returns the resolved absolute path.

A `FileNotFoundError` is raised for invalid input files.

### 4.2 _to_jsonable()

Converts NumPy objects and filesystem paths into JSON-compatible Python objects.

Supported conversions include:

- NumPy arrays to Python lists.
- NumPy scalar values to Python scalars.
- `Path` objects to strings.
- Recursive conversion of dictionaries, lists, and tuples.

This function is used when generating experiment metadata.

### 4.3 _load_transform()

Loads and validates an AFM-to-SEM affine transformation.

The function accepts:

- A path to a `.npy` transformation file.
- A NumPy transformation matrix.

The expected matrix shape is:

\[
T\in\mathbb{R}^{2\times3}
\]

Validation includes:

- Matrix dimensionality.
- Finite numerical values.
- Non-singular linear transformation component.

The function returns the validated transformation matrix and its original file path, if available.

## 5. Pair Registration

### 5.1 register_pair()

The `register_pair()` function performs manual landmark-based registration between an AFM image and a SEM image.

**Inputs:**

| Parameter | Description |
|---|---|
| `afm_path` | AFM TXT file |
| `sem_path` | SEM CSV file |
| `landmarks` | Landmark JSON file or `LandmarkSet` |
| `output_dir` | Optional output directory |
| `forward_scan_only` | Whether to retain only the forward AFM scan |
| `forward_scan_half` | Forward scan selection: `first` or `last` |
| `ransac_reproj_threshold` | RANSAC reprojection threshold in pixels |
| `max_iters` | Maximum RANSAC iterations |
| `confidence` | Required RANSAC confidence |
| `refine_iters` | Number of refinement iterations |
| `overwrite` | Whether to overwrite existing output files |

The default RANSAC configuration is:

| Parameter | Default |
|---|---:|
| Reprojection threshold | 3.0 pixels |
| Maximum iterations | 2000 |
| Confidence | 0.99 |
| Refinement iterations | 10 |

### 5.2 Processing Workflow

The registration workflow consists of:

1. Validate the AFM and SEM input files.
2. Load AFM data.
3. Load SEM data.
4. Load the corresponding landmark coordinates.
5. Validate landmark dimensions and numerical values.
6. Initialize `ManualAffineRegistration`.
7. Estimate the affine transformation using the supplied landmark correspondences and RANSAC configuration.
8. Obtain the registered AFM image and overlap mask.
9. Collect registration metadata.
10. Optionally save the registration results.

The transformation direction is:

\[
AFM\rightarrow SEM
\]

### 5.3 Registration Outputs

When an output directory is specified, the function generates:

```text
registration/
├── transform.npy
├── registered_afm.npy
├── overlap_mask.npy
└── registration_metadata.json
```

If no output directory is provided, the results are returned in memory without being saved.

### 5.4 Registration Metadata

The registration metadata includes:

- Input image paths.
- Image dimensions.
- Forward scan configuration.
- Transformation direction.
- Affine transformation matrix.
- Landmark coordinates.
- Number of landmark pairs.
- Number of RANSAC inliers.
- Overlap pixel count.
- Overlap fraction relative to the SEM image.
- RANSAC configuration.
- Registration-specific metadata.

## 6. AFM–SEM Reconstruction and Fusion

### 6.1 reconstruct_pair()

The `reconstruct_pair()` function generates an AFM triangular surface mesh and maps SEM grayscale information onto the AFM geometry.

The function requires an existing AFM-to-SEM transformation.

The transformation can be provided as:

- A `.npy` file path.
- A NumPy array with shape `(2, 3)`.

### 6.2 Processing Workflow

The processing stages are:

1. Validate the AFM and SEM input files.
2. Load and validate the affine transformation.
3. Prepare the output directory.
4. Load AFM data.
5. Load SEM data.
6. Convert the AFM height map into a triangular mesh.
7. Save the original AFM mesh.
8. Map SEM grayscale information onto AFM mesh vertices.
9. Save the textured mesh.
10. Calculate texture vertex coverage.
11. Optionally generate 3D visualizations.
12. Save the affine transformation matrix.
13. Generate pipeline metadata.
14. Return a `ReconstructionResult`.

### 6.3 Texture Coverage

The current implementation defines texture coverage as:

\[
C=
\frac{N_{textured}}{N_{AFM}}
\]

where:

- \(N_{textured}\): Number of AFM vertices with valid SEM texture samples.
- \(N_{AFM}\): Number of original AFM mesh vertices.

This metric describes vertex coverage rather than physical surface-area coverage or registration accuracy.

### 6.4 Pipeline Metadata

The function generates `pipeline_metadata.json`.

The metadata records:

- Project and experiment information.
- Input file paths.
- Registration transformation.
- AFM image dimensions and height statistics.
- SEM image dimensions and valid pixel count.
- Reconstruction mesh statistics.
- Fusion statistics.
- Output file paths.
- Known methodological limitations.

The metadata explicitly states that SEM texture mapping does not increase AFM height resolution.

## 7. Output Organization

A typical complete processing workflow generates:

```text
outputs/
│
├── registration/
│   ├── transform.npy
│   ├── registered_afm.npy
│   ├── overlap_mask.npy
│   └── registration_metadata.json
│
└── reconstruction/
    ├── afm_surface.ply
    ├── afm_sem_textured_surface.ply
    ├── afm_surface.png
    ├── afm_sem_textured_surface.png
    ├── transform.npy
    └── pipeline_metadata.json
```

## 8. Usage Example

### 8.1 Registration

```python
from as3r.api import register_pair

registration = register_pair(
    afm_path="data/afm.txt",
    sem_path="data/sem.csv",
    landmarks="data/landmarks.json",
    output_dir="outputs/registration",
)

print("Transform:", registration.transform)
print("Overlap:", registration.overlap_mask.sum())
```

### 8.2 Reconstruction and Fusion

```python
from as3r.api import reconstruct_pair

result = reconstruct_pair(
    afm_path="data/afm.txt",
    sem_path="data/sem.csv",
    transform=registration.transform_path,
    output_dir="outputs/reconstruction",
    save_visualizations=True,
)

print("AFM vertices:", result.afm_vertex_count)

print("Textured vertices:", result.textured_vertex_count)

print("Texture coverage:", result.texture_coverage)

print("Output directory:", result.output_dir)
```

An existing transformation can also be supplied directly without executing `register_pair()` again.

## 9. Advantages

- Provides a unified interface for AFM–SEM processing.
- Separates registration from reconstruction and fusion.
- Supports reusable affine transformation matrices.
- Supports optional output persistence during registration.
- Provides structured result objects.
- Supports configurable forward scan selection.
- Supports optional visualization generation.
- Automatically records experiment metadata.
- Provides basic output overwrite protection.

## 10. Limitations

- Registration currently depends on manually supplied landmarks.
- The reconstruction API requires an externally estimated affine transformation.
- The reconstruction pipeline does not independently estimate registration.
- The current reconstruction method does not increase AFM height-map resolution.
- SEM information is used for texture mapping rather than new height estimation.
- Texture coverage is based on vertex counts rather than surface area.
- Output files are written sequentially rather than as an atomic transaction.
- Physical coordinate unit conversion is not handled by the API.
- The pipeline currently supports the implemented AFM TXT and SEM CSV loaders.

## 11. Implementation Provenance

`api.py` is an AS3R-specific implementation of public Python interfaces and processing pipeline orchestration.

It coordinates the project's internal data loading, registration, reconstruction, fusion, and visualization modules.

It does not introduce a new image registration or 3D reconstruction algorithm.

The underlying algorithms are implemented in their respective modules and should be documented independently.

## 12. Related Modules

- `src/as3r/io/afm.py`
- `src/as3r/io/sem.py`
- `src/as3r/registration/landmarks.py`
- `src/as3r/registration/manual_affine.py`
- `src/as3r/reconstruction/height_map.py`
- `src/as3r/fusion/texture_mapping.py`
- `src/as3r/visualization/surface.py`