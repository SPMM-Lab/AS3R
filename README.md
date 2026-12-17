# AS3R

**AFM-SEM Multimodal 3D Surface Reconstruction**

AS3R is an open-source Python package for processing Atomic Force Microscopy (AFM) and Scanning Electron Microscopy (SEM) data, performing image registration, reconstructing 3D surface meshes from AFM height maps, and mapping SEM image textures onto reconstructed AFM surfaces.

The package is designed for researchers who need flexible and reusable tools for AFM-SEM multimodal microscopy data processing.

## 1. Features

Current features include:

- AFM TXT data loading.
- AFM forward and backward scan selection.
- SEM CSV image loading.
- Manual landmark-based AFM-SEM registration.
- Affine transformation estimation using RANSAC.
- AFM height-map to 3D triangular mesh conversion.
- SEM grayscale texture mapping onto AFM surfaces.
- PLY mesh export.
- Reconstruction visualization.
- Python API for individual and batch processing.

## 2. Installation

### Requirements

- Python >= 3.10
- NumPy
- SciPy
- Pandas
- OpenCV
- scikit-image
- Matplotlib
- Pillow
- PyYAML

### Install from source

Clone or download the AS3R repository.

Navigate to the project directory:

```bash
cd AS3R
```

Install the package:

```bash
python -m pip install -e .
```

For development environments where dependencies are already installed:

```bash
python -m pip install -e . --no-deps --no-build-isolation
```

The editable installation allows users to modify the source code without reinstalling the package.

**Note:** AS3R is currently under development. Installation from PyPI will be available after the package is officially published.

## 3. Project Structure

```text
AS3R/
│
├── pyproject.toml
├── README.md
│
├── src/
│   └── as3r/
│       │
│       ├── __init__.py
│       ├── api.py
│       ├── config.py
│       │
│       ├── io/
│       │   ├── afm.py
│       │   └── sem.py
│       │
│       ├── registration/
│       │   ├── base.py
│       │   ├── landmarks.py
│       │   └── manual_affine.py
│       │
│       ├── reconstruction/
│       │   └── height_map.py
│       │
│       ├── fusion/
│       │   └── texture_mapping.py
│       │
│       ├── visualization/
│       │   └── surface.py
│       │
│       └── scripts/
│
├── examples/
│   ├── 01_basic_usage.py
│   ├── 02_batch_reconstruction.py
│   └── 03_custom_workflow.py
│
└── tests/
```

## 4. Input Data

AS3R currently supports the following input formats through its implemented loaders.

| Data | Format | Description |
|---|---|---|
| AFM | TXT | AFM XYZ measurement data |
| SEM | CSV | Grayscale SEM image |
| Registration | NPY | 2D affine transformation matrix |
| Landmarks | JSON | Corresponding AFM-SEM landmark coordinates |

### AFM Data

AFM measurements may contain forward and backward scan regions.

AS3R provides an option to select the forward scan region.

```python
from as3r.io.afm import load_afm_xyz

afm = load_afm_xyz(
    "data/afm.txt",
    forward_scan_only=True,
    forward_scan_half="first",
)
```

Use `"last"` if the forward scan is stored in the second half.

The returned AFMData object contains:

- Height map
- X coordinates
- Y coordinates
- Valid pixel mask
- Scan direction
- Height unit and range information

### SEM Data

```python
from as3r.io.sem import load_sem_csv

sem = load_sem_csv(
    "data/sem.csv"
)
```

The returned SEMData object contains the SEM image and its valid pixel mask.

## 5. Quick Start

AS3R provides two high-level Python interfaces:

- `register_pair()`
- `reconstruct_pair()`

Import them directly:

```python
from as3r import (
    register_pair,
    reconstruct_pair,
)
```

### Step 1: AFM-SEM Registration

AS3R currently uses manual landmark selection followed by affine transformation estimation.

First, generate a landmark selection interface using the example provided in:

```text
examples/01_basic_usage.py
```

Select corresponding points in the AFM and SEM images and save the resulting `landmarks.json`.

Then perform registration:

```python
registration = register_pair(

    afm_path="data/afm.txt",

    sem_path="data/sem.csv",

    landmarks="data/landmarks.json",

    output_dir="outputs/registration",

)
```

The registration result contains:

```python
registration.transform

registration.registered_afm

registration.overlap_mask

registration.metadata
```

The affine transformation matrix maps AFM image coordinates to SEM image coordinates.

### Step 2: AFM 3D Reconstruction and SEM Texture Mapping

Pass the registration matrix to the reconstruction API:

```python
result = reconstruct_pair(

    afm_path="data/afm.txt",

    sem_path="data/sem.csv",

    transform=registration.transform,

    output_dir="outputs/reconstruction",

)
```

The pipeline performs:

1. AFM data loading.
2. SEM data loading.
3. AFM height-map reconstruction.
4. SEM texture mapping.
5. 3D mesh export.
6. Visualization generation.
7. Metadata saving.

### Step 3: Access Results

```python
print(result.afm_mesh_path)

print(result.textured_mesh_path)

print(result.afm_vertex_count)

print(result.textured_vertex_count)

print(result.texture_coverage)
```

The API returns a `ReconstructionResult` object.

## 6. Batch Reconstruction

AS3R allows users to process multiple AFM-SEM pairs through Python loops.

Example:

```python
from as3r import (
    register_pair,
    reconstruct_pair,
)

samples = [

    {
        "id": "sample_001",
        "afm": "data/sample_001/afm.txt",
        "sem": "data/sample_001/sem.csv",
        "landmarks": "data/sample_001/landmarks.json",
    },

    {
        "id": "sample_002",
        "afm": "data/sample_002/afm.txt",
        "sem": "data/sample_002/sem.csv",
        "landmarks": "data/sample_002/landmarks.json",
    },

]

for sample in samples:

    registration = register_pair(

        afm_path=sample["afm"],

        sem_path=sample["sem"],

        landmarks=sample["landmarks"],

        output_dir=f"outputs/{sample['id']}/registration",

    )

    reconstruction = reconstruct_pair(

        afm_path=sample["afm"],

        sem_path=sample["sem"],

        transform=registration.transform,

        output_dir=f"outputs/{sample['id']}/reconstruction",

    )

    print(
        sample["id"],
        reconstruction.texture_coverage,
    )
```

Each sample uses its own registration transformation.

**Important:** The current registration method requires corresponding landmarks for each AFM-SEM pair. Batch processing does not automatically identify corresponding regions.

For a complete example, see:

```text
examples/02_batch_reconstruction.py
```

## 7. Custom Python Workflows

AS3R also exposes lower-level modules.

Researchers can independently use AFM reconstruction without SEM data.

```python
from as3r.io.afm import load_afm_xyz

from as3r.reconstruction.height_map import (
    height_map_to_mesh,
    save_mesh_ply,
)

afm = load_afm_xyz(
    "data/afm.txt",
    forward_scan_only=True,
    forward_scan_half="first",
)

mesh = height_map_to_mesh(afm)

save_mesh_ply(
    mesh,
    "outputs/afm_surface.ply",
    height_unit=afm.height_unit,
)
```

Researchers can also combine individual AS3R modules with their own preprocessing algorithms and experimental workflows.

See:

```text
examples/03_custom_workflow.py
```

## 8. Output Files

### Registration Outputs

| File | Description |
|---|---|
| `transform.npy` | AFM-to-SEM affine transformation |
| `registered_afm.npy` | Registered AFM image |
| `overlap_mask.npy` | Valid overlapping region |
| `registration_metadata.json` | Registration information |

### Reconstruction Outputs

| File | Description |
|---|---|
| `afm_surface.ply` | Reconstructed AFM surface |
| `afm_sem_textured_surface.ply` | AFM surface with SEM texture |
| `afm_surface.png` | AFM 3D visualization |
| `afm_sem_textured_surface.png` | Textured 3D visualization |
| `transform.npy` | Applied affine transformation |
| `pipeline_metadata.json` | Reconstruction metadata |

PLY files can be inspected using compatible 3D mesh visualization software.

## 9. Algorithms and References

### Affine Image Registration

AS3R uses a 2D affine transformation to map AFM image coordinates to SEM image coordinates.

The transformation supports translation, rotation, scaling and shearing.

### RANSAC

RANSAC is used to estimate the affine transformation while rejecting inconsistent landmark correspondences.

Reference:

Fischler, M. A., & Bolles, R. C. (1981).

Random Sample Consensus: A Paradigm for Model Fitting with Applications to Image Analysis and Automated Cartography.

*Communications of the ACM*, 24(6), 381–395.

DOI: https://doi.org/10.1145/358669.358692

### AFM Surface Reconstruction

AFM height measurements are converted into a triangular mesh.

### SEM Texture Mapping

SEM grayscale values are mapped onto the reconstructed AFM surface using the estimated geometric transformation and bilinear interpolation.

## 10. Current Limitations

The current AS3R implementation is an initial AFM-SEM registration and texture-fusion framework.

Important limitations include:

1. Registration currently relies on manually selected corresponding landmarks.
2. Automatic feature-based registration is not yet implemented as a public workflow.
3. The current reconstruction geometry is derived from AFM height measurements.
4. SEM is currently used as a texture source rather than an independent source of height measurements.
5. Texture mapping does not increase the physical height resolution or measurement density of AFM.
6. Reconstruction accuracy depends on AFM measurement quality and registration accuracy.
7. The current implementation does not automatically resolve whether independently acquired AFM and SEM images represent the same physical region.

Future development may include improved registration methods, AFM height-map enhancement, SEM-guided geometric reconstruction and additional fusion algorithms.

## 11. License

AS3R is distributed under the MIT License.

See the LICENSE file for details.

## 12. Citation

If you use AS3R in academic research, please cite the software repository and its associated research publication when available.

---

**AS3R Development Team**