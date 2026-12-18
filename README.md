# AS3R

### AFM–SEM 3D Reconstruction

AS3R is an open-source Python package for processing Atomic Force Microscopy (AFM) and Scanning Electron Microscopy (SEM) data. It provides tools for image registration, 3D reconstruction。

## Features

- **Registration:** Manual landmark-based affine registration with RANSAC.
- **Reconstruction:** Conversion of AFM height maps into 3D triangular meshes.
- **Fusion:** Mapping SEM grayscale textures onto AFM-derived 3D surfaces.
- **Visualization:** 3D surface visualization and PLY export.

## Installation

Requirements: Python >= 3.10.

Clone the repository and install:

```bash
git clone https://github.com/SPMM-Lab/AS3R.git

cd AS3R

pip install -e .
```

## Quick Start

AS3R provides two high-level interfaces:

- `register_pair()`
- `reconstruct_pair()`

```python
from as3r import register_pair, reconstruct_pair

# Step 1: Register AFM to SEM
registration = register_pair(
    afm_path="data/afm.txt",
    sem_path="data/sem.csv",
    landmarks="data/landmarks.json",
    output_dir="outputs/registration",
)

# Step 2: Reconstruct the 3D surface and map SEM texture
result = reconstruct_pair(
    afm_path="data/afm.txt",
    sem_path="data/sem.csv",
    transform=registration.transform,
    output_dir="outputs/reconstruction",
)

print(result.textured_mesh_path)
```

Corresponding AFM–SEM landmarks must be prepared before registration.

## Documentation

See [Algorithm Overview](docs/index.md) for the implemented algorithms, research references, advantages, and limitations.

## Current Scope

The current implementation uses AFM measurements to construct 3D geometry and SEM images to provide surface texture.

SEM texture mapping does not increase AFM height resolution or generate new height measurements.

Additional registration, reconstruction, and fusion algorithms will be introduced in future releases.

## License

AS3R is released under the MIT License. See [LICENSE](LICENSE).