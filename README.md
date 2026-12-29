# AS3R

**AFM–SEM 3D Reconstruction**

AS3R is a Python package for AFM–SEM image registration,
3D surface reconstruction, SEM-guided height map upsampling,
and texture mapping.

## Installation

AS3R requires Python 3.10 or newer.

Install from [PyPI](https://pypi.org/project/as3r/):

```bash
pip install as3r
```

Install the latest development version from GitHub:

```bash
git clone https://github.com/SPMM-Lab/AS3R.git
cd AS3R
pip install -e .
```

To enable VisMatch registration:

```bash
pip install -e ".[vismatch]"
```

## Quick Start

Prepare an AFM XYZ text file and an SEM grayscale CSV file
containing overlapping specimen regions.

### 1. Registration

```bash
as3r register
```

Select a registration method:

- Manual landmark-based affine registration
- Automatic registration using VisMatch

Select the AFM region (`first`, `last`, or `all`) and follow
the interactive prompts to generate `transform.npy`.

### 2. Reconstruction

```bash
as3r pipeline
```

Provide the AFM and SEM files, the same AFM region,
and the generated `transform.npy`.

Two reconstruction methods are supported:

- **Original:** Reconstruct the surface from the original AFM height map.
- **Joint bilateral upsampling:** Use SEM images to guide AFM height map upsampling.

SEM texture mapping can be enabled or disabled independently.

## Python API

The following example uses the current development version.

```python
from as3r import register_pair, reconstruct_pair
from as3r.io.afm import load_afm_xyz
from as3r.io.sem import load_sem_csv
from as3r.reconstruction.joint_bilateral_upsampling import (
    JointBilateralUpsampling,
)

afm = load_afm_xyz("/workspace/storage/data/AS3DR/AFM/standard_sample/2026-11-16[15h19m28.262s]v2.txt")
sem = load_sem_csv("/workspace/storage/data/AS3DR/SEM/standard_sample/1/ETD-SE_25000X_3072P_3kV_20261214_sample_CH1_6805.csv")

registration = register_pair(
    afm=afm,
    sem=sem,
    registration_method="vismatch",
    matcher_name="minima-loftr",
    device="cuda",
    max_image_size=512,
    ransac_reproj_threshold=64,
    output_dir="/workspace/storage/outputs/test_vismatch/registration",
    overwrite=True,
)

result = reconstruct_pair(
    afm=afm,
    sem=sem,
    transform=registration.transform,
    reconstruction=JointBilateralUpsampling(
        scale_factor=2,
        radius=2,
        sigma_spatial=1.0,
        sigma_range=0.1,
    ),
    output_dir="/workspace/storage/outputs/test_vismatch/reconstruction",
    overwrite=True,
)

print(result.textured_mesh_path)
```

For manual registration, set `registration_method="manual_affine"`
and provide `landmarks="data/landmarks.json"`.

For original AFM reconstruction, set `reconstruction_method="original"`.

## Output Files

| File | Description |
| --- | --- |
| `transform.npy` | AFM-to-SEM affine transformation |
| `registered_afm.npy` | Registered AFM height map |
| `overlap_mask.npy` | Valid overlap region |
| `afm_surface.ply` | Reconstructed AFM surface |
| `afm_sem_textured_surface.ply` | SEM-textured AFM surface |
| `reconstructed_height_map.npz` | Upsampled AFM height map |
| `registration_metadata.json` | Registration parameters and results |
| `pipeline_metadata.json` | Reconstruction parameters and results |

## Documentation

[AS3R Documentation](https://spmm-lab.github.io/AS3R/)

## License

AS3R is released under the [MIT License](LICENSE).