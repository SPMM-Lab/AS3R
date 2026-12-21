# AS3R

**AFM–SEM Multimodal 3D Surface Reconstruction**

AS3R is a Python package for registering atomic force microscopy (AFM)
height maps with scanning electron microscopy (SEM) images of the same
specimen region. It reconstructs a triangular surface mesh from AFM
height data and can map SEM grayscale intensities onto the mesh as
vertex colors.

## Installation

AS3R requires Python 3.10 or newer.

Install the published release from [PyPI](https://pypi.org/project/as3r/).

```bash
python -m pip install as3r
```

Install from GitHub to use the development version on `main`, which
includes a choice of reconstruction methods.

```bash
git clone https://github.com/SPMM-Lab/AS3R.git
cd AS3R
python -m pip install -e .
```

## Quick start

Prepare an AFM XYZ text file and a SEM grayscale image stored as a
comma-separated numeric matrix. Use data from the same physical region
with features you can identify in both images.

### 1. Register AFM to SEM

```bash
as3r register
```

Follow the prompts to enter the AFM and SEM file paths and select the half
of the AFM data that contains the forward scan. Open the generated
`landmark_selector.html` in a browser.

Select a feature in the AFM image, then select the same feature in the
SEM image. Repeat until you have at least four pairs of corresponding
points distributed across the overlap region. Download `landmarks.json`
and enter its path at the terminal prompt.

AS3R uses RANSAC to estimate a 2 × 3 affine transform from AFM pixel
coordinates to SEM pixel coordinates. The registration command saves
the transform as `transform.npy`.

### 2. Choose a reconstruction method and export the mesh

```bash
as3r pipeline
```

Enter the same AFM and SEM files, the saved `transform.npy`, and the same
AFM forward-scan setting used for registration.

The development version on `main` prompts you to choose a reconstruction
method. The PyPI `0.1.0` release uses the original AFM height grid.

| CLI option | Python API value on `main` | Reconstruction method |
| --- | --- | --- |
| `1` (default) | `original` | Builds a triangular mesh directly from the measured AFM height grid. |
| `2` | `joint_bilateral_upsampling` | Uses the registered SEM image to guide estimation of AFM heights on a denser grid, then builds the mesh from that grid. |

The development version also prompts you to enable or disable SEM texture
mapping. When texture mapping is enabled, open
`afm_sem_textured_surface.ply` in a PLY viewer that supports vertex colors.

## Python API

After generating `landmarks.json`, use `register_pair()` to estimate the
AFM-to-SEM transform and `reconstruct_pair()` to choose a reconstruction
method and export the surface.

On `main`, set `reconstruction_method` to `"original"` to build the mesh
directly from the measured AFM height grid, or to
`"joint_bilateral_upsampling"` to estimate heights on a denser grid using
the registered SEM image as guidance. If you installed PyPI `0.1.0`,
omit `reconstruction_method` and `scale_factor` to use the original AFM
height grid.

```python
from as3r import register_pair, reconstruct_pair

afm_path = "data/afm.txt"
sem_path = "data/sem.csv"
scan_half = "first"  # Use "last" if the forward scan is in the second half.

registration = register_pair(
    afm_path=afm_path,
    sem_path=sem_path,
    landmarks="data/landmarks.json",
    forward_scan_half=scan_half,
    output_dir="outputs/registration",
)

result = reconstruct_pair(
    afm_path=afm_path,
    sem_path=sem_path,
    transform=registration.transform,
    forward_scan_half=scan_half,
    output_dir="outputs/reconstruction",
    reconstruction_method="joint_bilateral_upsampling",
    scale_factor=2,
)

print(result.textured_mesh_path)
```

Joint bilateral upsampling also writes `reconstructed_height_map.npz`.
Its path is available as `result.reconstructed_height_map_path`.

If you already have an AFM-to-SEM affine transform, pass its `.npy` file
as `transform` and start with `reconstruct_pair()`.

## Output files

| File | Contents |
| --- | --- |
| `transform.npy` | The 2 × 3 affine transform from AFM to SEM pixel coordinates. |
| `afm_surface.ply` | The triangular surface mesh built with the selected reconstruction method. |
| `afm_sem_textured_surface.ply` | The mesh with SEM grayscale values stored as vertex colors, generated when texture mapping is enabled. |
| `afm_surface.png`, `afm_sem_textured_surface.png` | Surface previews generated when visualization export is enabled. |
| `registration_metadata.json`, `pipeline_metadata.json` | Registration and reconstruction settings and results. |
| `reconstructed_height_map.npz` | The estimated height grid, coordinates, and valid-pixel mask saved by joint bilateral upsampling. |

## Interpreting the reconstruction

In the original reconstruction, measured AFM heights define the mesh
geometry. SEM texture mapping changes the appearance of the mesh while
preserving its heights.

Joint bilateral upsampling uses existing AFM measurements to estimate
heights on a denser grid. The physical measurement resolution is set by
the original AFM acquisition. SEM intensity edges can arise from factors
other than surface height, so compare features in the upsampled mesh with
the original AFM data and check the registration before interpreting
them as topography.

## Documentation

The online documentation covers landmark-based affine registration,
AFM mesh generation, and SEM texture mapping, with algorithm references
and limitations. [AS3R documentation](https://spmm-lab.github.io/AS3R/)

## License

AS3R is released under the [MIT License](LICENSE).