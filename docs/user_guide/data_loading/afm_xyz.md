# AFM XYZ Data Loading and Height Map Construction

## 1. Overview

AS3R provides an AFM data loader for importing three-column XYZ text files and converting them into two-dimensional height maps.

The loader extracts spatial coordinates, reconstructs a regular grid representation, identifies invalid measurements, and optionally retains only the forward scan.

**Implementation:** `src/as3r/io/afm.py`

**Category:** Data Loading / AFM Preprocessing

## 2. Input Data Format

The loader expects a three-column text file containing:

| Column | Description |
|---|---|
| X | Horizontal spatial coordinate |
| Y | Vertical spatial coordinate |
| Z | Measured surface height |

Each row represents one spatial measurement.

The input data is assumed to describe a two-dimensional regular sampling grid.

## 3. AFMData

`AFMData` is a frozen Python dataclass used to store the loaded AFM data.

| Attribute | Type | Description |
|---|---|---|
| `x_coordinates` | `numpy.ndarray` | X-axis coordinates |
| `y_coordinates` | `numpy.ndarray` | Y-axis coordinates |
| `height_map` | `numpy.ndarray` | Two-dimensional height map |
| `valid_mask` | `numpy.ndarray` | Boolean mask of valid height measurements |
| `source_path` | `pathlib.Path` | Absolute path to the original data file |
| `height_unit` | `str or None` | Physical height unit, currently unspecified |
| `scan_direction` | `str` | Scan direction represented by the data |

The height map follows the array convention:

\[
H \in \mathbb{R}^{N_y \times N_x}
\]

Rows correspond to Y coordinates, while columns correspond to X coordinates.

## 4. Loading XYZ Data

### 4.1 load_afm_xyz()

The main loading function is:

```python
load_afm_xyz(
    path,
    forward_scan_only=True,
    forward_scan_half="first",
)
```

Parameters:

| Parameter | Default | Description |
|---|---|---|
| `path` | Required | Path to the AFM TXT file |
| `forward_scan_only` | `True` | Whether to retain only the forward scan |
| `forward_scan_half` | `"first"` | Which half contains the forward scan |

The input file is loaded using NumPy's `loadtxt()` function with `float64` precision.

The file must contain exactly three columns.

### 4.2 Coordinate Extraction

Unique X and Y coordinates are extracted independently.

The coordinates are sorted in ascending order.

At least two unique coordinates are required along each spatial dimension.

### 4.3 Uniform Grid Validation

The implementation checks whether consecutive coordinates are approximately equally spaced.

For a coordinate sequence:

\[
c_1,c_2,\ldots,c_n
\]

the differences are:

\[
d_i=c_{i+1}-c_i
\]

The grid is considered uniformly spaced when all differences are positive and approximately equal.

The implementation uses:

- Relative tolerance: \(10^{-6}\)
- Absolute tolerance: \(10^{-9}\)

Non-uniform coordinate grids are rejected.

## 5. Height Map Construction

### 5.1 Coordinate-to-Index Mapping

The unique coordinates are converted into integer array indices using `numpy.searchsorted()`.

Each original XYZ measurement is mapped to a corresponding row and column.

### 5.2 Height Map Initialization

A two-dimensional array is initialized with NaN values:

\[
H \in \mathbb{R}^{N_y \times N_x}
\]

The original height measurements are then assigned using:

\[
H[j,i]=Z_k
\]

where \(i\) and \(j\) are the corresponding X and Y indices.

This operation reorganizes the original XYZ measurements into a two-dimensional representation.

No interpolation or additional spatial reconstruction is performed.

### 5.3 Duplicate Coordinate Validation

Duplicate X-Y coordinate pairs are rejected.

This prevents multiple measurements from being assigned to the same grid location without an explicit duplicate-handling strategy.

## 6. Validity Mask

A Boolean validity mask is generated to identify valid height measurements.

A pixel is considered valid when:

1. Its coordinate pair exists in the input data.
2. Its height value is finite.

The validity condition is:

\[
M(x,y)=
Observed(x,y)\land Finite(H(x,y))
\]

Missing grid locations and non-finite height measurements are marked as invalid.

Invalid height values remain represented by NaN in the height map.

## 7. Forward and Backward Scan Selection

The current dataset contains two consecutive scan regions along the Y dimension:

- First half: Forward scan (Trace).
- Second half: Backward scan (Retrace).

When `forward_scan_only=True`, the implementation divides the Y coordinate dimension into two equal halves.

The selected half is determined by `forward_scan_half`:

| Value | Selected Region |
|---|---|
| `"first"` | First half |
| `"last"` | Second half |

The default configuration retains the first half.

The number of unique Y coordinates must be even.

This is a dataset-specific assumption rather than a general automatic scan-direction detection method.

When `forward_scan_only=False`, both regions are retained and `scan_direction` is set to `"combined"`.

## 8. Usage Example

```python
from as3r.io.afm import load_afm_xyz

afm = load_afm_xyz(
    "path/to/afm_data.txt",
    forward_scan_only=True,
    forward_scan_half="first",
)

print("Height map:", afm.height_map.shape)
print("X coordinates:", afm.x_coordinates.shape)
print("Y coordinates:", afm.y_coordinates.shape)
print("Valid pixels:", afm.valid_mask.sum())
print("Scan direction:", afm.scan_direction)
print("Height unit:", afm.height_unit)
```

## 9. Output

The function returns an `AFMData` instance containing:

- Two-dimensional AFM height measurements.
- Original spatial coordinate vectors.
- A validity mask.
- Source file information.
- Scan direction information.

The output is suitable for subsequent registration, reconstruction, fusion, and visualization operations.

## 10. Advantages

- Supports direct loading of XYZ-formatted AFM measurements.
- Reconstructs a two-dimensional height map without unnecessary interpolation.
- Preserves the original coordinate vectors.
- Detects duplicate coordinate pairs.
- Identifies missing and non-finite measurements.
- Supports dataset-specific forward scan extraction.
- Uses a structured output data class.

## 11. Limitations

- Requires exactly three input columns.
- Assumes a uniformly spaced rectangular sampling grid.
- Does not support direct reconstruction of irregularly sampled point clouds.
- Does not automatically identify scan direction from acquisition metadata.
- Forward and backward scan separation relies on the current dataset's Y-coordinate organization.
- Does not perform height calibration or unit conversion.
- Does not perform image leveling, plane correction, line-by-line correction, or noise removal.
- Missing measurements remain represented as NaN rather than being interpolated.

## 12. Implementation Provenance

This module is an AS3R-specific implementation of AFM XYZ data loading and grid construction.

It uses NumPy functions for:

- Text file parsing.
- Unique coordinate extraction.
- Coordinate indexing.
- Numerical validation.

The height map construction, scan selection, and validity mask generation are implemented within AS3R.

No external AFM reconstruction algorithm or third-party AFM preprocessing implementation is directly incorporated.

## 13. Related Modules

- `src/as3r/io/sem.py`: SEM image data loading.
- `src/as3r/registration/`: AFM–SEM image registration.
- `src/as3r/reconstruction/`: Height map reconstruction.
- `src/as3r/fusion/`: Multimodal data fusion.