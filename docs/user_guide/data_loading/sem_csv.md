# SEM CSV Data Loading

## 1. Overview

AS3R provides a data loader for importing Scanning Electron Microscopy (SEM) images stored as CSV files.

The loader converts the CSV data into a two-dimensional numerical image matrix, identifies invalid pixels, and stores the image together with its associated metadata.

The original numerical intensity values are preserved without normalization or image enhancement.

**Implementation:** `src/as3r/io/sem.py`

**Category:** Data Loading / SEM Preprocessing

## 2. Input Data Format

The loader expects a CSV file containing a two-dimensional numeric matrix.

Each CSV row represents one image row, and each column represents one image column.

The expected data format is:

| Column | Description |
|---|---|
| CSV columns | SEM pixel intensity values |
| CSV rows | Image rows |

The loader assumes that the input already represents a grayscale image.

Color image conversion and SEM metadata extraction are not performed.

## 3. SEMData

`SEMData` is a frozen Python dataclass used to store SEM image data.

| Attribute | Type | Description |
|---|---|---|
| `image` | `numpy.ndarray` | Two-dimensional SEM intensity matrix |
| `valid_mask` | `numpy.ndarray` | Boolean mask identifying valid pixels |
| `source_path` | `pathlib.Path` | Absolute path to the original CSV file |
| `pixel_size_x` | `float or None` | Physical pixel size along X |
| `pixel_size_y` | `float or None` | Physical pixel size along Y |
| `intensity_unit` | `str or None` | Unit of the original intensity values |

The image is stored as a two-dimensional `float64` NumPy array.

The physical pixel sizes and intensity unit are currently not extracted from the CSV file and remain unspecified.

## 4. Loading SEM CSV Data

### 4.1 load_sem_csv()

The main loading function is:

```python
load_sem_csv(path)
```

The function accepts a CSV file path and returns an `SEMData` instance.

### 4.2 File Validation

The input path is converted into a `pathlib.Path` object.

The loader checks whether the specified path points to an existing file.

A `FileNotFoundError` is raised when the file does not exist.

### 4.3 CSV Parsing

The CSV file is read using NumPy's `genfromtxt()` function.

The parser configuration includes:

| Parameter | Value | Description |
|---|---|---|
| `delimiter` | `,` | Comma-separated values |
| `dtype` | `float64` | Double-precision numerical representation |
| `ndmin` | `2` | Ensures at least two dimensions |
| `encoding` | `utf-8-sig` | Supports UTF-8 files with a byte-order mark |
| `autostrip` | `True` | Removes surrounding whitespace |
| `invalid_raise` | `True` | Raises an exception when CSV rows have inconsistent column counts |

The resulting image is represented as:

\[
I \in \mathbb{R}^{H\times W}
\]

where \(H\) and \(W\) represent the image height and width.

### 4.4 Image Dimension Validation

The loader checks that:

- The image is two-dimensional.
- The image is not empty.
- The image has at least two rows.
- The image has at least two columns.

Invalid image dimensions result in a `ValueError`.

## 5. Trailing Empty Column Removal

Some CSV files contain additional trailing delimiters, which may produce columns containing only NaN values.

AS3R removes trailing columns when every value in the last column is NaN.

The operation is repeated until the last column contains at least one non-NaN value or only one column remains.

This operation is intended to remove formatting-related empty columns.

It does not remove trailing empty rows or internal empty columns.

An entirely invalid trailing image column may also be removed because the implementation identifies empty columns based on their values rather than their original CSV structure.

## 6. Validity Mask

AS3R generates a Boolean validity mask using:

\[
M(x,y)=
\begin{cases}
1, & \text{if } I(x,y) \text{ is finite}\\
0, & \text{otherwise}
\end{cases}
\]

The implementation uses NumPy's `isfinite()` function.

The mask identifies:

- Valid numerical intensity values.
- NaN values.
- Positive infinity.
- Negative infinity.

Invalid values remain in the original image array. They are not automatically replaced or interpolated.

The loader raises an error if the image contains no valid pixels.

## 7. Intensity Preservation

The loader converts the input matrix to `float64`.

No intensity normalization, contrast enhancement, filtering, resizing, or geometric transformation is performed.

The numerical intensity values are retained without scaling.

This ensures that subsequent processing modules receive the original numerical image information rather than an automatically normalized preview.

## 8. Usage Example

```python
from as3r.io.sem import load_sem_csv

sem = load_sem_csv(
    "path/to/sem_image.csv"
)

print("SEM image shape:", sem.image.shape)

print("Valid pixels:", sem.valid_mask.sum())

print("Source path:", sem.source_path)

print("X pixel size:", sem.pixel_size_x)

print("Y pixel size:", sem.pixel_size_y)

print("Intensity unit:", sem.intensity_unit)
```

## 9. Advantages

- Supports direct loading of numerical SEM CSV matrices.
- Preserves original intensity values without normalization.
- Converts image data into a consistent `float64` representation.
- Automatically removes all-NaN trailing columns.
- Identifies invalid pixels using a Boolean mask.
- Provides a structured output data container.
- Preserves the original file path.

## 10. Limitations

- Supports two-dimensional numerical CSV matrices only.
- Does not directly load TIFF or other image formats.
- Does not automatically extract SEM acquisition metadata.
- Does not determine physical pixel dimensions.
- Does not perform intensity normalization or image enhancement.
- Does not perform geometric calibration or image orientation correction.
- Does not remove trailing empty rows.
- May remove a genuine all-NaN trailing image column.
- Does not validate whether the input matrix represents a physically meaningful grayscale SEM image.

## 11. Implementation Provenance

This module is an AS3R-specific implementation of SEM CSV data loading.

It uses NumPy functions for:

- CSV parsing.
- Numerical conversion.
- Finite-value validation.

The trailing-column removal and SEM data organization are implemented within AS3R.

No external SEM reconstruction, registration, or image enhancement algorithm is incorporated into this module.

## 12. References

NumPy Developers. `numpy.genfromtxt` — Load data from a text file, with missing values handled as specified.

NumPy Developers. `numpy.isfinite` — Test element-wise for finiteness.

Python Software Foundation. `dataclasses` — Data Classes.