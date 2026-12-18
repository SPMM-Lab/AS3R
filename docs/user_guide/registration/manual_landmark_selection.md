# Manual Landmark Selection

## 1. Overview

AS3R provides an interactive manual landmark selection tool for identifying corresponding locations between two images.

The tool is designed primarily for AFM–SEM registration.

Users select corresponding landmarks in the moving and reference images through an interactive HTML interface.

The selected coordinates are exported as a JSON file and can subsequently be loaded for image registration.

**Implementation:** `src/as3r/registration/landmarks.py`

**Category:** Registration / Manual Landmark Selection

## 2. Motivation

AFM and SEM images may differ significantly in resolution, orientation, contrast, and field of view.

Automatic feature matching can be challenging when the images originate from different imaging modalities.

Manual landmark selection provides a way to establish user-defined correspondences without requiring a trained feature-matching model.

In the standard AS3R workflow:

- Moving image: AFM image.
- Reference image: SEM image.

The user identifies corresponding physical features in both images.

The resulting landmark pairs can be used by subsequent registration algorithms, such as affine registration.

## 3. Data Structure

### 3.1 LandmarkSet

AS3R defines a `LandmarkSet` dataclass to store corresponding landmark coordinates.

Its attributes include:

| Attribute | Type | Description |
|---|---|---|
| `moving_points` | `numpy.ndarray` | Landmark coordinates in the moving image |
| `reference_points` | `numpy.ndarray` | Corresponding coordinates in the reference image |
| `moving_shape` | `tuple[int, int]` | Moving image dimensions `(height, width)` |
| `reference_shape` | `tuple[int, int]` | Reference image dimensions `(height, width)` |

Both landmark arrays have shape `(N, 2)`.

Coordinates follow the `(x, y)` pixel convention.

Correspondences are established by array index:

\[
p_i^{moving}
\longleftrightarrow
p_i^{reference}
\]

The first point in the moving image corresponds to the first point in the reference image, and so on.

## 4. Interactive Landmark Selection

### 4.1 create_landmark_selector()

The `create_landmark_selector()` function generates an interactive HTML landmark selection interface.

Its main parameters are:

| Parameter | Description |
|---|---|
| `moving` | Moving image, normally AFM |
| `reference` | Reference image, normally SEM |
| `output_dir` | Directory for generated preview files |
| `moving_name` | Display name of the moving image |
| `reference_name` | Display name of the reference image |

The function returns the absolute path to the generated HTML page.

### 4.2 Preview Generation

Before generating the HTML interface, AS3R creates two image previews:

- `moving_preview.png`
- `reference_preview.png`

The previews are normalized using the 1st and 99th percentiles of finite pixel values.

The AFM preview uses the `viridis` colormap, while the SEM preview uses grayscale representation.

The normalization is applied only to the preview images.

Original scientific image data remains unchanged.

Invalid pixels are displayed as black.

### 4.3 Selection Procedure

The interactive interface requires alternating landmark selection:

1. Click a feature in the moving image.
2. Click the corresponding feature in the reference image.
3. Repeat for additional correspondences.

The interface displays numbered markers and the current selection status.

The user can:

- Undo the last point.
- Clear all selected points.
- Download the landmark coordinates as JSON.

At least three complete corresponding point pairs are required for export.

The point order must remain consistent between the two images.

### 4.4 Coordinate Conversion

The images are displayed using HTML Canvas.

Because the displayed canvas dimensions may differ from the original image dimensions, click coordinates are converted into the original image coordinate system.

For a canvas with original dimensions \(W \times H\), the coordinates are calculated as:

\[
x =
(x_{click}-x_{left})
\frac{W}{W_{display}}
\]

\[
y =
(y_{click}-y_{top})
\frac{H}{H_{display}}
\]

where:

- \(x_{click},y_{click}\): browser click coordinates.
- \(x_{left},y_{top}\): canvas position in the browser.
- \(W_{display},H_{display}\): displayed canvas dimensions.
- \(W,H\): original canvas dimensions.

The resulting coordinates follow the original image pixel coordinate system.

## 5. Landmark JSON Format

The selected landmarks are exported as `landmarks.json`.

The JSON file contains:

| Field | Description |
|---|---|
| `schema_version` | Landmark file format version |
| `coordinate_convention` | Coordinate convention identifier |
| `moving_image_shape` | Moving image dimensions |
| `reference_image_shape` | Reference image dimensions |
| `moving_points` | Moving image landmark coordinates |
| `reference_points` | Reference image landmark coordinates |

An example structure is:

```json
{
    "schema_version": 1,
    "coordinate_convention": "xy_pixels",
    "moving_image_shape": [512, 512],
    "reference_image_shape": [1024, 1024],
    "moving_points": [
        [100.0, 100.0],
        [200.0, 150.0],
        [300.0, 250.0]
    ],
    "reference_points": [
        [500.0, 400.0],
        [700.0, 450.0],
        [800.0, 600.0]
    ]
}
```

The image dimensions are stored in `(height, width)` order.

Landmark coordinates are stored in `(x, y)` order.

## 6. Loading and Validating Landmarks

### 6.1 load_landmarks()

The `load_landmarks()` function reads the exported JSON file and converts it into a `LandmarkSet` object.

Optional image dimensions can be provided to verify that the landmark file corresponds to images with matching dimensions.

### 6.2 Validation

AS3R performs the following checks:

**File validation**
- The JSON file must exist.
- The JSON content must be readable.
- The schema version must be supported.
- The coordinate convention must be supported.

**Image validation**
- Image dimensions must contain two positive integer values.
- Optional expected dimensions must match the stored dimensions.

**Landmark validation**
- Each point array must have shape `(N, 2)`.
- At least three points are required.
- All coordinates must be finite.
- Coordinates must lie within the corresponding image boundaries.
- The landmark points must be non-collinear.
- Moving and reference arrays must contain the same number of points.

Validated landmark arrays are converted to contiguous `float64` NumPy arrays.

## 7. Usage Example

```python
from as3r.registration.landmarks import (
    create_landmark_selector,
    load_landmarks,
)

# Generate the interactive selection interface.
html_path = create_landmark_selector(
    moving=afm.height_map,
    reference=sem.image,
    output_dir="outputs/registration/landmarks",
    moving_name="AFM",
    reference_name="SEM",
)

print("Open the following HTML file:")
print(html_path)
```

After selecting and downloading the landmarks:

```python
landmarks = load_landmarks(
    "landmarks.json",
    moving_shape=afm.height_map.shape,
    reference_shape=sem.image.shape,
)
```

The resulting `LandmarkSet` can be provided to a registration algorithm.

## 8. Advantages

- Does not require training data.
- Does not depend on automatic feature detection.
- Allows users to select physically meaningful corresponding locations.
- Supports images with different spatial resolutions.
- Stores coordinates in a structured and reusable JSON format.
- Provides validation before downstream registration.

## 9. Limitations

- Requires manual user interaction.
- Selection accuracy depends on the user's ability to identify corresponding physical features.
- The tool does not automatically determine whether two images originate from the same physical region.
- Repetitive patterns may introduce correspondence ambiguity.
- The current interface does not provide dedicated zoom and pan controls.
- Image dimension validation does not guarantee that the original image files are identical to those used during landmark selection.
- Non-collinearity is checked when loading landmarks, rather than during browser export.

## 10. Implementation Provenance

This module is an AS3R-specific implementation of interactive manual landmark selection and landmark data management.

It uses:

- Python standard library: `html`, `json`, `dataclasses`, and `pathlib`.
- NumPy for numerical data handling and validation.
- Matplotlib colormaps for AFM preview generation.
- Pillow for saving preview images.
- HTML, CSS, JavaScript, and the browser Canvas API for interactive selection.

No external landmark selection algorithm or third-party landmark selection implementation is directly incorporated into this module.

## 11. Related Modules

- `src/as3r/registration/base.py`: Common registration interface and result structure.
- `src/as3r/registration/manual_affine.py`: Affine registration using manually selected landmarks and RANSAC.