# Interactive AFM–SEM Registration Workflow

## 1. Overview

AS3R provides an interactive workflow for registering AFM height maps to SEM grayscale images using manually selected corresponding landmarks.

The workflow combines data loading, interactive landmark selection, affine registration, registration quality assessment, and result visualization.

The script coordinates existing AS3R modules rather than implementing the registration algorithm itself.

**Implementation:** `src/as3r/scripts/register_pair.py`

**Category:** User Guide / Registration Workflow

## 2. Workflow Architecture

The registration workflow consists of the following stages:

1. Input file selection.
2. AFM and SEM data loading.
3. Interactive landmark selector generation.
4. Manual landmark selection.
5. Landmark validation.
6. RANSAC-based affine registration.
7. Registration quality assessment.
8. Numerical result export.
9. Diagnostic visualization.

The transformation direction is:

\[
AFM\rightarrow SEM
\]

AFM is treated as the moving image, while SEM is treated as the reference image.

## 3. Output Directory

The default output root is:

```text
/workspace/storage/outputs/registration
```

Each execution creates a timestamped experiment directory:

```text
registration/
└── run_YYYYMMDD_HHMMSS/
```

The experiment directory contains numerical results, metadata, landmark files, and diagnostic images.

## 4. User Input

### 4.1 input_file_path()

Requests an existing input file path from the user.

The function:

- Accepts AFM TXT and SEM CSV paths.
- Removes surrounding quotation marks.
- Checks whether the specified file exists.
- Repeats the request if the path is invalid.
- Returns an absolute path.

### 4.2 input_scan_half()

Allows the user to select which half of the AFM file contains the forward scan.

Available options:

- `first`
- `last`

The default selection is `first`.

## 5. Data Loading

### 5.1 load_input_data()

Loads the AFM and SEM datasets.

AFM loading uses:

```python
load_afm_xyz(
    afm_path,
    forward_scan_only=True,
    forward_scan_half=forward_scan_half,
)
```

Only the forward AFM scan is retained.

SEM loading uses:

```python
load_sem_csv(sem_path)
```

The function also reports:

- Image dimensions.
- AFM height range.
- SEM intensity range.
- Number of valid pixels.

The loaded data objects are passed to subsequent workflow stages.

## 6. Interactive Landmark Selection

### 6.1 prepare_landmarks()

Generates an interactive HTML landmark selector using:

```python
create_landmark_selector(
    moving=afm.height_map,
    reference=sem.image,
    output_dir=landmark_dir,
)
```

The AFM height map is displayed as the moving image, while the SEM grayscale image is displayed as the reference image.

Users manually select corresponding physical features in both images.

The selected landmarks are exported as:

```text
landmarks.json
```

The JSON file is subsequently loaded using:

```python
load_landmarks(
    landmark_path,
    moving_shape=afm.height_map.shape,
    reference_shape=sem.image.shape,
)
```

The loader validates image dimensions, coordinate conventions, point counts, and coordinate validity.

Coordinates follow the `(x, y)` pixel convention.

At least three non-collinear corresponding point pairs are required by the underlying landmark validation. The interactive script recommends selecting at least four pairs to provide additional redundancy.

## 7. Affine Registration

### 7.1 run_registration()

Initializes:

```python
ManualAffineRegistration()
```

The registration is performed using the corresponding AFM and SEM landmark coordinates.

The underlying implementation uses OpenCV's:

```python
cv2.estimateAffine2D()
```

with the RANSAC robust estimation method.

The affine transformation is:

\[
\begin{bmatrix}
x'\\
y'
\end{bmatrix}
=
\begin{bmatrix}
a_{11}&a_{12}\\
a_{21}&a_{22}
\end{bmatrix}
\begin{bmatrix}
x\\
y
\end{bmatrix}
+
\begin{bmatrix}
t_x\\
t_y
\end{bmatrix}
\]

The default registration parameters are:

| Parameter | Value |
|---|---:|
| RANSAC reprojection threshold | 3.0 pixels |
| Maximum iterations | 2000 |
| Confidence | 0.99 |
| Refinement iterations | 10 |

These parameters are inherited from `ManualAffineRegistration`.

The function returns:

- Affine transformation matrix.
- Registered AFM image.
- Overlap mask.
- Registration metadata.

The registered AFM image uses the SEM reference image dimensions.

## 8. Registration Quality Assessment

The script calculates landmark reprojection residuals.

### 8.1 Reprojection Residual

For each corresponding landmark pair:

\[
e_i=\|\hat q_i-q_i\|_2
\]

where:

- \(q_i\): Manually selected SEM landmark.
- \(\hat q_i\): Predicted SEM coordinate after transformation.

### 8.2 All-Point RMSE

\[
RMSE_{all}
=
\sqrt{
\frac{1}{N}
\sum_{i=1}^{N}e_i^2
}
\]

This metric includes all landmark pairs.

### 8.3 Inlier RMSE

\[
RMSE_{inlier}
=
\sqrt{
\frac{1}{N_{inlier}}
\sum_{i\in inliers}e_i^2
}
\]

This metric only includes landmarks classified as RANSAC inliers.

### 8.4 Inlier Ratio

\[
R_{inlier}
=
\frac{N_{inlier}}{N}
\]

This represents the fraction of landmark pairs classified as inliers.

### 8.5 Overlap Fraction

The overlap fraction is calculated as:

\[
R_{overlap}
=
\frac{N_{overlap}}{H_{SEM}W_{SEM}}
\]

It represents the fraction of SEM pixels covered by valid registered AFM data.

This metric is not a registration accuracy measurement.

## 9. Numerical Result Export

### 9.1 Registered AFM

`registered_afm.npy`

Stores the AFM height map transformed into the SEM reference coordinate system.

### 9.2 Overlap Mask

`overlap_mask.npy`

Stores the valid overlapping region between AFM and SEM.

### 9.3 Affine Transformation

`transform.npy`

Stores the estimated AFM-to-SEM affine transformation matrix.

### 9.4 Landmark Residuals

`landmark_residuals.csv`

Stores:

- Landmark indices.
- Inlier/outlier labels.
- AFM landmark coordinates.
- SEM landmark coordinates.
- Predicted SEM coordinates.
- Reprojection residuals.

### 9.5 Registration Metadata

`registration_metadata.json`

Records:

- Input file paths.
- Image dimensions.
- Registration method.
- Transformation direction.
- Transformation matrix.
- Landmark coordinates.
- RANSAC inlier information.
- Reprojection errors.
- Overlap statistics.
- AFM height unit.
- SEM pixel dimensions.

## 10. Diagnostic Visualization

The script generates five diagnostic PNG images.

| Image | Description |
|---|---|
| `afm_original.png` | Original AFM height map |
| `sem_original.png` | Original SEM grayscale image |
| `registered_afm.png` | AFM height map in SEM coordinates |
| `registration_overlay.png` | Overlay of registered AFM and SEM |
| `landmark_diagnostics.png` | Landmark distribution and RANSAC inlier/outlier visualization |

### 10.1 Registration Overlay

The overlay combines:

- SEM grayscale information.
- Registered AFM height information.

The AFM layer uses an alpha transparency of 0.40.

This visualization allows users to inspect the spatial correspondence between the two images.

### 10.2 Landmark Diagnostics

Landmarks are displayed using two colors:

- Green: RANSAC inliers.
- Red: RANSAC outliers.

Each landmark is assigned an index for correspondence identification.

## 11. Main Execution

### 11.1 main()

The `main()` function coordinates the complete registration workflow.

Its execution sequence is:

1. Create a timestamped experiment directory.
2. Load AFM and SEM data.
3. Generate the interactive landmark selector.
4. Load manually selected landmarks.
5. Execute affine registration.
6. Calculate registration diagnostics.
7. Save numerical results.
8. Generate visualization images.
9. Report the output directory.

## 12. Implementation Provenance

This script is an AS3R-specific implementation of an interactive registration workflow.

The implementation uses:

- AS3R's AFM and SEM data loaders.
- AS3R's interactive landmark selection module.
- AS3R's `ManualAffineRegistration` class.
- OpenCV's `estimateAffine2D()` for affine estimation.
- OpenCV's RANSAC implementation for robust estimation.
- NumPy for numerical calculations and result storage.
- Matplotlib for diagnostic visualization.
- JSON for experiment metadata.

The RANSAC methodology originates from:

Fischler, M. A., & Bolles, R. C. (1981). Random sample consensus: A paradigm for model fitting with applications to image analysis and automated cartography. *Communications of the ACM, 24*(6), 381–395. DOI: 10.1145/358669.358692.

The registration script does not directly reimplement the RANSAC algorithm. It uses the OpenCV implementation through the AS3R registration module.

## 13. Limitations

- Requires manually selected corresponding landmarks.
- Does not automatically detect matching features.
- Depends on the quality and spatial distribution of manually selected landmarks.
- Uses a fixed output root directory.
- Uses default RANSAC parameters without interactive configuration.
- Requires manual transfer of the downloaded landmark JSON file.
- Does not automatically evaluate physical coordinate calibration.
- Registration accuracy cannot be established using inlier ratio alone.
- The resulting AFM height map retains the original AFM measurement resolution.

## 14. Related Modules

- `src/as3r/io/afm.py`
- `src/as3r/io/sem.py`
- `src/as3r/registration/landmarks.py`
- `src/as3r/registration/manual_affine.py`
- `src/as3r/api.py`
- `src/as3r/__main__.py`