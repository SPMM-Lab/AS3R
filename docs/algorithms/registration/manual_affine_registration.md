# Manual Landmark-based Affine Registration

## 1. Overview

AS3R implements manual landmark-based affine registration to align Atomic Force Microscopy (AFM) images with Scanning Electron Microscopy (SEM) images.

The method estimates a 2D affine transformation from manually selected corresponding landmarks in the AFM and SEM images.

RANSAC (Random Sample Consensus) is employed to obtain a robust transformation while rejecting inconsistent landmark correspondences.

The resulting transformation maps AFM image coordinates into SEM image coordinates. The AFM image is subsequently warped into the coordinate system of the SEM image.

**Method:** Manual Landmark-based Affine Registration with RANSAC

**Implementation:** `src/as3r/registration/manual_affine.py`

**Category:** Registration

## 2. Motivation

AFM and SEM provide complementary information about material surfaces.

- AFM provides quantitative surface height measurements.
- SEM provides high-resolution surface morphology and texture information.

Before combining these modalities, their spatial coordinates must be aligned.

However, AFM and SEM images may differ in resolution, orientation, scale, and field of view.

Manual landmark-based registration establishes spatial correspondences between the two images by selecting identifiable locations in both modalities.

An affine transformation is then estimated to map the AFM coordinate system to the SEM coordinate system.

RANSAC improves robustness by identifying and excluding inconsistent landmark correspondences.

## 3. Mathematical Formulation

### 3.1 Affine Transformation

A 2D affine transformation maps a source coordinate to a destination coordinate:

\[
\begin{bmatrix}
x_s\\
y_s
\end{bmatrix}
=
\begin{bmatrix}
a_{11} & a_{12}\\
a_{21} & a_{22}
\end{bmatrix}
\begin{bmatrix}
x_a\\
y_a
\end{bmatrix}
+
\begin{bmatrix}
t_x\\
t_y
\end{bmatrix}
\]

where:

- \((x_a,y_a)\): AFM image coordinates.
- \((x_s,y_s)\): corresponding SEM image coordinates.
- \(a_{ij}\): linear transformation parameters.
- \(t_x,t_y\): translation parameters.

The transformation can represent:

- Translation
- Rotation
- Scaling
- Shearing
- Non-uniform scaling

The transformation matrix is:

\[
T =
\begin{bmatrix}
a_{11} & a_{12} & t_x\\
a_{21} & a_{22} & t_y
\end{bmatrix}
\]

A general 2D affine transformation contains six independent parameters.

### 3.2 RANSAC-based Estimation

RANSAC is used to estimate the affine transformation in the presence of incorrect landmark correspondences.

The basic procedure is:

1. Randomly select a minimal subset of corresponding landmarks.
2. Estimate a candidate affine transformation.
3. Transform the source landmarks into the reference coordinate system.
4. Calculate the reprojection errors.
5. Classify correspondences as inliers or outliers using a predefined threshold.
6. Repeat the estimation process.
7. Select a robust model based on the inlier correspondences.
8. Refine the estimated transformation using the inliers.

For a 2D affine transformation, at least three non-collinear point correspondences are required.

The reprojection error for the \(i\)-th correspondence is:

\[
e_i =
\left\|
T(p_i^{AFM})-p_i^{SEM}
\right\|_2
\]

A correspondence is considered an inlier when its reprojection error satisfies the RANSAC threshold.

### 3.3 Registration Error

AS3R calculates the Root Mean Square Error (RMSE) using the RANSAC inliers:

\[
RMSE =
\sqrt{
\frac{1}{N_{in}}
\sum_{i\in I} e_i^2
}
\]

where:

- \(I\): set of inlier correspondences.
- \(N_{in}\): number of inliers.
- \(e_i\): reprojection error.

The resulting RMSE is measured in SEM image pixels.

## 4. Algorithm Workflow

The implementation consists of seven main stages.

1. Validate corresponding landmark coordinates.
2. Estimate the affine transformation using RANSAC.
3. Identify inlier correspondences.
4. Calculate registration RMSE.
5. Prepare the AFM image and its valid-pixel mask.
6. Warp the AFM image into SEM coordinates.
7. Generate the overlap mask and registration metadata.

## 5. Implementation Details

### 5.1 Landmark Validation

The implementation validates both landmark arrays.

Each array must satisfy:

- Shape: `(N, 2)`.
- At least three points.
- Finite coordinate values.
- Non-collinear spatial distribution.

The AFM and SEM landmark arrays must contain the same number of points.

The coordinates use the `(x, y)` convention, where `x` represents the horizontal pixel coordinate and `y` represents the vertical pixel coordinate.

### 5.2 Affine Transformation Estimation

AS3R uses:

`cv2.estimateAffine2D()`

with the RANSAC method.

The default parameters are:

| Parameter | Default | Description |
|---|---:|---|
| `ransac_reproj_threshold` | 3.0 | Maximum reprojection error for an inlier, in SEM pixels |
| `max_iters` | 2000 | Maximum number of RANSAC iterations |
| `confidence` | 0.99 | Desired confidence level |
| `refine_iters` | 10 | Maximum number of Levenberg–Marquardt refinement iterations |

The function returns:

- A 2 × 3 affine transformation matrix.
- An inlier mask identifying consistent correspondences.

### 5.3 Image Warping

The estimated transformation is applied using:

`cv2.warpAffine()`

The AFM image is transformed into the SEM coordinate system.

Bilinear interpolation (`cv2.INTER_LINEAR`) is used to calculate pixel values at non-integer sampling locations.

The output image has the same spatial dimensions as the SEM reference image.

### 5.4 Valid Pixel Handling

AFM images may contain invalid pixels represented by NaN or infinite values.

To prevent invalid measurements from contaminating interpolation, AS3R constructs a valid-pixel mask.

Two images are warped using the same transformation:

- AFM intensity values, with invalid pixels temporarily replaced by zero.
- A binary valid-pixel mask.

The interpolated mask is then used to identify valid overlapping pixels.

The implementation retains pixels satisfying:

\[
M_{overlap}(x,y)
=
\begin{cases}
1, & W(x,y)\geq 1-10^{-6}\\
0, & \text{otherwise}
\end{cases}
\]

where \(W(x,y)\) is the warped validity mask.

This strict condition retains pixels whose interpolation support is fully valid.

Invalid output pixels are represented by NaN.

## 6. Output

The registration method returns a `RegistrationResult` object.

Its main attributes are:

| Attribute | Description |
|---|---|
| `registered_moving` | Registered AFM image |
| `transform` | Estimated 2D affine transformation matrix |
| `overlap_mask` | Valid overlapping region |
| `method` | Registration method name |
| `metadata` | Registration statistics and parameters |

The metadata contains:

- Number of input landmarks.
- Number of RANSAC inliers.
- Registration RMSE.
- RANSAC reprojection threshold.
- Inlier mask.

## 7. Advantages

- Does not require training data.
- Can operate with a relatively small number of manually selected landmarks.
- RANSAC provides robustness against inconsistent correspondences.
- The affine transformation is interpretable.
- The method can accommodate translation, rotation, scaling, and shearing.
- Suitable for initial AFM–SEM alignment when identifiable corresponding structures are available.

## 8. Limitations

- Requires manually selected corresponding landmarks.
- Registration quality depends on landmark selection accuracy.
- At least three non-collinear correspondences are required.
- A global affine transformation cannot model complex local or nonlinear deformation.
- The method does not automatically identify whether AFM and SEM images represent the same physical region.
- A low reprojection RMSE does not necessarily guarantee correct physical correspondence.
- Registration is performed in image-pixel coordinates rather than directly using calibrated physical coordinates.

## 9. Implementation Provenance

The implementation combines established geometric registration methods with OpenCV functions.

| Component | Origin | Implementation |
|---|---|---|
| Affine transformation | Classical geometric transformation | AS3R uses a 2D affine model |
| RANSAC | Fischler and Bolles (1981) | OpenCV `estimateAffine2D()` |
| Point transformation | OpenCV | `cv2.transform()` |
| Image warping | OpenCV | `cv2.warpAffine()` |
| Landmark validation | AS3R | Project-specific implementation |
| Registration RMSE | Standard reprojection-error calculation | Project-specific implementation |
| Valid overlap handling | Mask-based interpolation handling | Project-specific implementation |

The RANSAC algorithm originates from the work of Fischler and Bolles (1981).

AS3R does not reimplement the RANSAC algorithm from scratch. Instead, it uses the OpenCV implementation and provides additional registration-specific processing.

## 10. References

Fischler, M. A., & Bolles, R. C. (1981). Random sample consensus: A paradigm for model fitting with applications to image analysis and automated cartography. *Communications of the ACM*, 24(6), 381–395.

DOI: 10.1145/358669.358692

OpenCV Documentation:

- `estimateAffine2D()`
- `warpAffine()`
- `transform()`