# AS3R

## AFM–SEM Multimodal 3D Surface Reconstruction

AS3R is an open-source Python package for multimodal Atomic Force Microscopy (AFM) and Scanning Electron Microscopy (SEM) registration, reconstruction, and fusion.

This documentation summarizes the algorithms currently implemented in AS3R, including their references, advantages, and limitations.

---

# 1. Registration

## 1.1 Landmark-based Affine Registration with RANSAC

**Implementation:** `src/as3r/registration/manual_affine.py`

**Algorithm:** Manual Landmark-based Affine Registration with RANSAC.

**Reference:**

Fischler, M. A., & Bolles, R. C. (1981). Random Sample Consensus: A Paradigm for Model Fitting with Applications to Image Analysis and Automated Cartography. *Communications of the ACM, 24*(6), 381–395.

DOI: [10.1145/358669.358692](https://doi.org/10.1145/358669.358692)

**Advantages and Limitations:**

This method is simple and effective when corresponding landmarks can be manually identified in both AFM and SEM images. Affine transformation can handle translation, rotation, scaling, and shearing, while RANSAC improves robustness against incorrectly selected correspondences. However, manual landmark selection is time-consuming and depends on the quality and spatial distribution of selected points. Furthermore, a global affine transformation cannot adequately handle local or nonlinear image distortions.

---

# 2. Reconstruction

## 2.1 Height Map to Triangular Mesh

**Implementation:** `src/as3r/reconstruction/height_map.py`

**Algorithm:** Regular-grid Triangulation (Height Map to Triangular Mesh).

**Reference:**

No specific research paper is associated with this implementation. It uses a conventional grid-based triangulation method.

**Advantages and Limitations:**

This method directly converts AFM height measurements into a 3D triangular mesh while preserving the original spatial coordinates and measured heights. It is computationally efficient, straightforward to implement, and suitable for visualizing AFM surface topography. However, it does not increase height-map resolution or recover missing height information. The resulting geometric detail remains limited by the original AFM sampling resolution, and invalid measurements may produce holes in the reconstructed surface.

---

# 3. Fusion

## 3.1 SEM Texture Mapping with Bilinear Interpolation

**Implementation:** `src/as3r/fusion/texture_mapping.py`

**Algorithm:** AFM–SEM Surface Texture Mapping with Bilinear Interpolation.

**Reference:**

Wortmann, T. (2009). Fusion of AFM and SEM scans. In *2009 International Symposium on Optomechatronic Technologies (ISOT)* (pp. 40–45).

DOI: [10.1109/ISOT.2009.5326096](https://doi.org/10.1109/ISOT.2009.5326096)

**Advantages and Limitations:**

This method combines AFM-derived 3D geometry with high-resolution SEM grayscale information, providing a more detailed visual representation of the surface. Bilinear interpolation allows texture sampling at subpixel coordinates and supports smooth texture mapping. However, the method only fuses surface appearance information and does not modify AFM height measurements. Consequently, it cannot improve the actual height resolution or recover additional geometric information from SEM images. Its performance also depends on accurate AFM–SEM registration.
