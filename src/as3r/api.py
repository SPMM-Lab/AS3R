"""
Public Python API for AS3R.

This module provides high-level interfaces for
AFM-SEM 3D surface reconstruction.
"""

from __future__ import annotations

import json

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from as3r.io.afm import load_afm_xyz
from as3r.io.sem import load_sem_csv

from as3r.reconstruction.height_map import (
    height_map_to_mesh,
    save_mesh_ply,
)

from as3r.reconstruction.joint_bilateral_upsampling import (
    joint_bilateral_upsampling,
)

from as3r.registration.manual_affine import (
    ManualAffineRegistration,
)

from as3r.registration.landmarks import (
    LandmarkSet,
    load_landmarks,
)

from as3r.fusion.texture_mapping import (
    map_sem_texture_to_afm,
    save_textured_mesh_ply,
)

from as3r.visualization.surface import (
    save_afm_surface_png,
    save_textured_surface_png,
)


# ==========================================
# Result Data Structure
# ==========================================

@dataclass(frozen=True)
class ReconstructionResult:
    """
    Results returned by reconstruct_pair().
    """

    output_dir: Path

    afm_mesh_path: Path

    textured_mesh_path: Path | None

    transform_path: Path

    metadata_path: Path

    afm_visualization_path: Path | None

    textured_visualization_path: Path | None

    afm_vertex_count: int

    afm_face_count: int

    textured_vertex_count: int | None

    textured_face_count: int | None

    texture_coverage: float | None

    reconstructed_height_map_path: Path | None = None


@dataclass(frozen=True)
class PairRegistrationResult:
    """
    Results returned by register_pair().
    """

    transform: np.ndarray

    registered_afm: np.ndarray

    overlap_mask: np.ndarray

    metadata: dict[str, Any]

    output_dir: Path | None

    transform_path: Path | None

    registered_afm_path: Path | None

    overlap_mask_path: Path | None

    metadata_path: Path | None


# ==========================================
# Internal Helpers
# ==========================================

def _validate_input_file(
    path: str | Path,
    description: str,
) -> Path:
    """
    Validate and normalize an input file path.
    """

    path = Path(path).expanduser()

    if not path.is_file():

        raise FileNotFoundError(
            f"{description} file does not exist: {path}"
        )

    return path.resolve()


def _to_jsonable(value: Any) -> Any:
    """
    Convert NumPy objects and Paths into JSON-compatible objects.
    """

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, dict):
        return {
            str(key): _to_jsonable(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            _to_jsonable(item)
            for item in value
        ]

    return value


def _load_transform(
    transform: str | Path | np.ndarray,
) -> tuple[np.ndarray, str | None]:
    """
    Load and validate an AFM-to-SEM affine transformation.

    Parameters
    ----------
    transform:
        A path to a .npy file or a 2x3 NumPy array.

    Returns
    -------
    transform_matrix:
        Validated affine transformation matrix.

    transform_source:
        Original transformation file path, if provided.
    """

    transform_source = None

    if isinstance(transform, (str, Path)):

        transform_path = _validate_input_file(
            transform,
            "Registration transform",
        )

        matrix = np.load(
            transform_path,
            allow_pickle=False,
        )

        transform_source = str(transform_path)

    else:

        matrix = transform

    matrix = np.asarray(
        matrix,
        dtype=np.float64,
    )

    if matrix.shape != (2, 3):

        raise ValueError(
            "The affine transformation must have shape (2, 3)."
        )

    if not np.isfinite(matrix).all():

        raise ValueError(
            "The transformation matrix contains invalid values."
        )

    if abs(np.linalg.det(matrix[:, :2])) < 1e-12:

        raise ValueError(
            "The transformation matrix is singular."
        )

    return matrix, transform_source


# ==========================================
# Public API
# ==========================================

def reconstruct_pair(
    afm_path: str | Path,
    sem_path: str | Path,
    transform: str | Path | np.ndarray,
    output_dir: str | Path,
    *,
    forward_scan_only: bool = True,
    forward_scan_half: Literal["first", "last"] = "first",
    enable_texture_mapping: bool = True,
    save_visualizations: bool = True,
    overwrite: bool = False,
    reconstruction_method: Literal[
        "original",
        "joint_bilateral_upsampling",
    ] = "original",
    scale_factor: int = 2,
    radius: int = 2,
    sigma_spatial: float = 1.0,
    sigma_range: float = 0.1,
) -> ReconstructionResult:
    """
    Reconstruct an AFM 3D surface and map SEM texture onto it.

    Parameters
    ----------
    afm_path:
        Path to the original AFM TXT file.

    sem_path:
        Path to the SEM CSV file.

    transform:
        Path to an affine transformation .npy file,
        or an existing 2x3 NumPy transformation matrix.

        The transformation direction must be AFM to SEM.

    output_dir:
        Directory for saving reconstruction results.

    forward_scan_only:
        Whether to use only the AFM forward scan.

    forward_scan_half:
        Select the half containing the forward scan.
        Options: "first" or "last".

    save_visualizations:
        Whether to save PNG visualizations.

    overwrite:
        Whether to overwrite existing AS3R output files.

    Returns
    -------
    ReconstructionResult:
        Paths and summary information of the reconstruction.
    """

    # ==========================================
    # 1. Validate Input Paths
    # ==========================================

    afm_path = _validate_input_file(
        afm_path,
        "AFM",
    )

    sem_path = _validate_input_file(
        sem_path,
        "SEM",
    )

    transform_matrix, transform_source = _load_transform(
        transform
    )

    if forward_scan_half not in ("first", "last"):

        raise ValueError(
            "forward_scan_half must be 'first' or 'last'."
        )

    if reconstruction_method not in (
        "original",
        "joint_bilateral_upsampling",
    ):
        raise ValueError("Unknown reconstruction method.")


    # ==========================================
    # 2. Prepare Output Directory
    # ==========================================

    output_dir = Path(
        output_dir
    ).expanduser().resolve()

    output_names = [
        "afm_surface.ply",
    ]

    if enable_texture_mapping:
        output_names.append("afm_sem_textured_surface.ply")

    output_names.extend([
        "transform.npy",
        "pipeline_metadata.json",
    ])

    if reconstruction_method == "joint_bilateral_upsampling":
        output_names.append("reconstructed_height_map.npz")


    if save_visualizations:
        output_names.append("afm_surface.png")

        if enable_texture_mapping:
            output_names.append("afm_sem_textured_surface.png")

    existing_files = [
        output_dir / name
        for name in output_names
        if (output_dir / name).exists()
    ]

    if existing_files and not overwrite:

        raise FileExistsError(
            "AS3R output files already exist. "
            "Choose another output directory or set overwrite=True."
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ==========================================
    # 3. Load AFM
    # ==========================================

    afm = load_afm_xyz(
        afm_path,
        forward_scan_only=forward_scan_only,
        forward_scan_half=forward_scan_half,
    )

    # ==========================================
    # 4. Load SEM
    # ==========================================

    sem = load_sem_csv(
        sem_path
    )

    # ==========================================
    # 5. AFM Height Map Reconstruction
    # ==========================================

    reconstructed_afm = afm

    # Keep the original registration transform unchanged.
    texture_transform = transform_matrix.copy()

    reconstructed_height_map_path = None

    if reconstruction_method == "joint_bilateral_upsampling":

        from as3r.reconstruction.joint_bilateral_upsampling import (
            joint_bilateral_upsampling,
        )

        result = joint_bilateral_upsampling(
            afm=afm,
            sem=sem,
            afm_to_sem_transform=transform_matrix,
            scale_factor=scale_factor,
            radius=radius,
            sigma_spatial=sigma_spatial,
            sigma_range=sigma_range,
        )

        reconstructed_afm = replace(
            afm,
            height_map=result.height_map,
            x_coordinates=result.x_coordinates,
            y_coordinates=result.y_coordinates,
            valid_mask=result.valid_mask,
        )

        reconstructed_height_map_path = (
            output_dir / "reconstructed_height_map.npz"
        )

        

        # Adjust the transformation for the
        # high-resolution AFM pixel coordinates.

        texture_transform[:, :2] /= scale_factor
    # ==========================================
    # 6. AFM 3D Reconstruction
    # ==========================================

    afm_mesh = height_map_to_mesh(
        reconstructed_afm
    )

    afm_mesh_path = (
        output_dir / "afm_surface.ply"
    )

    save_mesh_ply(
        afm_mesh,
        afm_mesh_path,
        height_unit=afm.height_unit,
    )

    if reconstructed_height_map_path is not None:

        np.savez_compressed(
                    reconstructed_height_map_path,
                    height_map=reconstructed_afm.height_map,
                    x_coordinates=reconstructed_afm.x_coordinates,
                    y_coordinates=reconstructed_afm.y_coordinates,
                    valid_mask=reconstructed_afm.valid_mask,
                )



    # ==========================================
    # 7. SEM Texture Mapping  (Optional)
    # ==========================================

    textured_mesh = None
    textured_mesh_path = None
    textured_vertex_count = None
    textured_face_count = None
    texture_coverage = None

    if enable_texture_mapping:

        textured_mesh = map_sem_texture_to_afm(
            afm=reconstructed_afm,
            sem=sem,
            afm_to_sem_transform=texture_transform,
        )

        textured_mesh_path = (
            output_dir / "afm_sem_textured_surface.ply"
        )

        save_textured_mesh_ply(
            textured_mesh,
            textured_mesh_path,
            height_unit=afm.height_unit,
        )

        source_vertex_count = int(
            textured_mesh.source_vertex_count
        )

        if source_vertex_count <= 0:
            raise ValueError(
                "The source AFM mesh contains no vertices."
            )

        textured_vertex_count = len(
            textured_mesh.vertices
        )

        textured_face_count = len(
            textured_mesh.faces
        )

        texture_coverage = (
            textured_vertex_count
            / source_vertex_count
        )

    # ==========================================
    # 8. Save Visualizations
    # ==========================================

    afm_visualization_path = None

    textured_visualization_path = None

    if save_visualizations:

        afm_visualization_path = (
            output_dir / "afm_surface.png"
        )

        save_afm_surface_png(
            afm_mesh,
            afm_visualization_path,
            height_unit=afm.height_unit,
        )

        if textured_mesh is not None:

            textured_visualization_path = (
                output_dir / "afm_sem_textured_surface.png"
            )

            save_textured_surface_png(
                textured_mesh,
                textured_visualization_path,
                height_unit=afm.height_unit,
            )

    # ==========================================
    # 9. Save Transformation Matrix
    # ==========================================

    transform_path = (
        output_dir / "transform.npy"
    )

    np.save(
        transform_path,
        transform_matrix,
        allow_pickle=False,
    )

    # ==========================================
    # 10. Collect Metadata
    # ==========================================

    afm_valid = (
        np.asarray(afm.valid_mask, dtype=bool)
        & np.isfinite(afm.height_map)
    )

    sem_valid = (
        np.asarray(sem.valid_mask, dtype=bool)
        & np.isfinite(sem.image)
    )

    reconstructed_valid = (
        np.asarray(reconstructed_afm.valid_mask, dtype=bool)
        & np.isfinite(reconstructed_afm.height_map)
    )

    valid_heights = afm.height_map[afm_valid]
    reconstructed_heights = (
        reconstructed_afm.height_map[reconstructed_valid]
    )

    if reconstruction_method == "joint_bilateral_upsampling":

        pipeline = "SEM-guided AFM Height Map Reconstruction"

        limitations = [
            "Reconstructed heights are estimated values.",
            "SEM intensity edges may not correspond to actual "
            "height discontinuities.",
            "Upsampling does not create new AFM measurements.",
        ]

    else:

        pipeline = "AFM 3D Reconstruction"

        limitations = [
            "3D geometry is derived from original AFM measurements.",
        ]

    if enable_texture_mapping:

        pipeline += " + SEM Texture Mapping"

        limitations.extend([
            "SEM texture mapping does not increase AFM height resolution.",
            "Interpolated texture values are not new SEM measurements.",
        ])


    metadata = {

        "project": "AS3R",

        "experiment_time": datetime.now().isoformat(),

        "pipeline": pipeline,

        "input": {

            "afm_path": str(afm_path),

            "sem_path": str(sem_path),

            "transform_source": transform_source,

            "forward_scan_only": forward_scan_only,

            "forward_scan_half": forward_scan_half,

        },

        "registration": {

            "method": "provided_affine_transform",

            "transform_direction": "AFM to SEM",

            "transform_matrix": transform_matrix.tolist(),

        },

        "afm": {

            "shape": list(afm.height_map.shape),

            "valid_pixels": int(
                np.count_nonzero(afm_valid)
            ),

            "height_unit": afm.height_unit,

            "height_min": (
                float(valid_heights.min())
                if valid_heights.size else None
            ),

            "height_max": (
                float(valid_heights.max())
                if valid_heights.size else None
            ),

        },

        "sem": {

            "shape": list(sem.image.shape),

            "valid_pixels": int(
                np.count_nonzero(sem_valid)
            ),

        },

        "reconstruction": {
            "method": reconstruction_method,

            "geometry_source": "AFM",

            "original_shape": list(afm.height_map.shape),

            "reconstructed_shape": list(
                reconstructed_afm.height_map.shape
            ),

            "height_unit": afm.height_unit,
            "height_min": (
                float(reconstructed_heights.min())
                if reconstructed_heights.size else None
            ),
            "height_max": (
                float(reconstructed_heights.max())
                if reconstructed_heights.size else None
            ),

            "vertices": len(afm_mesh.vertices),

            "faces": len(afm_mesh.faces),

        },

        "fusion": {
            "enabled": enable_texture_mapping,
        },

        "outputs": {

            "directory": str(output_dir),

            "files": [

                name
                for name in output_names

            ],

        },

        "limitations": limitations,

    }

    if reconstruction_method == "joint_bilateral_upsampling":

        metadata["reconstruction"]["parameters"] = {
            "scale_factor": scale_factor,
            "radius": radius,
            "sigma_spatial": sigma_spatial,
            "sigma_range": sigma_range,
        }

        metadata["reconstruction"]["guidance_source"] = "SEM"

    if enable_texture_mapping:

        metadata["fusion"].update({
            "texture_source": "SEM",
            "method": "bilinear_texture_sampling",
            "transform_matrix": texture_transform.tolist(),
            "vertices": textured_vertex_count,
            "faces": textured_face_count,
            "vertex_coverage_ratio": texture_coverage,
        })

    metadata_path = (
        output_dir / "pipeline_metadata.json"
    )

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # ==========================================
    # 11. Return Results
    # ==========================================

    return ReconstructionResult(

        output_dir=output_dir,

        afm_mesh_path=afm_mesh_path,

        textured_mesh_path=textured_mesh_path,

        transform_path=transform_path,

        metadata_path=metadata_path,

        afm_visualization_path=afm_visualization_path,

        reconstructed_height_map_path=reconstructed_height_map_path,

        textured_visualization_path=textured_visualization_path,

        afm_vertex_count=len(afm_mesh.vertices),

        afm_face_count=len(afm_mesh.faces),

        textured_vertex_count=textured_vertex_count,

        textured_face_count=textured_face_count,

        texture_coverage=texture_coverage,

    )


def register_pair(
    afm_path: str | Path,
    sem_path: str | Path,
    landmarks: str | Path | LandmarkSet | None = None,
    *,
    registration_method: Literal[
        "manual_affine",
        "vismatch",
    ] = "manual_affine",
    matcher_name: str = "minima-loftr",
    device: str = "cuda",
    max_image_size: int | None = None,
    output_dir: str | Path | None = None,
    forward_scan_only: bool = True,
    forward_scan_half: Literal["first", "last"] = "first",
    ransac_reproj_threshold: float = 3.0,
    max_iters: int = 2000,
    confidence: float = 0.99,
    refine_iters: int = 10,
    overwrite: bool = False,
) -> PairRegistrationResult:
    """
    Register an AFM image to an SEM image.

    Supported registration methods:
        manual_affine:
            Manual landmark-based affine registration.

        vismatch:
            Automatic feature matching using VisMatch,
            followed by affine registration.

    Parameters
    ----------
    afm_path:
        Path to the original AFM TXT file.

    sem_path:
        Path to the SEM CSV file.

    landmarks:
        Landmark JSON path or LandmarkSet.
        Required for manual_affine registration.

    registration_method:
        Registration backend.

    matcher_name:
        Feature matching model used by VisMatch.

    device:
        Computing device for VisMatch.

    max_image_size:
        Optional maximum image side length for VisMatch.
        None preserves the original input image size.

    Returns
    -------
    PairRegistrationResult
        Registration matrix, registered AFM image,
        overlap mask and metadata.
    """

    # ==========================================
    # 1. Validate Inputs
    # ==========================================

    afm_path = _validate_input_file(
        afm_path,
        "AFM",
    )

    sem_path = _validate_input_file(
        sem_path,
        "SEM",
    )

    if registration_method not in (
        "manual_affine",
        "vismatch",
    ):
        raise ValueError(
            f"Unsupported registration method: "
            f"{registration_method}"
        )

    if forward_scan_half not in ("first", "last"):
        raise ValueError(
            "forward_scan_half must be 'first' or 'last'."
        )

    if (
        registration_method == "manual_affine"
        and landmarks is None
    ):
        raise ValueError(
            "landmarks are required for manual_affine registration."
        )

    if (
        registration_method == "vismatch"
        and landmarks is not None
    ):
        raise ValueError(
            "landmarks must not be provided for VisMatch registration."
        )

    # ==========================================
    # 2. Load AFM
    # ==========================================

    afm = load_afm_xyz(
        afm_path,
        forward_scan_only=forward_scan_only,
        forward_scan_half=forward_scan_half,
    )

    # ==========================================
    # 3. Load SEM
    # ==========================================

    sem = load_sem_csv(sem_path)

    moving_shape = tuple(afm.height_map.shape)
    reference_shape = tuple(sem.image.shape)

    # ==========================================
    # 4. Prepare Output Directory
    # ==========================================

    result_dir = None
    transform_path = None
    registered_afm_path = None
    overlap_mask_path = None
    metadata_path = None

    if output_dir is not None:

        result_dir = Path(
            output_dir
        ).expanduser().resolve()

        output_names = [
            "transform.npy",
            "registered_afm.npy",
            "overlap_mask.npy",
            "registration_metadata.json",
        ]

        existing_files = [
            result_dir / name
            for name in output_names
            if (result_dir / name).exists()
        ]

        if existing_files and not overwrite:

            raise FileExistsError(
                "Registration output files already exist. "
                "Choose another directory or set overwrite=True."
            )

    # ==========================================
    # 5. Registration Parameters
    # ==========================================

    landmarks_path = None

    registration_kwargs = {
        "ransac_reproj_threshold": ransac_reproj_threshold,
        "max_iters": max_iters,
        "confidence": confidence,
        "refine_iters": refine_iters,
    }

    # ==========================================
    # 6. Select Registration Backend
    # ==========================================

    if registration_method == "manual_affine":

        # Load manually selected landmarks.
        if isinstance(landmarks, (str, Path)):

            landmarks_path = _validate_input_file(
                landmarks,
                "Landmarks JSON",
            )

            landmark_set = load_landmarks(
                landmarks_path,
                moving_shape=moving_shape,
                reference_shape=reference_shape,
            )

        elif isinstance(landmarks, LandmarkSet):

            landmark_set = landmarks

        else:

            raise TypeError(
                "landmarks must be a JSON path or LandmarkSet."
            )

        if tuple(landmark_set.moving_shape) != moving_shape:
            raise ValueError(
                "Landmark moving_shape does not match "
                "AFM image shape."
            )

        if tuple(landmark_set.reference_shape) != reference_shape:
            raise ValueError(
                "Landmark reference_shape does not match "
                "SEM image shape."
            )

        moving_points = np.asarray(
            landmark_set.moving_points,
            dtype=np.float64,
        )

        reference_points = np.asarray(
            landmark_set.reference_points,
            dtype=np.float64,
        )

        if moving_points.ndim != 2 or moving_points.shape[1] != 2:
            raise ValueError(
                "AFM landmarks must have shape (N, 2)."
            )

        if reference_points.shape != moving_points.shape:
            raise ValueError(
                "AFM and SEM landmark arrays must "
                "have the same shape."
            )

        if len(moving_points) < 4:
            raise ValueError(
                "At least four corresponding landmark "
                "pairs are required."
            )

        if not np.isfinite(moving_points).all():
            raise ValueError(
                "AFM landmarks contain invalid coordinates."
            )

        if not np.isfinite(reference_points).all():
            raise ValueError(
                "SEM landmarks contain invalid coordinates."
            )

        registration = ManualAffineRegistration()

        registration_kwargs.update({
            "moving_points": moving_points,
            "reference_points": reference_points,
        })

    elif registration_method == "vismatch":

        # Import VisMatch backend only when requested.
        from as3r.registration.vismatch import (
            VisMatchRegistration,
        )

        registration = VisMatchRegistration(
            matcher_name=matcher_name,
            device=device,
            max_image_size=max_image_size,
        )

    # ==========================================
    # 7. Run Registration
    # ==========================================

    registration_result = registration.register(
        moving=afm.height_map,
        reference=sem.image,
        **registration_kwargs,
    )

    transform = np.asarray(
        registration_result.transform,
        dtype=np.float64,
    )

    registered_afm = np.asarray(
        registration_result.registered_moving,
    )

    overlap_mask = np.asarray(
        registration_result.overlap_mask,
        dtype=bool,
    )

    # ==========================================
    # 8. Collect Registration Metadata
    # ==========================================

    registration_metadata = _to_jsonable(
        registration_result.metadata
    )

    # Retrieve automatically matched points.
    if registration_method == "vismatch":

        moving_points = np.asarray(
            registration_metadata["moving_points"],
            dtype=np.float64,
        )

        reference_points = np.asarray(
            registration_metadata["reference_points"],
            dtype=np.float64,
        )

    inlier_mask = registration_metadata.get(
        "inlier_mask"
    )

    if inlier_mask is not None:

        num_inliers = int(
            np.count_nonzero(inlier_mask)
        )

    else:

        num_inliers = registration_metadata.get(
            "num_inliers"
        )

    overlap_pixels = int(
        np.count_nonzero(overlap_mask)
    )

    metadata = {

        "project": "AS3R",

        "method": registration_result.method,

        "moving_image": str(afm_path),

        "reference_image": str(sem_path),

        "moving_shape": list(moving_shape),

        "reference_shape": list(reference_shape),

        "forward_scan_only": forward_scan_only,

        "forward_scan_half": forward_scan_half,

        "transform_direction": "AFM to SEM",

        "transform_matrix": transform.tolist(),

        "num_points": len(moving_points),

        "num_inliers": num_inliers,

        "overlap_pixels": overlap_pixels,

        "overlap_fraction_of_sem": (
            overlap_pixels / sem.image.size
        ),

        "moving_points": moving_points.tolist(),

        "reference_points": reference_points.tolist(),

        "landmarks_path": (
            str(landmarks_path)
            if landmarks_path is not None
            else None
        ),

        "ransac": {
            "reprojection_threshold": ransac_reproj_threshold,
            "max_iters": max_iters,
            "confidence": confidence,
            "refine_iters": refine_iters,
        },

        "registration_details": registration_metadata,

    }

    # ==========================================
    # 9. Save Registration Results
    # ==========================================

    if result_dir is not None:

        result_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        transform_path = (
            result_dir / "transform.npy"
        )

        registered_afm_path = (
            result_dir / "registered_afm.npy"
        )

        overlap_mask_path = (
            result_dir / "overlap_mask.npy"
        )

        metadata_path = (
            result_dir / "registration_metadata.json"
        )

        np.save(
            transform_path,
            transform,
            allow_pickle=False,
        )

        np.save(
            registered_afm_path,
            registered_afm,
            allow_pickle=False,
        )

        np.save(
            overlap_mask_path,
            overlap_mask,
            allow_pickle=False,
        )

        metadata["output_dir"] = str(result_dir)

        metadata["outputs"] = [
            "transform.npy",
            "registered_afm.npy",
            "overlap_mask.npy",
            "registration_metadata.json",
        ]

        metadata_path.write_text(
            json.dumps(
                metadata,
                indent=4,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    # ==========================================
    # 10. Return Results
    # ==========================================

    return PairRegistrationResult(

        transform=transform,

        registered_afm=registered_afm,

        overlap_mask=overlap_mask,

        metadata=metadata,

        output_dir=result_dir,

        transform_path=transform_path,

        registered_afm_path=registered_afm_path,

        overlap_mask_path=overlap_mask_path,

        metadata_path=metadata_path,

    )