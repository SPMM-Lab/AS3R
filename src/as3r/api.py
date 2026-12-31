"""
Public Python API for AS3R.

This module provides high-level interfaces for
AFM-SEM 3D surface reconstruction.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from as3r.io.afm import AFMData
from as3r.io.sem import SEMData

from as3r.geometry.transform import (
    validate_affine_transform,
    validate_affine_correspondences,
)


from as3r.geometry.mesh import height_map_to_mesh

from as3r.reconstruction.joint_bilateral_upsampling import (
    joint_bilateral_upsampling,
)

from as3r.reconstruction.upsample_anything import (
    upsample_anything,
)

from as3r.reconstruction.base import BaseReconstruction
from as3r.reconstruction.original import OriginalReconstruction

from as3r.registration.manual_affine import (
    ManualAffineRegistration,
)

from as3r.registration.landmarks import (
    LandmarkSet,
    load_landmarks,
)

from as3r.registration.diagnostics import (
    save_landmark_residuals_csv,
)

from as3r.fusion.texture_mapping import map_sem_texture_to_mesh

from as3r.visualization.surface import (
    save_afm_surface_png,
    save_textured_surface_png,
)

from as3r.visualization.height_map import (
    save_height_map_png,
)

from as3r.visualization.registration_plots import (
    save_registration_visualizations,
)

from as3r.io.ply import save_mesh_ply

# ==========================================
# Result Data Structure
# ==========================================

@dataclass(frozen=True)
class PairReconstructionResult:
    """
    Results returned by reconstruct_pair().
    """

    output_dir: Path

    afm_mesh_path: Path

    textured_mesh_path: Path | None

    transform_path: Path | None

    metadata_path: Path

    afm_visualization_path: Path | None

    textured_visualization_path: Path | None

    afm_vertex_count: int

    afm_face_count: int

    textured_vertex_count: int | None

    textured_face_count: int | None

    texture_coverage: float | None

    reconstructed_height_map_path: Path | None = None

    reconstructed_height_map_visualization_path: Path | None = None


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

    visualization_paths: dict[str, Path] = field(
        default_factory=dict
    )

    landmark_residuals_path: Path | None = None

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

def _validate_output_directory(
    output_dir: str | Path,
    output_names: list[str],
    *,
    overwrite: bool = False,
) -> Path:
    """
    Validate the output directory and check whether
    existing output files can be overwritten.
    """

    output_dir = Path(output_dir).expanduser().resolve()

    if output_dir.exists() and not output_dir.is_dir():
        raise NotADirectoryError(
            f"Invalid output directory: {output_dir}"
        )

    if not overwrite:

        existing_files = [
            name
            for name in output_names
            if (output_dir / name).exists()
        ]

        if existing_files:
            raise FileExistsError(
                f"Output files already exist in {output_dir}: "
                f"{', '.join(existing_files)}. "
                "Choose another directory or set overwrite=True."
            )

    return output_dir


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

    Returns:
        transform_matrix: Validated affine transformation.
        transform_source: Original file path, if provided.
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

    matrix = validate_affine_transform(matrix)

    return matrix, transform_source

# ==========================================
# Public API
# ==========================================

def reconstruct_pair(
    afm: AFMData,
    sem: SEMData | None = None,
    transform: str | Path | np.ndarray | None = None,
    *,
    output_dir: str | Path,
    reconstruction: BaseReconstruction | None = None,
    enable_texture_mapping: bool = True,
    save_visualizations: bool = True,
    overwrite: bool = False,
) -> PairReconstructionResult:
    """
    Reconstruct an AFM 3D surface and map SEM texture onto it.

    Parameters
    ----------
    afm:
        Input AFM data.

    sem:
        Input SEM data.

    reconstruction:
        Reconstruction algorithm instance.
        None uses OriginalReconstruction.

    enable_texture_mapping:
        Whether to map SEM texture onto the reconstructed
        AFM surface.

    transform:
        Path to an affine transformation .npy file,
        or an existing 2x3 NumPy transformation matrix.

        The transformation direction must be AFM to SEM.

    output_dir:
        Directory for saving reconstruction results.
        
    save_visualizations:
        Whether to save PNG visualizations.

    overwrite:
        Whether to overwrite existing AS3R output files.

    Returns
    -------
    PairReconstructionResult:
        Paths and summary information of the reconstruction.
    """

    # ==========================================
    # 1. Validate Input Paths
    # ==========================================

    if reconstruction is None:
        reconstruction = OriginalReconstruction()

    if not isinstance(reconstruction, BaseReconstruction):
        raise TypeError(
        "reconstruction must be a BaseReconstruction instance."
    )

    if (sem is None) != (transform is None):
        raise ValueError(
            "SEM data and transform must be provided together."
        )

    if reconstruction.requires_sem and sem is None:
        raise ValueError(
            f"{reconstruction.name} requires SEM data."
    )

    if enable_texture_mapping and sem is None:
        raise ValueError(
            "SEM texture mapping requires SEM data and transform."
    )

    transform_matrix = None
    transform_source = None

    if transform is not None:

        transform_matrix, transform_source = _load_transform(
            transform
        )
    # ==========================================
    # 2. Prepare Output Directory
    # ==========================================

    output_names = [
        "afm_surface.ply",
        "pipeline_metadata.json",
        "reconstructed_height_map.npz",
    ]

    if transform_matrix is not None:
        output_names.append("transform.npy")

    if enable_texture_mapping:
        output_names.append("afm_sem_textured_surface.ply")

    if save_visualizations:
        output_names.append("reconstructed_height_map.png")
        output_names.append("afm_surface.png")

        if enable_texture_mapping:
            output_names.append("afm_sem_textured_surface.png")

    output_dir = _validate_output_directory(
        output_dir=output_dir,
        output_names=output_names,
        overwrite=overwrite,
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    # ==========================================
    # 3. AFM Height Map Reconstruction
    # ==========================================

    reconstruction_result = reconstruction.reconstruct(
        afm=afm,
        sem=sem,
        afm_to_sem_transform=transform_matrix,
    )

    reconstructed_afm = reconstruction_result.afm

    texture_transform = (
        reconstruction_result.afm_to_sem_transform
    )

    # Save reconstructed height map data.

    reconstructed_height_map_path = (
        output_dir / "reconstructed_height_map.npz"
    )

    np.savez_compressed(
        reconstructed_height_map_path,
        height_map=reconstructed_afm.height_map,
        x_coordinates=reconstructed_afm.x_coordinates,
        y_coordinates=reconstructed_afm.y_coordinates,
        valid_mask=reconstructed_afm.valid_mask,
    )

    # Save reconstructed height map visualization.

    reconstructed_height_map_visualization_path = None

    if save_visualizations:

        reconstructed_height_map_visualization_path = (
            output_dir / "reconstructed_height_map.png"
        )

        afm_valid = (
            afm.valid_mask
            & np.isfinite(afm.height_map)
        )

        afm_vmin, afm_vmax = np.percentile(
            afm.height_map[afm_valid],
            [1, 99],
        )
 
        save_height_map_png(
            afm=reconstructed_afm,
            path=reconstructed_height_map_visualization_path,
            vmin=afm_vmin,
            vmax=afm_vmax,
        )

        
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
        vertices=afm_mesh.vertices,
        faces=afm_mesh.faces,
        path=afm_mesh_path,
        height_unit=afm.height_unit,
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

        textured_mesh = map_sem_texture_to_mesh(
            mesh=afm_mesh,
            sem=sem,
            afm_to_sem_transform=texture_transform,
        )

        textured_mesh_path = (
            output_dir / "afm_sem_textured_surface.ply"
        )

        save_mesh_ply(
            vertices=textured_mesh.vertices,
            faces=textured_mesh.faces,
            path=textured_mesh_path,
            colors=textured_mesh.colors,
            sem_intensity=textured_mesh.sem_intensity,
            texture_coordinates=textured_mesh.texture_coordinates,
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

    transform_path = None

    if transform_matrix is not None:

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

    sem_valid = None

    if sem is not None:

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

    if reconstruction_result.metadata.get("guidance_source") == "SEM":

        pipeline = "SEM-guided AFM Height Map Reconstruction"

        limitations = [
            "Reconstructed heights are estimated values.",
            "SEM intensity edges may not correspond to actual "
            "height discontinuities.",
            "Upsampling does not create new AFM measurements.",
        ]

    elif reconstruction_result.method == "bilinear_upsampling":

        pipeline = "AFM Bilinear Height Map Reconstruction"

        limitations = [
            "Reconstructed heights are interpolated values.",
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

            "afm_path": str(afm.source_path),

            "sem_path": (
                str(sem.source_path)
                if sem is not None else None
            ),
    
            "transform_source": transform_source,

        },


        "registration": (
            {

            "method": "provided_affine_transform",

            "transform_direction": "AFM to SEM",

            "transform_matrix": transform_matrix.tolist(),
            }
            if transform_matrix is not None else None
        ),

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

        "sem": (
            {

            "shape": list(sem.image.shape),

            "valid_pixels": int(
                np.count_nonzero(sem_valid)
            ),
            }
              if sem is not None else None
        ),

        "reconstruction": {
            **reconstruction_result.metadata,

            "method": reconstruction_result.method,

            "geometry_source": "AFM",

            "original_shape": list(afm.height_map.shape),

            "reconstructed_shape": list(
                reconstructed_afm.height_map.shape
            ),

            "transform_matrix": (
                texture_transform.tolist()
                if texture_transform is not None else None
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
            _to_jsonable(metadata),
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # ==========================================
    # 11. Return Results
    # ==========================================

    return PairReconstructionResult(

        output_dir=output_dir,

        afm_mesh_path=afm_mesh_path,

        textured_mesh_path=textured_mesh_path,

        transform_path=transform_path,

        metadata_path=metadata_path,

        afm_visualization_path=afm_visualization_path,

        reconstructed_height_map_path=reconstructed_height_map_path,

        reconstructed_height_map_visualization_path=(
            reconstructed_height_map_visualization_path
        ),

        textured_visualization_path=textured_visualization_path,

        afm_vertex_count=len(afm_mesh.vertices),

        afm_face_count=len(afm_mesh.faces),

        textured_vertex_count=textured_vertex_count,

        textured_face_count=textured_face_count,

        texture_coverage=texture_coverage,

    )



def register_pair(
    afm: AFMData,
    sem: SEMData,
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
    ransac_reproj_threshold: float = 3.0,
    max_iters: int = 2000,
    confidence: float = 0.99,
    refine_iters: int = 10,
    save_visualizations: bool = True,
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

    if registration_method not in (
        "manual_affine",
        "vismatch",
    ):
        raise ValueError(
            f"Unsupported registration method: "
            f"{registration_method}"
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
    landmark_residuals_path = None

    visualization_paths: dict[str, Path] = {}

    if output_dir is not None:

        output_names = [
            "transform.npy",
            "registered_afm.npy",
            "overlap_mask.npy",
            "registration_metadata.json",
            "landmark_residuals.csv",
        ]

        if save_visualizations:

            output_names.extend([
                "afm_original.png",
                "sem_original.png",
                "registered_afm.png",
                "registration_overlay.png",
                "registration_edge_overlay.png",
                "landmark_diagnostics.png",
            ])

        result_dir = _validate_output_directory(
            output_dir=output_dir,
            output_names=output_names,
            overwrite=overwrite,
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

        moving_points, reference_points = validate_affine_correspondences(
            moving_points=landmark_set.moving_points,
            reference_points=landmark_set.reference_points,
            moving_shape=moving_shape,
            reference_shape=reference_shape,
            min_points=4,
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

    if afm.valid_mask.shape != afm.height_map.shape:
        raise ValueError("Invalid AFM mask shape.")

    if sem.valid_mask.shape != sem.image.shape:
        raise ValueError("Invalid SEM mask shape.")

    moving = np.where(
        afm.valid_mask & np.isfinite(afm.height_map),
        afm.height_map,
        np.nan,
    )

    reference = np.where(
        sem.valid_mask & np.isfinite(sem.image),
        sem.image,
        np.nan,
    )

    registration_result = registration.register(
        moving=moving,
        reference=reference,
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
    # Collect Registration Metadata
    # ==========================================

    registration_metadata = _to_jsonable(
        registration_result.metadata
    )

    moving_points = np.asarray(
        registration_metadata["moving_points"],
        dtype=np.float64,
    )

    reference_points = np.asarray(
        registration_metadata["reference_points"],
        dtype=np.float64,
    )

    inlier_mask = np.asarray(
        registration_metadata["inlier_mask"],
        dtype=bool,
    )

    overlap_pixels = int(
        np.count_nonzero(overlap_mask)
    )

    metadata = {
        **registration_metadata,

        "project": "AS3R",

        "method": registration_result.method,

        "moving_image": str(afm.source_path),

        "reference_image": str(sem.source_path),

        "moving_shape": list(moving_shape),

        "reference_shape": list(reference_shape),

        "transform_direction": "AFM to SEM",

        "transform_matrix": transform.tolist(),

        "overlap_pixels": overlap_pixels,

        "overlap_fraction_of_sem": (
            overlap_pixels / sem.image.size
        ),

        "afm_height_unit": afm.height_unit,

        "sem_pixel_size_x": sem.pixel_size_x,

        "sem_pixel_size_y": sem.pixel_size_y,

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

        landmark_residuals_path = save_landmark_residuals_csv(
            diagnostics=registration_metadata,
            path=result_dir / "landmark_residuals.csv",
        )

        if save_visualizations:

            visualization_paths = save_registration_visualizations(
                afm=afm,
                sem=sem,
                registered_afm=registered_afm,
                overlap_mask=overlap_mask,
                output_dir=result_dir,
                moving_points=moving_points,
                reference_points=reference_points,
                inlier_mask=inlier_mask,
                annotate_points=(
                    registration_method == "manual_affine"
            ),
        )

        metadata["output_dir"] = str(result_dir)

        metadata["outputs"] = [
                transform_path.name,
                registered_afm_path.name,
                overlap_mask_path.name,
                metadata_path.name,
                landmark_residuals_path.name,
        ]

        metadata["outputs"].extend(
                path.name
                for path in visualization_paths.values()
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

        visualization_paths=visualization_paths,

        landmark_residuals_path=landmark_residuals_path,

    )