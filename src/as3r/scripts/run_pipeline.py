from __future__ import annotations

import json

from datetime import datetime
from pathlib import Path

import numpy as np

from as3r.config import (
    AS3RConfig,
    get_config,
)

from as3r.io.afm import load_afm_xyz
from as3r.io.sem import load_sem_csv

from as3r.reconstruction.height_map import (
    height_map_to_mesh,
    save_mesh_ply,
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
# User Input
# ==========================================

def input_file_path(
    description: str,
) -> Path:
    """
    Ask the user to enter an existing file path.
    """

    while True:

        value = input(
            f"\nEnter {description} path: "
        ).strip().strip('"').strip("'")

        if not value:
            print("Path cannot be empty.")
            continue

        path = Path(value).expanduser()

        if not path.is_file():

            print(f"File does not exist: {path}")

            continue

        return path.resolve()


def input_scan_half() -> str:
    """
    Select the AFM forward scan region.
    """

    while True:

        value = input(
            "\nWhich half contains AFM forward scan? "
            "[first/last, default=first]: "
        ).strip().lower()

        if value == "":
            return "first"

        if value in ("first", "last"):
            return value

        print("Please enter 'first' or 'last'.")


# ==========================================
# Load Registration Matrix
# ==========================================

def load_transform(
    transform_path: Path,
) -> np.ndarray:
    """
    Load an AFM-to-SEM affine transformation matrix.
    """

    transform = np.load(
        transform_path,
        allow_pickle=False,
    )

    transform = np.asarray(
        transform,
        dtype=np.float64,
    )

    if transform.shape != (2, 3):

        raise ValueError(
            "Registration matrix must have shape (2, 3)."
        )

    if not np.isfinite(transform).all():

        raise ValueError(
            "Registration matrix contains invalid values."
        )

    if abs(np.linalg.det(transform[:, :2])) < 1e-12:

        raise ValueError(
            "Registration matrix is singular."
        )

    print("\nRegistration matrix loaded.")

    print(transform)

    return transform


# ==========================================
# Load Input Data
# ==========================================

def load_input_data(
    afm_path: Path,
    sem_path: Path,
    forward_scan_half: str,
):
    """
    Load AFM and SEM data.
    """

    print("\n========== Loading Data ==========")

    # Load AFM.

    print("\nLoading AFM...")

    afm = load_afm_xyz(
        afm_path,
        forward_scan_only=True,
        forward_scan_half=forward_scan_half,
    )

    print("AFM loaded successfully.")

    print("AFM shape:", afm.height_map.shape)

    print(
        "AFM height range:",
        np.nanmin(afm.height_map),
        np.nanmax(afm.height_map),
    )

    print(
        "AFM valid pixels:",
        int(afm.valid_mask.sum()),
    )

    # Load SEM.

    print("\nLoading SEM...")

    sem = load_sem_csv(
        sem_path
    )

    print("SEM loaded successfully.")

    print("SEM shape:", sem.image.shape)

    print(
        "SEM valid pixels:",
        int(sem.valid_mask.sum()),
    )

    return afm, sem


# ==========================================
# Create Output Directory
# ==========================================

def create_run_directory(
    output_root: Path,
) -> Path:
    """
    Create an independent directory for each experiment.
    """

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    run_dir = (
        output_root
        / f"run_{timestamp}"
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    return run_dir


# ==========================================
# AFM 3D Reconstruction
# ==========================================

def reconstruct_afm(
    afm,
    run_dir: Path,
):
    """
    Convert AFM height map into a 3D surface mesh.
    """

    print("\n========== AFM 3D Reconstruction ==========")

    mesh = height_map_to_mesh(
        afm
    )

    print("AFM mesh generated.")

    print("Vertices:", len(mesh.vertices))

    print("Faces:", len(mesh.faces))

    # Save PLY.

    ply_path = save_mesh_ply(
        mesh,
        run_dir / "afm_surface.ply",
        height_unit=afm.height_unit,
    )

    print("AFM mesh saved:", ply_path)

    # Save visualization.

    png_path = save_afm_surface_png(
        mesh,
        run_dir / "afm_surface.png",
        height_unit=afm.height_unit,
    )

    print("AFM visualization saved:", png_path)

    return mesh


# ==========================================
# AFM-SEM Texture Fusion
# ==========================================

def fuse_sem_texture(
    afm,
    sem,
    transform: np.ndarray,
    run_dir: Path,
):
    """
    Map SEM grayscale texture onto AFM 3D geometry.
    """

    print("\n========== AFM-SEM Texture Fusion ==========")

    textured_mesh = map_sem_texture_to_afm(
        afm=afm,
        sem=sem,
        afm_to_sem_transform=transform,
    )

    print("Texture mapping completed.")

    print(
        "Original AFM vertices:",
        textured_mesh.source_vertex_count,
    )

    print(
        "Textured vertices:",
        len(textured_mesh.vertices),
    )

    print(
        "Textured faces:",
        len(textured_mesh.faces),
    )

    coverage = (
        len(textured_mesh.vertices)
        / textured_mesh.source_vertex_count
    )

    print(
        "Texture coverage ratio:",
        coverage,
    )

    # Save textured PLY.

    ply_path = save_textured_mesh_ply(
        textured_mesh,
        run_dir / "afm_sem_textured_surface.ply",
        height_unit=afm.height_unit,
    )

    print("Textured mesh saved:", ply_path)

    # Save textured visualization.

    png_path = save_textured_surface_png(
        textured_mesh,
        run_dir / "afm_sem_textured_surface.png",
        height_unit=afm.height_unit,
    )

    print("Textured visualization saved:", png_path)

    return textured_mesh, coverage


# ==========================================
# Save Experiment Metadata
# ==========================================

def save_metadata(
    config: AS3RConfig,
    afm,
    sem,
    transform,
    afm_mesh,
    textured_mesh,
    coverage,
    afm_path,
    sem_path,
    transform_path,
    forward_scan_half,
    run_dir,
):
    """
    Save experiment information for reproducibility.
    """

    metadata = {

        "project": "AS3R",

        "experiment_time": datetime.now().isoformat(),

        "pipeline": "AFM 3D Reconstruction + SEM Texture Mapping",

        "configuration": config.to_dict(),

        "input": {

            "afm_path": str(afm_path),

            "sem_path": str(sem_path),

            "transform_path": str(transform_path),

            "forward_scan_half": forward_scan_half,

        },

        "registration": {

            "method": "manual_affine",

            "transform_direction": "AFM to SEM",

            "coordinate_convention": {

                "x": "column index",

                "y": "row index",

            },

            "transform_matrix": transform.tolist(),

        },

        "afm": {

            "shape": list(afm.height_map.shape),

            "valid_pixels": int(
                np.count_nonzero(
                    afm.valid_mask
                    & np.isfinite(afm.height_map)
                )
            ),

            "height_unit": afm.height_unit,

            "height_min": float(
                np.nanmin(afm.height_map)
            ),

            "height_max": float(
                np.nanmax(afm.height_map)
            ),

        },

        "sem": {

            "shape": list(sem.image.shape),

            "valid_pixels": int(
                np.count_nonzero(
                    sem.valid_mask
                    & np.isfinite(sem.image)
                )
            ),

        },

        "reconstruction": {

            "geometry_source": "AFM",

            "original_vertices": int(
                len(afm_mesh.vertices)
            ),

            "original_faces": int(
                len(afm_mesh.faces)
            ),

        },

        "fusion": {

            "texture_source": "SEM",

            "method": "bilinear_texture_sampling",

            "textured_vertices": int(
                len(textured_mesh.vertices)
            ),

            "textured_faces": int(
                len(textured_mesh.faces)
            ),

            "vertex_coverage_ratio": float(
                coverage
            ),

        },

        "outputs": {

            "directory": str(run_dir),

            "files": [

                "afm_surface.ply",

                "afm_surface.png",

                "afm_sem_textured_surface.ply",

                "afm_sem_textured_surface.png",

                "transform.npy",

                "pipeline_metadata.json",

            ],

        },

        "limitations": [

            "SEM texture mapping does not increase AFM height resolution.",

            "Interpolated texture values are not new SEM measurements.",

            "3D geometry is derived from original AFM measurements.",

        ],

    }

    metadata_path = (
        run_dir / "pipeline_metadata.json"
    )

    with metadata_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False,
        )

    return metadata_path


# ==========================================
# Main
# ==========================================

def main():

    print("=" * 60)

    print("AS3R - AFM and SEM 3D Reconstruction Pipeline")

    print("=" * 60)

    # ==========================================
    # 1. Load Configuration
    # ==========================================

    print("\n========== Loading Configuration ==========")

    config = get_config()

    config.validate_layout()

    config.validate_data_dir()

    config.ensure_output_dirs()

    print("Project root:", config.project_root)

    print("Storage root:", config.storage_root)

    print("Raw data:", config.data_dir)

    print("Processed:", config.processed_dir)

    print("Outputs:", config.outputs_dir)

    # Reconstruction output directory.

    reconstruction_root = (
        config.outputs_dir / "reconstruction"
    )

    print(
        "\nReconstruction output:",
        reconstruction_root,
    )

    # ==========================================
    # 2. User Input
    # ==========================================

    print("\n========== Input Files ==========")

    afm_path = input_file_path(
        "AFM TXT"
    )

    sem_path = input_file_path(
        "SEM CSV"
    )

    transform_path = input_file_path(
        "Registration transform.npy"
    )

    forward_scan_half = input_scan_half()

    # ==========================================
    # 3. Create Experiment Directory
    # ==========================================

    run_dir = create_run_directory(
        reconstruction_root
    )

    print("\nExperiment directory:")

    print(run_dir)

    # ==========================================
    # 4. Load Data
    # ==========================================

    afm, sem = load_input_data(
        afm_path,
        sem_path,
        forward_scan_half,
    )

    # ==========================================
    # 5. Load Registration
    # ==========================================

    print("\n========== Loading Registration ==========")

    transform = load_transform(
        transform_path
    )

    # Save a copy for reproducibility.

    np.save(
        run_dir / "transform.npy",
        transform,
        allow_pickle=False,
    )

    # ==========================================
    # 6. AFM 3D Reconstruction
    # ==========================================

    afm_mesh = reconstruct_afm(
        afm,
        run_dir,
    )

    # ==========================================
    # 7. SEM Texture Fusion
    # ==========================================

    textured_mesh, coverage = fuse_sem_texture(
        afm,
        sem,
        transform,
        run_dir,
    )

    # ==========================================
    # 8. Save Metadata
    # ==========================================

    print("\n========== Saving Metadata ==========")

    metadata_path = save_metadata(
        config=config,
        afm=afm,
        sem=sem,
        transform=transform,
        afm_mesh=afm_mesh,
        textured_mesh=textured_mesh,
        coverage=coverage,
        afm_path=afm_path,
        sem_path=sem_path,
        transform_path=transform_path,
        forward_scan_half=forward_scan_half,
        run_dir=run_dir,
    )

    print("Metadata saved:", metadata_path)

    # ==========================================
    # 9. Summary
    # ==========================================

    print("\n" + "=" * 60)

    print("AS3R PIPELINE COMPLETED SUCCESSFULLY")

    print("=" * 60)

    print("\nOutput directory:")

    print(run_dir)

    print("\nGenerated files:")

    for path in sorted(run_dir.iterdir()):

        if path.is_file():

            print(
                f" - {path.name}"
            )

    print("\nOriginal AFM vertices:")

    print(len(afm_mesh.vertices))

    print("\nTextured AFM vertices:")

    print(len(textured_mesh.vertices))

    print("\nTexture coverage ratio:")

    print(f"{coverage:.4%}")

    print("\nDone.")


if __name__ == "__main__":

    main()