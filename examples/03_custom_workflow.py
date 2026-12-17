"""
AS3R Custom Workflow Example
=============================

This example demonstrates how to independently combine
AS3R modules to build custom AFM-SEM reconstruction workflows.

Supported workflows:

1. AFM-only 3D reconstruction.
2. AFM 3D reconstruction with SEM texture mapping.

Users can freely modify the workflow according to
their research requirements.
"""

from __future__ import annotations

import numpy as np

from datetime import datetime
from pathlib import Path

from as3r.io.afm import load_afm_xyz

from as3r.reconstruction.height_map import (
    height_map_to_mesh,
    save_mesh_ply,
)

from as3r.io.sem import load_sem_csv

from as3r.fusion.texture_mapping import (
    map_sem_texture_to_afm,
    save_textured_mesh_ply,
)


# =====================================================
# 1. User Configuration
# =====================================================

AFM_PATH = Path(
    "/workspace/storage/data/your_dataset/AFM/sample.txt"
)

# Set to None if SEM texture mapping is not required.
SEM_PATH = Path(
    "/workspace/storage/data/your_dataset/SEM/sample.csv"
)

# Set to None if SEM texture mapping is not required.
TRANSFORM_PATH = Path(
    "/workspace/storage/processed/sample/transform.npy"
)

OUTPUT_ROOT = Path(
    "/workspace/storage/outputs/custom_workflow"
)

FORWARD_SCAN_ONLY = True

FORWARD_SCAN_HALF = "first"


# =====================================================
# 2. Load AFM
# =====================================================

def load_afm_data():

    print("\n========== Loading AFM ==========")

    afm = load_afm_xyz(
        AFM_PATH,
        forward_scan_only=FORWARD_SCAN_ONLY,
        forward_scan_half=FORWARD_SCAN_HALF,
    )

    print("AFM loaded successfully.")

    print("Height map shape:", afm.height_map.shape)

    print("Valid pixels:", afm.valid_mask.sum())

    print("Height unit:", afm.height_unit)

    return afm


# =====================================================
# 3. AFM 3D Reconstruction
# =====================================================

def reconstruct_afm(afm, output_dir):

    print("\n========== AFM 3D Reconstruction ==========")

    # Convert AFM height map into a triangular mesh.

    mesh = height_map_to_mesh(afm)

    print("AFM mesh generated.")

    print("Vertices:", len(mesh.vertices))

    print("Faces:", len(mesh.faces))

    # Save 3D mesh.

    mesh_path = output_dir / "afm_surface.ply"

    save_mesh_ply(
        mesh,
        mesh_path,
        height_unit=afm.height_unit,
    )

    print("AFM mesh saved:", mesh_path)

    return mesh


# =====================================================
# 4. Load SEM
# =====================================================

def load_sem_data():

    print("\n========== Loading SEM ==========")

    if SEM_PATH is None:

        return None

    if not SEM_PATH.is_file():

        raise FileNotFoundError(
            f"SEM file not found: {SEM_PATH}"
        )

    sem = load_sem_csv(SEM_PATH)

    print("SEM loaded successfully.")

    print("SEM shape:", sem.image.shape)

    print("Valid pixels:", sem.valid_mask.sum())

    return sem


# =====================================================
# 5. Load Registration Transformation
# =====================================================

def load_registration_transform():

    print("\n========== Loading Registration ==========")

    if TRANSFORM_PATH is None:

        return None

    if not TRANSFORM_PATH.is_file():

        raise FileNotFoundError(
            f"Transformation file not found: {TRANSFORM_PATH}"
        )

    transform = np.load(
        TRANSFORM_PATH,
        allow_pickle=False,
    )

    transform = np.asarray(
        transform,
        dtype=np.float64,
    )

    if transform.shape != (2, 3):

        raise ValueError(
            "Expected a 2x3 affine transformation matrix."
        )

    if not np.isfinite(transform).all():

        raise ValueError(
            "Transformation matrix contains invalid values."
        )

    if abs(np.linalg.det(transform[:, :2])) < 1e-12:

        raise ValueError(
            "Transformation matrix is singular."
        )

    print("Transformation loaded successfully.")

    print(transform)

    return transform


# =====================================================
# 6. SEM Texture Mapping
# =====================================================

def fuse_sem_texture(
    afm,
    sem,
    transform,
    output_dir,
):

    print("\n========== SEM Texture Mapping ==========")

    textured_mesh = map_sem_texture_to_afm(
        afm=afm,
        sem=sem,
        afm_to_sem_transform=transform,
    )

    print("Texture mapping completed.")

    print(
        "Textured vertices:",
        len(textured_mesh.vertices),
    )

    print(
        "Textured faces:",
        len(textured_mesh.faces),
    )

    # Save textured mesh.

    output_path = (
        output_dir / "afm_sem_textured_surface.ply"
    )

    save_textured_mesh_ply(
        textured_mesh,
        output_path,
        height_unit=afm.height_unit,
    )

    print("Textured mesh saved:", output_path)

    return textured_mesh


# =====================================================
# 7. Main Workflow
# =====================================================

def main():

    print("=" * 60)

    print("AS3R - Custom Workflow Example")

    print("=" * 60)

    # Validate AFM input.

    if not AFM_PATH.is_file():

        raise FileNotFoundError(
            f"AFM file not found: {AFM_PATH}"
        )

    # Create independent experiment directory.

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output_dir = (
        OUTPUT_ROOT / f"run_{timestamp}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    # ---------------------------------------------
    # Step 1: Load AFM
    # ---------------------------------------------

    afm = load_afm_data()

    # ---------------------------------------------
    # Step 2: Reconstruct AFM surface
    # ---------------------------------------------

    mesh = reconstruct_afm(
        afm,
        output_dir,
    )

    # ---------------------------------------------
    # Step 3: Optional SEM texture mapping
    # ---------------------------------------------

    if SEM_PATH is not None and TRANSFORM_PATH is not None:

        sem = load_sem_data()

        transform = load_registration_transform()

        textured_mesh = fuse_sem_texture(
            afm,
            sem,
            transform,
            output_dir,
        )

        print("\nAFM-SEM fusion completed.")

    elif SEM_PATH is None and TRANSFORM_PATH is None:

        print("\nAFM-only reconstruction completed.")

    else:

        raise ValueError(
            "SEM_PATH and TRANSFORM_PATH must either "
            "both be provided or both be None."
        )

    # ---------------------------------------------
    # Step 4: Final Information
    # ---------------------------------------------

    print("\n" + "=" * 60)

    print("CUSTOM WORKFLOW COMPLETED")

    print("=" * 60)

    print("AFM vertices:", len(mesh.vertices))

    print("Output directory:", output_dir)


if __name__ == "__main__":

    main()