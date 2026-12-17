"""
AS3R Basic Usage Example
========================

This example demonstrates how to:

1. Load AFM and SEM data.
2. Generate a landmark selection interface.
3. Perform manual affine registration.
4. Reconstruct an AFM 3D surface.
5. Map SEM grayscale texture onto the AFM surface.

Users only need to modify the input paths below.
"""

from datetime import datetime
from pathlib import Path

from as3r import (
    register_pair,
    reconstruct_pair,
)

from as3r.io.afm import load_afm_xyz
from as3r.io.sem import load_sem_csv

from as3r.registration.landmarks import (
    create_landmark_selector,
)


# =====================================================
# 1. User Configuration
# =====================================================

# AFM original TXT file.
AFM_PATH = Path(
    "/workspace/storage/data/your_dataset/AFM/sample.txt"
)

# SEM original CSV file.
SEM_PATH = Path(
    "/workspace/storage/data/your_dataset/SEM/sample.csv"
)

# Output directory.
OUTPUT_ROOT = Path(
    "/workspace/storage/outputs/as3r_examples"
)

# Select the AFM forward scan region.
# Options: "first" or "last".
FORWARD_SCAN_HALF = "first"


# =====================================================
# 2. Validate Input Files
# =====================================================

def validate_inputs():

    if not AFM_PATH.is_file():

        raise FileNotFoundError(
            f"AFM file not found: {AFM_PATH}"
        )

    if not SEM_PATH.is_file():

        raise FileNotFoundError(
            f"SEM file not found: {SEM_PATH}"
        )

    if FORWARD_SCAN_HALF not in ("first", "last"):

        raise ValueError(
            "FORWARD_SCAN_HALF must be 'first' or 'last'."
        )


# =====================================================
# 3. Create Experiment Directory
# =====================================================

def create_experiment_directory():

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    run_dir = (
        OUTPUT_ROOT
        / f"sample_{timestamp}"
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    return run_dir


# =====================================================
# 4. Generate Landmark Selection Interface
# =====================================================

def prepare_landmarks(run_dir):

    print("\n========== Loading AFM and SEM ==========")

    afm = load_afm_xyz(
        AFM_PATH,
        forward_scan_only=True,
        forward_scan_half=FORWARD_SCAN_HALF,
    )

    sem = load_sem_csv(
        SEM_PATH
    )

    print("AFM shape:", afm.height_map.shape)

    print("SEM shape:", sem.image.shape)

    # Generate browser-based landmark selector.

    landmark_dir = run_dir / "landmarks"

    html_path = create_landmark_selector(

        moving=afm.height_map,

        reference=sem.image,

        output_dir=landmark_dir,

        moving_name="AFM",

        reference_name="SEM",

    )

    print("\nLandmark selector generated:")

    print(html_path)

    landmarks_path = (
        landmark_dir / "landmarks.json"
    )

    print("\nPlease perform the following steps:")

    print("1. Open the HTML file in Windows Chrome or Edge.")

    print("2. Select corresponding points in AFM and SEM.")

    print("3. Select at least four point pairs.")

    print("4. Download landmarks.json.")

    print("5. Save landmarks.json to:")

    print(landmarks_path)

    input(
        "\nPress Enter after saving landmarks.json..."
    )

    if not landmarks_path.is_file():

        raise FileNotFoundError(
            f"Landmarks file not found: {landmarks_path}"
        )

    return landmarks_path


# =====================================================
# 5. AFM-SEM Registration
# =====================================================

def perform_registration(
    landmarks_path,
    run_dir,
):

    print("\n========== AFM-SEM Registration ==========")

    registration = register_pair(

        afm_path=AFM_PATH,

        sem_path=SEM_PATH,

        landmarks=landmarks_path,

        output_dir=run_dir / "registration",

        forward_scan_only=True,

        forward_scan_half=FORWARD_SCAN_HALF,

    )

    print("\nRegistration completed.")

    print("\nTransformation matrix:")

    print(registration.transform)

    print(
        "\nNumber of inliers:",
        registration.metadata.get("num_inliers"),
    )

    print(
        "\nRegistration results:",
        registration.output_dir,
    )

    return registration


# =====================================================
# 6. AFM 3D Reconstruction and SEM Texture Fusion
# =====================================================

def perform_reconstruction(
    registration,
    run_dir,
):

    print("\n========== AFM 3D Reconstruction ==========")

    reconstruction = reconstruct_pair(

        afm_path=AFM_PATH,

        sem_path=SEM_PATH,

        transform=registration.transform,

        output_dir=run_dir / "reconstruction",

        forward_scan_only=True,

        forward_scan_half=FORWARD_SCAN_HALF,

        save_visualizations=True,

    )

    print("\nReconstruction completed.")

    print(
        "\nAFM vertices:",
        reconstruction.afm_vertex_count,
    )

    print(
        "Textured vertices:",
        reconstruction.textured_vertex_count,
    )

    print(
        "Texture coverage:",
        f"{reconstruction.texture_coverage:.2%}",
    )

    print(
        "\nAFM surface:",
        reconstruction.afm_mesh_path,
    )

    print(
        "AFM-SEM surface:",
        reconstruction.textured_mesh_path,
    )

    print(
        "\nOutput directory:",
        reconstruction.output_dir,
    )

    return reconstruction


# =====================================================
# 7. Main
# =====================================================

def main():

    print("=" * 60)

    print("AS3R - Basic Usage Example")

    print("=" * 60)

    # Validate input data.

    validate_inputs()

    # Create experiment directory.

    run_dir = create_experiment_directory()

    print("\nExperiment directory:")

    print(run_dir)

    # Generate landmark selector.

    landmarks_path = prepare_landmarks(
        run_dir
    )

    # Perform registration.

    registration = perform_registration(
        landmarks_path,
        run_dir,
    )

    # Perform 3D reconstruction.

    reconstruction = perform_reconstruction(
        registration,
        run_dir,
    )

    print("\n" + "=" * 60)

    print("AS3R EXPERIMENT COMPLETED")

    print("=" * 60)

    print("\nResults saved to:")

    print(run_dir)


if __name__ == "__main__":

    main()