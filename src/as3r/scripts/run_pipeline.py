from __future__ import annotations

import json
import math

from datetime import datetime
from pathlib import Path
from typing import Literal

from as3r.api import reconstruct_pair
from as3r.config import get_config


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


def input_scan_half() -> Literal["first", "last"]:
    """
    Select the AFM forward scan region.
    """

    while True:

        value = input(
            "\nWhich half contains AFM forward scan? "
            "[first/last, default=first]: "
        ).strip().lower()

        if value in ("", "first"):
            return "first"

        if value == "last":
            return "last"

        print("Please enter 'first' or 'last'.")


# ==========================================
# Reconstruction Method
# ==========================================

def input_reconstruction_method() -> Literal[
    "original",
    "joint_bilateral_upsampling",
]:
    """
    Select the AFM height reconstruction method.
    """

    print("\n========== Reconstruction Method ==========")

    print("1. Original AFM reconstruction")
    print("2. Joint bilateral upsampling")

    while True:

        value = input(
            "\nSelect reconstruction method [1/2, default=1]: "
        ).strip()

        if value in ("", "1"):
            return "original"

        if value == "2":
            return "joint_bilateral_upsampling"

        print("Please enter 1 or 2.")


# ==========================================
# Parameter Input
# ==========================================

def input_integer(
    description: str,
    default: int,
    minimum: int,
) -> int:
    """
    Ask the user to enter an integer parameter.
    """

    while True:

        value = input(
            f"{description} [default={default}]: "
        ).strip()

        if not value:
            return default

        try:
            number = int(value)

            if number >= minimum:
                return number

        except ValueError:
            pass

        print(
            f"Please enter an integer >= {minimum}."
        )


def input_positive_float(
    description: str,
    default: float,
) -> float:
    """
    Ask the user to enter a positive floating-point parameter.
    """

    while True:

        value = input(
            f"{description} [default={default}]: "
        ).strip()

        if not value:
            return default

        try:
            number = float(value)

            if math.isfinite(number) and number > 0:
                return number

        except ValueError:
            pass

        print("Please enter a finite positive number.")


# ==========================================
# Texture Mapping
# ==========================================

def input_texture_mapping() -> bool:
    """
    Select whether SEM texture mapping is enabled.
    """

    while True:

        value = input(
            "\nEnable SEM texture mapping? "
            "[y/n, default=y]: "
        ).strip().lower()

        if value in ("", "y", "yes"):
            return True

        if value in ("n", "no"):
            return False

        print("Please enter 'y' or 'n'.")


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

    run_dir = output_root / f"run_{timestamp}"

    run_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    return run_dir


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

    config = get_config()

    config.validate_layout()
    config.validate_data_dir()
    config.ensure_output_dirs()

    reconstruction_root = (
        config.outputs_dir / "reconstruction"
    )

    print("\nProject root:", config.project_root)
    print("Storage root:", config.storage_root)
    print("Reconstruction output:", reconstruction_root)

    # ==========================================
    # 2. Input Files
    # ==========================================

    afm_path = input_file_path("AFM TXT")

    sem_path = input_file_path("SEM CSV")

    transform_path = input_file_path(
        "Registration transform.npy"
    )

    forward_scan_half = input_scan_half()

    # ==========================================
    # 3. Select Reconstruction Method
    # ==========================================

    reconstruction_method = (
        input_reconstruction_method()
    )

    # Default JBU parameters.

    scale_factor = 2
    radius = 2
    sigma_spatial = 1.0
    sigma_range = 0.1

    if reconstruction_method == "joint_bilateral_upsampling":

        print("\n========== JBU Parameters ==========")

        scale_factor = input_integer(
            "Scale factor",
            default=2,
            minimum=2,
        )

        radius = input_integer(
            "Neighborhood radius",
            default=2,
            minimum=1,
        )

        sigma_spatial = input_positive_float(
            "Spatial sigma",
            default=1.0,
        )

        sigma_range = input_positive_float(
            "Range sigma",
            default=0.1,
        )

    # ==========================================
    # 4. Select Texture Mapping
    # ==========================================

    enable_texture_mapping = (
        input_texture_mapping()
    )

    # ==========================================
    # 5. Create Experiment Directory
    # ==========================================

    run_dir = create_run_directory(
        reconstruction_root
    )

    print("\nExperiment directory:")
    print(run_dir)

    # ==========================================
    # 6. Run Reconstruction Pipeline
    # ==========================================

    print("\n========== Reconstruction ==========")

    result = reconstruct_pair(
        afm_path=afm_path,
        sem_path=sem_path,
        transform=transform_path,
        output_dir=run_dir,
        forward_scan_only=True,
        forward_scan_half=forward_scan_half,
        reconstruction_method=reconstruction_method,
        scale_factor=scale_factor,
        radius=radius,
        sigma_spatial=sigma_spatial,
        sigma_range=sigma_range,
        enable_texture_mapping=enable_texture_mapping,
        save_visualizations=True,
        overwrite=False,
    )

    # ==========================================
    # 7. Save Configuration Metadata
    # ==========================================

    metadata = json.loads(
        result.metadata_path.read_text(
            encoding="utf-8"
        )
    )

    metadata["configuration"] = config.to_dict()

    result.metadata_path.write_text(
        json.dumps(
            metadata,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # ==========================================
    # 8. Summary
    # ==========================================

    print("\n" + "=" * 60)
    print("AS3R PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print("\nReconstruction method:", reconstruction_method)

    print("Texture mapping:", enable_texture_mapping)

    print("\nAFM vertices:", result.afm_vertex_count)

    print("AFM faces:", result.afm_face_count)

    if result.texture_coverage is not None:

        print(
            "Texture coverage:",
            f"{result.texture_coverage:.4%}",
        )

    print("\nGenerated files:")

    for path in sorted(run_dir.iterdir()):

        if path.is_file():
            print(f" - {path.name}")

    print("\nOutput directory:", result.output_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()