"""Command-line interface for AS3R."""

from __future__ import annotations

import argparse
import math

from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal

from as3r import __version__

from as3r.api import register_pair, reconstruct_pair
from as3r.config import get_config

from as3r.io.afm import AFMData, load_afm_xyz
from as3r.io.sem import SEMData, load_sem_csv

from as3r.preprocessing.afm import select_afm_region

from as3r.registration.landmarks import (
    create_landmark_selector,
)

from as3r.reconstruction.original import (
    OriginalReconstruction,
)
from as3r.reconstruction.bilinear_upsampling import (
    BilinearUpsampling,
)
from as3r.reconstruction.joint_bilateral_upsampling import (
    JointBilateralUpsampling,
)
from as3r.reconstruction.upsample_anything import (
    UpsampleAnything,
)


# ==========================================
# Common User Input
# ==========================================

def input_file_path(
    description: str,
    default: Path | None = None,
) -> Path:

    prompt = f"Enter {description} path"

    if default is not None:
        prompt += f" [default={default}]"

    while True:

        value = input(
            f"{prompt}: "
        ).strip().strip('"').strip("'")

        if value:
            path = Path(value).expanduser()

        elif default is not None:
            path = default

        else:
            print("Path cannot be empty.")
            continue

        if path.is_file():
            return path.resolve()

        print(f"File does not exist: {path}")


def input_afm_region() -> Literal[
    "first", "last", "all"
]:

    while True:

        value = input(
            "AFM region [first/last/all, default=all]: "
        ).strip().lower() or "all"

        if value == "first":
            return "first"

        if value == "last":
            return "last"

        if value == "all":
            return "all"

        print("Please enter 'first', 'last', or 'all'.")


def input_integer(
    description: str,
    default: int,
    minimum: int,
) -> int:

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

        print(f"Please enter an integer >= {minimum}.")


def input_positive_float(
    description: str,
    default: float,
) -> float:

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
# Common CLI Utilities
# ==========================================

def load_input_data(
    requires_sem: bool = True,
) -> tuple[AFMData, SEMData | None]:

    print("\n========== Data Loading ==========")

    afm_path = input_file_path("AFM TXT")

    sem_path = None

    if requires_sem:
        sem_path = input_file_path("SEM CSV")

    afm_region = input_afm_region()

    afm = load_afm_xyz(afm_path)

    afm = select_afm_region(
        afm,
        region=afm_region,
    )

    sem = None

    if sem_path is not None:
        sem = load_sem_csv(sem_path)

    print("\nAFM region:", afm_region)
    print("AFM shape:", afm.height_map.shape)

    if sem is not None:
        print("SEM shape:", sem.image.shape)

    return afm, sem


def create_run_directory(
    output_root: Path,
) -> Path:

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    run_dir = output_root / f"run_{timestamp}"

    run_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    return run_dir


def print_output_files(
    output_dir: Path,
) -> None:

    print("\nGenerated files:")

    for path in sorted(output_dir.iterdir()):

        if path.is_file():
            print(f" - {path.name}")

    print("\nOutput directory:", output_dir)


# ==========================================
# Registration User Input
# ==========================================

def input_registration_method() -> Literal[
    "manual_affine",
    "vismatch",
]:

    print("\n========== Registration Method ==========")

    print("1. Manual affine registration")
    print("2. VisMatch registration")

    while True:

        value = input(
            "Select registration method [1/2, default=1]: "
        ).strip() or "1"

        if value == "1":
            return "manual_affine"

        if value == "2":
            return "vismatch"

        print("Please enter 1 or 2.")


def input_vismatch_options() -> tuple[str, str, int | None]:

    matcher_name = input(
        "VisMatch matcher name [default=minima-loftr]: "
    ).strip() or "minima-loftr"

    device = input(
        "Computing device [default=cuda]: "
    ).strip() or "cuda"

    while True:

        value = input(
            "Maximum image size [default=None]: "
        ).strip()

        if not value or value.lower() == "none":
            return matcher_name, device, None

        try:

            max_image_size = int(value)

            if max_image_size > 0:
                return matcher_name, device, max_image_size

        except ValueError:
            pass

        print("Please enter a positive integer or None.")


def prepare_landmarks(
    afm: AFMData,
    sem: SEMData,
    run_dir: Path,
) -> Path:

    print("\n========== Landmark Selection ==========")

    landmark_dir = run_dir / "landmarks"

    html_path = create_landmark_selector(
        moving=afm.height_map,
        reference=sem.image,
        output_dir=landmark_dir,
        moving_name="AFM Height Map",
        reference_name="SEM Image",
    )

    print("\nLandmark selector:", html_path)

    print("\n1. Open the HTML file in Chrome or Edge.")
    print("2. Select at least four corresponding point pairs.")
    print("3. Download landmarks.json.")
    print("4. Enter the path to landmarks.json.")

    return input_file_path(
        "Landmarks JSON",
        default=landmark_dir / "landmarks.json",
    )


# ==========================================
# Registration Command
# ==========================================

def run_register_command() -> None:

    print("\nAS3R - AFM and SEM Image Registration")

    registration_method = input_registration_method()

    afm, sem = load_input_data()

    config = get_config()

    run_dir = create_run_directory(
        config.outputs_dir / "registration"
    )

    landmarks = None
    ransac_reproj_threshold = input_positive_float(
        "RANSAC reprojection threshold (pixels)",
        default=3.0,
    )

    registration_kwargs = {
        "ransac_reproj_threshold": ransac_reproj_threshold,
    }
    if registration_method == "manual_affine":

        landmarks = prepare_landmarks(
            afm,
            sem,
            run_dir,
        )

    elif registration_method == "vismatch":

        matcher_name, device, max_image_size = (
            input_vismatch_options()
        )

        registration_kwargs.update({
            "matcher_name": matcher_name,
            "device": device,
            "max_image_size": max_image_size,
        })

    print("\n========== Image Registration ==========")

    result = register_pair(
        afm=afm,
        sem=sem,
        landmarks=landmarks,
        registration_method=registration_method,
        output_dir=run_dir,
        **registration_kwargs,
    )

    print("\nRegistration completed.")

    print("\nTransformation matrix:")
    print(result.transform)

    print(
        "Number of inliers:",
        result.metadata["num_inliers"],
    )

    print(
        "Inlier ratio:",
        result.metadata["inlier_ratio"],
    )

    print(
        "Inlier RMSE:",
        result.metadata["inlier_rmse_pixels"],
    )

    print(
        "All-point RMSE:",
        result.metadata["all_points_rmse_pixels"],
    )

    print(
        "Overlap fraction:",
        result.metadata["overlap_fraction_of_sem"],
    )

    print_output_files(run_dir)


# ==========================================
# Reconstruction User Input
# ==========================================

def input_reconstruction_method() -> Literal[
    "original",
    "bilinear_upsampling",
    "joint_bilateral_upsampling",
    "upsample_anything",
]:

    print("\n========== Reconstruction Method ==========")

    print("1. Original AFM reconstruction")
    print("2. Bilinear upsampling")
    print("3. Joint bilateral upsampling")
    print("4. Upsample Anything")

    while True:

        value = input(
            "Select reconstruction method [1/2/3/4, default=1]: "
        ).strip() or "1"

        if value == "1":
            return "original"

        if value == "2":
            return "bilinear_upsampling"

        if value == "3":
            return "joint_bilateral_upsampling"

        if value == "4":
            return "upsample_anything"

        print("Please enter 1, 2, 3 or 4.")

def input_texture_mapping() -> bool:

    while True:

        value = input(
            "Enable SEM texture mapping? [y/n, default=y]: "
        ).strip().lower()

        if value in ("", "y", "yes"):
            return True

        if value in ("n", "no"):
            return False

        print("Please enter 'y' or 'n'.")


# ==========================================
# Reconstruction Command
# ==========================================

def run_reconstruct_command() -> None:

    print("\nAS3R - AFM and SEM 3D Reconstruction")

    reconstruction_method = input_reconstruction_method()

    if reconstruction_method == "original":

        reconstruction = OriginalReconstruction()

    else:

        scale_factor = input_integer(
            "Scale factor",
            default=2,
            minimum=2,
        )

        if reconstruction_method == "bilinear_upsampling":

            reconstruction = BilinearUpsampling(
                scale_factor=scale_factor,
            )

        elif reconstruction_method == "joint_bilateral_upsampling":

            print("\n========== JBU Parameters ==========")

            reconstruction = JointBilateralUpsampling(
                scale_factor=scale_factor,
                radius=input_integer(
                    "Neighborhood radius",
                    default=2,
                    minimum=1,
                ),
                sigma_spatial=input_positive_float(
                    "Spatial sigma",
                    default=1.0,
                ),
                sigma_range=input_positive_float(
                    "Range sigma",
                    default=0.1,
                ),
            )

        else:

            reconstruction = UpsampleAnything(
                scale_factor=scale_factor,
            )

    enable_texture_mapping = input_texture_mapping()

    requires_sem = (
        reconstruction.requires_sem
        or enable_texture_mapping
    )

    afm, sem = load_input_data(
        requires_sem=requires_sem,
    )

    transform_path = None

    if requires_sem:

        transform_path = input_file_path(
            "Registration transform.npy"
        )

    config = get_config()

    run_dir = create_run_directory(
        config.outputs_dir / "reconstruction"
    )

    print("\n========== Reconstruction ==========")

    result = reconstruct_pair(
        afm=afm,
        sem=sem,
        transform=transform_path,
        output_dir=run_dir,
        reconstruction=reconstruction,
        enable_texture_mapping=enable_texture_mapping,
    )

    print("\nReconstruction completed.")

    print("AFM vertices:", result.afm_vertex_count)
    print("AFM faces:", result.afm_face_count)

    if result.texture_coverage is not None:

        print(
            "Texture coverage:",
            f"{result.texture_coverage:.4%}",
        )

    print_output_files(result.output_dir)
    

# ==========================================
# Argument Parser
# ==========================================

def build_parser() -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(
        prog="as3r",
        description=(
            "AS3R: AFM-SEM Multimodal "
            "3D Surface Reconstruction."
        ),
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(
        dest="command",
    )

    register_parser = subparsers.add_parser(
        "register",
        help="Register AFM and SEM images.",
    )

    register_parser.set_defaults(
        handler=run_register_command,
    )

    pipeline_parser = subparsers.add_parser(
        "pipeline",
        help="Run AFM-SEM 3D reconstruction.",
    )

    pipeline_parser.set_defaults(
        handler=run_reconstruct_command,
    )

    return parser


# ==========================================
# Main Entry Point
# ==========================================

def main(
    argv: Sequence[str] | None = None,
) -> int:

    parser = build_parser()

    args = parser.parse_args(argv)

    if args.command is None:

        parser.print_help()

        return 0

    args.handler()

    return 0


if __name__ == "__main__":

    raise SystemExit(main())