from __future__ import annotations

import json

from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from as3r.io.afm import load_afm_xyz
from as3r.io.sem import load_sem_csv

from as3r.registration.landmarks import (
    create_landmark_selector,
    load_landmarks,
)

from as3r.registration.manual_affine import (
    ManualAffineRegistration,
)


# ==========================================
# Configuration
# ==========================================

OUTPUT_ROOT = Path("/workspace/storage/outputs/registration")


# ==========================================
# User Input
# ==========================================

def input_file_path(description: str) -> Path:
    """
    Ask the user to enter an existing file path.
    """

    while True:

        value = input(
            f"\nEnter {description} file path: "
        ).strip().strip('"').strip("'")

        if not value:
            print("Path cannot be empty.")
            continue

        path = Path(value)

        if not path.is_file():
            print(f"File does not exist: {path}")
            continue

        return path.resolve()


def input_scan_half() -> str:
    while True:
        value = input(
            "AFM input [first/last/all, default=all]: "
        ).strip().lower() or "all"

        if value in ("first", "last", "all"):
            return value

        print("Please enter 'first', 'last', or 'all'.")


def input_registration_method() -> str:

    print("\n========== Registration Method ==========")

    print("1. Manual Affine Registration")
    print("2. VisMatch Registration")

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

            max_image_size = None
            break

        try:

            max_image_size = int(value)

            if max_image_size > 0:
                break

        except ValueError:
            pass

        print("Please enter a positive integer or None.")

    return matcher_name, device, max_image_size


# ==========================================
# Load Data
# ==========================================

def load_input_data():

    print("\n========== AS3R Data Loading ==========")

    afm_path = input_file_path("AFM TXT")

    sem_path = input_file_path("SEM CSV")
    
    forward_scan_half = input_scan_half()
    
    print("\nLoading AFM data...")

    split_scan = forward_scan_half in ("first", "last")

    afm = load_afm_xyz(
        afm_path,
        forward_scan_only=split_scan,
        forward_scan_half=forward_scan_half if split_scan else "first",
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

    print("\nLoading SEM data...")

    sem = load_sem_csv(sem_path)

    print("SEM loaded successfully.")

    print("SEM shape:", sem.image.shape)

    print(
        "SEM intensity range:",
        np.nanmin(sem.image),
        np.nanmax(sem.image),
    )

    print(
        "SEM valid pixels:",
        int(sem.valid_mask.sum()),
    )

    return afm, sem, forward_scan_half


# ==========================================
# Create Landmark Selector
# ==========================================

def prepare_landmarks(
    afm,
    sem,
    run_dir: Path,
):

    print("\n========== Landmark Selection ==========")

    landmark_dir = run_dir / "landmarks"

    html_path = create_landmark_selector(
        moving=afm.height_map,
        reference=sem.image,
        output_dir=landmark_dir,
        moving_name="AFM Forward Scan",
        reference_name="SEM Image",
    )

    print("\nLandmark selector generated.")

    print("HTML file:", html_path)

    print("\nPlease perform the following steps:")

    print("1. Open landmark_selector.html in Windows Chrome or Edge.")

    print("2. Select corresponding points in AFM and SEM images.")

    print("3. Select at least four point pairs.")

    print("4. Download landmarks.json.")

    print("5. Move landmarks.json into:")

    print(landmark_dir)

    default_path = landmark_dir / "landmarks.json"

    while True:

        value = input(
            "\nEnter landmarks.json path "
            f"[default={default_path}]: "
        ).strip().strip('"').strip("'")

        if value:
            landmark_path = Path(value)
        else:
            landmark_path = default_path

        if landmark_path.is_file():
            break

        print("Landmark JSON file not found.")

    landmarks = load_landmarks(
        landmark_path,
        moving_shape=afm.height_map.shape,
        reference_shape=sem.image.shape,
    )

    print("\nLandmarks loaded successfully.")

    print(
        "Number of corresponding points:",
        len(landmarks.moving_points),
    )

    return landmarks


# ==========================================
# Registration
# ==========================================

def run_registration(
    afm,
    sem,
    landmarks=None,
    *,
    registration_method: str = "manual_affine",
    matcher_name: str = "minima-loftr",
    device: str = "cuda",
    max_image_size: int | None = None,
):

    print("\n========== Image Registration ==========")

    print("Registration method:", registration_method)

    # ==========================================
    # 1. Select Registration Backend
    # ==========================================

    if registration_method == "manual_affine":

        if landmarks is None:
            raise ValueError(
                "Landmarks are required for manual registration."
            )

        registrar = ManualAffineRegistration()

        registration_kwargs = {
            "moving_points": landmarks.moving_points,
            "reference_points": landmarks.reference_points,
        }

    elif registration_method == "vismatch":

        from as3r.registration.vismatch import (
            VisMatchRegistration,
        )

        registrar = VisMatchRegistration(
            matcher_name=matcher_name,
            device=device,
            max_image_size=max_image_size,
        )

        registration_kwargs = {}

        print("Matcher:", matcher_name)
        print("Device:", device)
        print("Maximum image size:", max_image_size)

    else:

        raise ValueError(
            f"Unsupported registration method: "
            f"{registration_method}"
        )

    # ==========================================
    # 2. Perform Registration
    # ==========================================

    result = registrar.register(
        moving=afm.height_map,
        reference=sem.image,
        **registration_kwargs,
    )

    # ==========================================
    # 3. Print Results
    # ==========================================

    print("\nRegistration completed.")

    print("\nTransformation matrix:")
    print(result.transform)

    print("\nRegistration RMSE:")
    print(result.metadata["rmse_pixels"])

    print("\nNumber of inliers:")
    print(result.metadata["num_inliers"])

    print("\nOverlap pixels:")
    print(int(result.overlap_mask.sum()))

    return result


# ==========================================
# Save Results
# ==========================================

def save_registration_results(
    afm,
    sem,
    landmarks,
    result,
    run_dir: Path,
    forward_scan_half: str,
):

    print("\n========== Saving Results ==========")

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ==========================================
    # 1. Get registration data
    # ==========================================

    registered_afm = result.registered_moving

    overlap_mask = result.overlap_mask

    transform = result.transform

    if landmarks is not None:

        moving_points = np.asarray(
            landmarks.moving_points,
            dtype=np.float64,
    )

        reference_points = np.asarray(
            landmarks.reference_points,
            dtype=np.float64,
    )
        
    else:

        moving_points = np.asarray(
            result.metadata["moving_points"],
            dtype=np.float64,
    )
         
        reference_points = np.asarray(
            result.metadata["reference_points"],
            dtype=np.float64,
    )


    inlier_mask = np.asarray(
        result.metadata["inlier_mask"],
        dtype=bool,
    )

    if len(inlier_mask) != len(moving_points):
        raise ValueError(
            "Inlier mask and landmark count do not match."
        )

    # ==========================================
    # 2. Calculate landmark residuals
    # ==========================================

    homogeneous_points = np.column_stack([
        moving_points,
        np.ones(len(moving_points)),
    ])

    predicted_points = (
        homogeneous_points @ transform.T
    )

    residuals = np.linalg.norm(
        predicted_points - reference_points,
        axis=1,
    )

    all_rmse = float(
        np.sqrt(np.mean(residuals ** 2))
    )

    if inlier_mask.any():

        inlier_rmse = float(
            np.sqrt(
                np.mean(residuals[inlier_mask] ** 2)
            )
        )

    else:

        inlier_rmse = float("nan")

    inlier_ratio = float(
        inlier_mask.mean()
    )

    print("\nLandmark Diagnostics")

    print("Number of points:", len(moving_points))

    print("Number of inliers:", int(inlier_mask.sum()))

    print("Inlier ratio:", inlier_ratio)

    print("Inlier RMSE:", inlier_rmse)

    print("All-point RMSE:", all_rmse)

    # ==========================================
    # 3. Save numerical results
    # ==========================================

    np.save(
        run_dir / "registered_afm.npy",
        registered_afm,
        allow_pickle=False,
    )

    np.save(
        run_dir / "overlap_mask.npy",
        overlap_mask,
        allow_pickle=False,
    )

    np.save(
        run_dir / "transform.npy",
        transform,
        allow_pickle=False,
    )

    # ==========================================
    # 4. Save landmark residuals
    # ==========================================

    residual_table = np.column_stack([
        np.arange(1, len(moving_points) + 1),
        inlier_mask.astype(int),
        moving_points,
        reference_points,
        predicted_points,
        residuals,
    ])

    np.savetxt(
        run_dir / "landmark_residuals.csv",
        residual_table,
        delimiter=",",
        fmt=[
            "%d",
            "%d",
            "%.6f",
            "%.6f",
            "%.6f",
            "%.6f",
            "%.6f",
            "%.6f",
            "%.6f",
        ],
        header=(
            "point_index,inlier,"
            "afm_x,afm_y,"
            "sem_x,sem_y,"
            "predicted_sem_x,predicted_sem_y,"
            "residual_pixels"
        ),
        comments="",
    )

    # ==========================================
    # 5. Save metadata
    # ==========================================

    metadata = {

        "method": result.method,

        "moving_image": str(afm.source_path),

        "reference_image": str(sem.source_path),

        "moving_shape": list(afm.height_map.shape),

        "reference_shape": list(sem.image.shape),

        "forward_scan_half": forward_scan_half,

        "transform_direction": "AFM to SEM",

        "transform_matrix": transform.tolist(),

        "num_points": len(moving_points),

        "num_inliers": int(inlier_mask.sum()),

        "inlier_ratio": inlier_ratio,

        "rmse_pixels": inlier_rmse,

        "inlier_rmse_pixels": inlier_rmse,

        "all_points_rmse_pixels": all_rmse,

        "landmark_residuals_pixels": residuals.tolist(),

        "overlap_pixels": int(overlap_mask.sum()),

        "overlap_fraction_of_sem": float(
            overlap_mask.mean()
        ),

        "moving_points": moving_points.tolist(),

        "reference_points": reference_points.tolist(),

        "predicted_reference_points": predicted_points.tolist(),

        "inlier_mask": inlier_mask.tolist(),

        "afm_height_unit": afm.height_unit,

        "sem_pixel_size_x": sem.pixel_size_x,

        "sem_pixel_size_y": sem.pixel_size_y,

        "registration_details": result.metadata,

    }

    with open(
        run_dir / "registration_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # ==========================================
    # 6. Calculate AFM display range
    # ==========================================

    valid_afm = afm.height_map[
        np.isfinite(afm.height_map)
    ]

    afm_vmin, afm_vmax = np.percentile(
        valid_afm,
        [1, 99],
    )

    # ==========================================
    # 7. Save original AFM image
    # ==========================================

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    im = ax.imshow(
        afm.height_map,
        cmap="viridis",
        origin="upper",
        vmin=afm_vmin,
        vmax=afm_vmax,
    )

    fig.colorbar(
        im,
        ax=ax,
        label=f"AFM Height ({afm.height_unit or 'raw units'})",
    )

    ax.set_title("Original AFM Height Map")

    ax.set_xlabel("X (pixels)")

    ax.set_ylabel("Y (pixels)")

    fig.tight_layout()

    fig.savefig(
        run_dir / "afm_original.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    # ==========================================
    # 8. Save original SEM image
    # ==========================================

    fig, ax = plt.subplots(
        figsize=(12, 8)
    )

    im = ax.imshow(
        sem.image,
        cmap="gray",
        origin="upper",
    )

    fig.colorbar(
        im,
        ax=ax,
        label="SEM Intensity",
    )

    ax.set_title("Original SEM Image")

    ax.set_xlabel("X (pixels)")

    ax.set_ylabel("Y (pixels)")

    fig.tight_layout()

    fig.savefig(
        run_dir / "sem_original.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    # ==========================================
    # 9. Save registered AFM image
    # ==========================================

    registered_masked = np.ma.masked_where(
        (~overlap_mask)
        | (~np.isfinite(registered_afm)),
        registered_afm,
    )

    fig, ax = plt.subplots(
        figsize=(12, 8)
    )

    im = ax.imshow(
        registered_masked,
        cmap="viridis",
        origin="upper",
        vmin=afm_vmin,
        vmax=afm_vmax,
    )

    fig.colorbar(
        im,
        ax=ax,
        label=f"AFM Height ({afm.height_unit or 'raw units'})",
    )

    ax.set_title("Registered AFM Height Map")

    ax.set_xlabel("SEM X (pixels)")

    ax.set_ylabel("SEM Y (pixels)")

    fig.tight_layout()

    fig.savefig(
        run_dir / "registered_afm.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    # ==========================================
    # 10. Save registration overlay
    # ==========================================

    fig, ax = plt.subplots(
        figsize=(12, 8)
    )

    ax.imshow(
        sem.image,
        cmap="gray",
        origin="upper",
    )

    im = ax.imshow(
        registered_masked,
        cmap="viridis",
        alpha=0.40,
        origin="upper",
        vmin=afm_vmin,
        vmax=afm_vmax,
    )

    fig.colorbar(
        im,
        ax=ax,
        label=f"AFM Height ({afm.height_unit or 'raw units'})",
    )

    ax.set_title(
        "AFM-SEM Registration Overlay"
    )

    ax.set_xlabel("SEM X (pixels)")

    ax.set_ylabel("SEM Y (pixels)")

    fig.tight_layout()

    fig.savefig(
        run_dir / "registration_overlay.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    # ==========================================
    # 11. Save landmark diagnostics
    # ==========================================

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(16, 7),
    )

    # AFM landmarks

    axes[0].imshow(
        afm.height_map,
        cmap="viridis",
        origin="upper",
        vmin=afm_vmin,
        vmax=afm_vmax,
    )

    axes[0].set_title("AFM Control Points")

    axes[0].set_xlabel("X (pixels)")

    axes[0].set_ylabel("Y (pixels)")

    # SEM landmarks

    axes[1].imshow(
        sem.image,
        cmap="gray",
        origin="upper",
    )

    axes[1].set_title("SEM Control Points")

    axes[1].set_xlabel("X (pixels)")

    axes[1].set_ylabel("Y (pixels)")

    # Plot corresponding points

    for ax, points in zip(
        axes,
        [moving_points, reference_points],
    ):
        for mask, color, label in [
            (inlier_mask, "lime", "RANSAC Inlier"),
            (~inlier_mask, "red", "RANSAC Outlier"),
        ]:
            ax.scatter(
                points[mask, 0],
                points[mask, 1],
                s=70 if landmarks is not None else 8,
                color=color,
                label=label,
                alpha=0.8,
            )

        # Only display point numbers for manual registration.
        if landmarks is not None:

            for index, point in enumerate(points):

                ax.text(
                    point[0] + 4,
                    point[1] - 4,
                    str(index + 1),
                    color="white",
                    fontsize=10,
                )

        ax.legend(loc="upper right")

    
    

    fig.suptitle(
        "AFM-SEM Corresponding Landmarks"
    )

    fig.tight_layout()

    fig.savefig(
        run_dir / "landmark_diagnostics.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    # ==========================================
    # 12. Print results
    # ==========================================

    print("\nResults saved to:")

    print(run_dir)

    print("\nGenerated files:")

    for path in sorted(run_dir.iterdir()):

        if path.is_file():

            print(" -", path.name)

    print("\nOverlap fraction:", overlap_mask.mean())

    print("Inlier ratio:", inlier_ratio)

    print("Inlier RMSE:", inlier_rmse)

    print("All-point RMSE:", all_rmse)

# ==========================================
# Main
# ==========================================

def main():

    print("=" * 55)
    print("AS3R - AFM and SEM Image Registration")
    print("=" * 55)

    # ==========================================
    # 1. Select Registration Method
    # ==========================================

    registration_method = input_registration_method()

    # ==========================================
    # 2. Prepare Output Directory
    # ==========================================

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    run_dir = OUTPUT_ROOT / f"run_{timestamp}"

    run_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    # ==========================================
    # 3. Load AFM and SEM
    # ==========================================

    afm, sem, forward_scan_half = load_input_data()

    # ==========================================
    # 4. Prepare Registration Parameters
    # ==========================================

    landmarks = None

    registration_kwargs = {}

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

        registration_kwargs = {
            "matcher_name": matcher_name,
            "device": device,
            "max_image_size": max_image_size,
        }

    # ==========================================
    # 5. Perform Registration
    # ==========================================

    result = run_registration(
        afm=afm,
        sem=sem,
        landmarks=landmarks,
        registration_method=registration_method,
        **registration_kwargs,
    )

    # ==========================================
    # 6. Save Results
    # ==========================================

    save_registration_results(
        afm,
        sem,
        landmarks,
        result,
        run_dir,
        forward_scan_half,
    )

    print("\n" + "=" * 55)
    print("AS3R registration finished successfully.")
    print("=" * 55)


if __name__ == "__main__":

    main()