from __future__ import annotations

from pathlib import Path

import numpy as np

from matplotlib.figure import Figure

from as3r.io.afm import AFMData
from as3r.io.sem import SEMData

import cv2

def _save_image(
    image: np.ndarray,
    path: Path,
    *,
    title: str,
    cmap: str,
    colorbar_label: str,
    figsize: tuple[int, int] = (12, 8),
    xlabel: str = "X (pixels)",
    ylabel: str = "Y (pixels)",
    vmin: float | None = None,
    vmax: float | None = None,
    background: np.ndarray | None = None,
    alpha: float = 1.0,
    dpi: int = 200,
) -> None:

    fig = Figure(figsize=figsize)

    ax = fig.add_subplot(111)

    if background is not None:
        ax.imshow(
            background,
            cmap="gray",
            origin="upper",
        )

    im = ax.imshow(
        image,
        cmap=cmap,
        origin="upper",
        vmin=vmin,
        vmax=vmax,
        alpha=alpha,
    )

    fig.colorbar(
        im,
        ax=ax,
        label=colorbar_label,
    )

    ax.set_title(title)

    ax.set_xlabel(xlabel)

    ax.set_ylabel(ylabel)

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=dpi,
        bbox_inches="tight",
    )


def save_landmark_diagnostics(
    afm_image: np.ndarray,
    sem_image: np.ndarray,
    moving_points: np.ndarray,
    reference_points: np.ndarray,
    path: str | Path,
    *,
    inlier_mask: np.ndarray | None = None,
    annotate_points: bool = False,
    afm_vmin: float | None = None,
    afm_vmax: float | None = None,
    dpi: int = 200,
) -> Path:

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    moving_points = np.asarray(
        moving_points,
        dtype=np.float64,
    )

    reference_points = np.asarray(
        reference_points,
        dtype=np.float64,
    )

    if (
        moving_points.ndim != 2
        or moving_points.shape[1] != 2
        or moving_points.shape != reference_points.shape
    ):
        raise ValueError(
            "Corresponding points must have matching shape (N, 2)."
        )

    if inlier_mask is not None:

        inlier_mask = np.asarray(
            inlier_mask,
            dtype=bool,
        ).ravel()

        if len(inlier_mask) != len(moving_points):
            raise ValueError(
                "Inlier mask and point count do not match."
            )

    fig = Figure(figsize=(16, 7))

    axes = fig.subplots(1, 2)

    axes[0].imshow(
        afm_image,
        cmap="viridis",
        origin="upper",
        vmin=afm_vmin,
        vmax=afm_vmax,
    )

    axes[0].set_title("AFM Control Points")

    axes[1].imshow(
        sem_image,
        cmap="gray",
        origin="upper",
    )

    axes[1].set_title("SEM Control Points")

    for ax, points in zip(
        axes,
        [moving_points, reference_points],
    ):

        ax.set_xlabel("X (pixels)")

        ax.set_ylabel("Y (pixels)")

        if inlier_mask is not None:

            groups = [
                (inlier_mask, "lime", "RANSAC Inlier"),
                (~inlier_mask, "red", "RANSAC Outlier"),
            ]

        else:

            groups = [
                (
                    np.ones(len(points), dtype=bool),
                    "cyan",
                    "Corresponding Points",
                ),
            ]

        for mask, color, label in groups:

            ax.scatter(
                points[mask, 0],
                points[mask, 1],
                s=70 if annotate_points else 8,
                color=color,
                label=label,
                alpha=0.8,
            )

        if annotate_points:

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
        path,
        dpi=dpi,
        bbox_inches="tight",
    )

    return path


def save_registration_edge_overlay(
    sem_image: np.ndarray,
    registered_afm: np.ndarray,
    overlap_mask: np.ndarray,
    path: Path,
) -> None:

    valid_mask = (
        overlap_mask
        & np.isfinite(sem_image)
        & np.isfinite(registered_afm)
    )

    def extract_edges(
        image: np.ndarray,
        sigma: float,
    ) -> np.ndarray:

        weights = cv2.GaussianBlur(
            valid_mask.astype(np.float32),
            (0, 0),
            sigmaX=sigma,
        )

        smoothed = cv2.GaussianBlur(
            np.where(valid_mask, image, 0).astype(np.float32),
            (0, 0),
            sigmaX=sigma,
        )

        smoothed = smoothed / np.maximum(weights, 1e-8)

        gray = np.zeros(image.shape, dtype=np.uint8)

        values = smoothed[valid_mask]

        if values.size == 0:
            return gray

        vmin, vmax = np.percentile(values, [1, 99])

        if vmax <= vmin:
            return gray

        gray[valid_mask] = (
            np.clip(
                (values - vmin) / (vmax - vmin),
                0,
                1,
            ) * 255
        ).astype(np.uint8)

        threshold, _ = cv2.threshold(
            gray[valid_mask].reshape(-1, 1),
            0,
            255,
            cv2.THRESH_BINARY | cv2.THRESH_OTSU,
        )

        binary = (
            (gray > threshold) & valid_mask
        ).astype(np.uint8) * 255

        kernel = np.ones((7, 7), dtype=np.uint8)

        binary = cv2.morphologyEx(
            binary,
            cv2.MORPH_OPEN,
            kernel,
        )

        binary = cv2.morphologyEx(
            binary,
            cv2.MORPH_CLOSE,
            kernel,
        )

        return cv2.morphologyEx(
            binary,
            cv2.MORPH_GRADIENT,
            np.ones((3, 3), dtype=np.uint8),
        )

    afm_edges = extract_edges(
        registered_afm,
        sigma=2.0,
    ) > 0

    # 排除掩膜边界产生的虚假边缘
    inner_mask = cv2.erode(
        valid_mask.astype(np.uint8),
        np.ones((31, 31), dtype=np.uint8),
    ).astype(bool)

    afm_edges &= inner_mask

    # 与 sem_original.png 保持相同的显示方式
    fig = Figure(figsize=(12, 8))

    ax = fig.add_subplot(111)

    im = ax.imshow(
        sem_image,
        cmap="gray",
        origin="upper",
    )

    # 叠加红色 AFM 高度轮廓
    overlay = np.zeros(
        (*sem_image.shape, 4),
        dtype=np.float32,
    )

    overlay[afm_edges] = [1.0, 0.0, 0.0, 1.0]

    ax.imshow(
        overlay,
        origin="upper",
        interpolation="nearest",
    )

    fig.colorbar(
        im,
        ax=ax,
        label="SEM Intensity",
    )

    ax.set_title("AFM-SEM Registration Edge Overlay")

    ax.set_xlabel("X (pixels)")
    ax.set_ylabel("Y (pixels)")

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight",
    )
    

def save_registration_visualizations(
    afm: AFMData,
    sem: SEMData,
    registered_afm: np.ndarray,
    overlap_mask: np.ndarray,
    output_dir: str | Path,
    *,
    moving_points: np.ndarray | None = None,
    reference_points: np.ndarray | None = None,
    inlier_mask: np.ndarray | None = None,
    annotate_points: bool = False,
    overlay_alpha: float = 0.4,
    dpi: int = 200,
) -> dict[str, Path]:

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    registered_afm = np.asarray(registered_afm)

    overlap_mask = np.asarray(
        overlap_mask,
        dtype=bool,
    )

    if (
        registered_afm.shape != sem.image.shape
        or overlap_mask.shape != registered_afm.shape
    ):
        raise ValueError(
            "Registered AFM, SEM image and overlap mask "
            "must have the same shape."
        )

    afm_valid = (
        afm.valid_mask
        & np.isfinite(afm.height_map)
    )

    valid_afm = afm.height_map[afm_valid]

    if valid_afm.size == 0:
        raise ValueError(
            "AFM data contains no valid height measurements."
        )

    afm_vmin, afm_vmax = np.percentile(
        valid_afm,
        [1, 99],
    )

    registered_masked = np.ma.masked_where(
        (~overlap_mask)
        | (~np.isfinite(registered_afm)),
        registered_afm,
    )

    height_label = (
        f"AFM Height ({afm.height_unit or 'raw units'})"
    )

    paths = {
        "afm_original": output_dir / "afm_original.png",
        "sem_original": output_dir / "sem_original.png",
        "registered_afm": output_dir / "registered_afm.png",
        "registration_overlay": (
            output_dir / "registration_overlay.png"
        ),
        "registration_edge_overlay": (
            output_dir / "registration_edge_overlay.png"
        ),
    }

    # 1. Original AFM height map
    _save_image(
        afm.height_map,
        paths["afm_original"],
        title="Original AFM Height Map",
        cmap="viridis",
        colorbar_label=height_label,
        figsize=(9, 7),
        vmin=afm_vmin,
        vmax=afm_vmax,
        dpi=dpi,
    )

    # 2. Original SEM image
    _save_image(
        sem.image,
        paths["sem_original"],
        title="Original SEM Image",
        cmap="gray",
        colorbar_label="SEM Intensity",
        dpi=dpi,
    )

    # 3. Registered AFM height map
    _save_image(
        registered_masked,
        paths["registered_afm"],
        title="Registered AFM Height Map",
        cmap="viridis",
        colorbar_label=height_label,
        xlabel="SEM X (pixels)",
        ylabel="SEM Y (pixels)",
        vmin=afm_vmin,
        vmax=afm_vmax,
        dpi=dpi,
    )

    # 4. Registration overlay
    _save_image(
        registered_masked,
        paths["registration_overlay"],
        title="AFM-SEM Registration Overlay",
        cmap="viridis",
        colorbar_label=height_label,
        xlabel="SEM X (pixels)",
        ylabel="SEM Y (pixels)",
        vmin=afm_vmin,
        vmax=afm_vmax,
        background=sem.image,
        alpha=overlay_alpha,
        dpi=dpi,
    )

    # 5. Registration edge overlay
    save_registration_edge_overlay(
        sem_image=sem.image,
        registered_afm=registered_afm,
        overlap_mask=overlap_mask,
        path=paths["registration_edge_overlay"],
)

    # 6. Optional landmark diagnostics
    if (
        moving_points is not None
        and reference_points is not None
    ):

        paths["landmark_diagnostics"] = (
            save_landmark_diagnostics(
                afm_image=afm.height_map,
                sem_image=sem.image,
                moving_points=moving_points,
                reference_points=reference_points,
                path=output_dir / "landmark_diagnostics.png",
                inlier_mask=inlier_mask,
                annotate_points=annotate_points,
                afm_vmin=afm_vmin,
                afm_vmax=afm_vmax,
                dpi=dpi,
            )
        )

    return paths