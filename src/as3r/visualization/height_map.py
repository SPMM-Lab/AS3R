from __future__ import annotations

from pathlib import Path

import numpy as np

from matplotlib.figure import Figure

from as3r.io.afm import AFMData


def save_height_map_png(
    afm: AFMData,
    path: str | Path,
    *,
    title: str = "Reconstructed AFM Height Map",
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
    dpi: int = 200,
) -> Path:
    """
    Save a 2D AFM height map visualization.

    Invalid height values are masked.
    Original height values are preserved.
    """

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    valid_mask = (
        afm.valid_mask
        & np.isfinite(afm.height_map)
    )

    height_map = np.ma.masked_where(
        ~valid_mask,
        afm.height_map,
    )

    fig = Figure(
        figsize=(9, 7),
        dpi=dpi,
    )

    ax = fig.add_subplot(111)

    im = ax.imshow(
        height_map,
        cmap=cmap,
        origin="upper",
        interpolation="nearest",
        vmin=vmin,
        vmax=vmax,
    )

    fig.colorbar(
        im,
        ax=ax,
        label=f"AFM Height ({afm.height_unit or 'raw units'})",
    )

    ax.set_title(title)

    ax.set_xlabel("X (pixels)")
    ax.set_ylabel("Y (pixels)")

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=dpi,
        bbox_inches="tight",
    )

    fig.clear()

    return path.resolve()