from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.ndimage import distance_transform_edt

from as3r.geometry.sampling import bilinear_sample
from as3r.geometry.transform import (
    apply_affine_transform,
    validate_affine_transform,
)
from as3r.io.afm import AFMData
from as3r.io.sem import SEMData

from .base import (
    BaseReconstruction,
    ReconstructionResult,
)

class UpsampleAnything(BaseReconstruction):
    """
    Reconstruct a high-resolution AFM height map
    using SEM-guided Upsample Anything.
    """

    name = "upsample_anything"

    def __init__(
        self,
        scale_factor: int = 2,
    ) -> None:
        self.scale_factor = scale_factor

    def _reconstruct(
        self,
        afm: AFMData,
        sem: SEMData,
        afm_to_sem_transform: np.ndarray,
    ) -> ReconstructionResult:

        reconstructed_afm = upsample_anything(
            afm=afm,
            sem=sem,
            afm_to_sem_transform=afm_to_sem_transform,
            scale_factor=self.scale_factor,
        )

        transform = afm_to_sem_transform.copy()
        transform[:, :2] /= self.scale_factor

        return ReconstructionResult(
            afm=reconstructed_afm,
            afm_to_sem_transform=transform,
            method=self.name,
            metadata={
                "guidance_source": "SEM",
                "parameters": {
                    "scale_factor": self.scale_factor,
                },
            },
        )
    
def upsample_anything(
    afm: AFMData,
    sem: SEMData,
    afm_to_sem_transform: np.ndarray,
    *,
    scale_factor: int = 2,
) -> AFMData:

    if not isinstance(scale_factor, int) or scale_factor < 2:
        raise ValueError("scale_factor must be an integer >= 2.")

    heights = np.asarray(afm.height_map, dtype=np.float64)
    image = np.asarray(sem.image, dtype=np.float64)

    afm_valid = afm.valid_mask & np.isfinite(heights)
    sem_valid = sem.valid_mask & np.isfinite(image)

    if not afm_valid.any() or not sem_valid.any():
        raise ValueError("No valid input pixels.")

    transform = validate_affine_transform(
        afm_to_sem_transform
    )

    height, width = heights.shape
    s = scale_factor

    # 1. Normalize SEM intensities
    values = image[sem_valid]
    guide = np.zeros_like(image)

    intensity_range = values.max() - values.min()

    if intensity_range > 0:
        guide[sem_valid] = (
            values - values.min()
        ) / intensity_range

    # 2. Sample SEM in AFM coordinates
    def sample_sem(x, y):
        sem_x, sem_y = apply_affine_transform(
            transform, x, y
        )

        return bilinear_sample(
            guide,
            sem_valid,
            sem_x,
            sem_y,
            require_all_neighbors=False,
            fill_value=0.0,
        )

    source_y, source_x = np.indices(
        heights.shape,
        dtype=np.float64,
    )

    _, source_sem_valid = sample_sem(
        source_x, source_y
    )

    source_valid = afm_valid & source_sem_valid

    if not source_valid.any():
        raise ValueError("No valid AFM-SEM overlap.")

    # 3. Generate UPA guidance grid
    model_x = (np.arange(width * s) + 0.5) / s - 0.5
    model_y = (np.arange(height * s) + 0.5) / s - 0.5

    grid_x, grid_y = np.meshgrid(
        model_x.clip(0, width - 1),
        model_y.clip(0, height - 1),
    )

    model_guide, model_valid = sample_sem(
        grid_x, grid_y
    )

    if not model_valid.any():
        raise ValueError("No valid guidance pixels.")

    if not model_valid.all():
        nearest = distance_transform_edt(
            ~model_valid,
            return_distances=False,
            return_indices=True,
        )

        model_guide = model_guide[tuple(nearest)]

    gray = np.rint(
        model_guide.clip(0, 1) * 255
    ).astype(np.uint8)

    rgb = np.repeat(gray[..., None], 3, axis=-1)

    # 4. Normalize AFM heights
    z_min = heights[source_valid].min()
    z_span = heights[source_valid].max() - z_min
    z_scale = z_span if z_span > 0 else 1.0

    normalized = np.zeros_like(heights)

    normalized[source_valid] = (
        heights[source_valid] - z_min
    ) / z_scale

    features = np.stack([
        normalized,
        source_valid,
    ]).astype(np.float32)

    # 5. Upsample Anything
    rendered = _run_upa(rgb, features)

    if rendered.shape != (2, height * s, width * s):
        raise ValueError("Unexpected UPA output shape.")

    # 6. Convert to AS3R physical coordinate grid
    target_x = np.arange((width - 1) * s + 1) / s
    target_y = np.arange((height - 1) * s + 1) / s

    tx, ty = np.meshgrid(target_x, target_y)

    _, target_valid = sample_sem(tx, ty)

    mx = (tx + 0.5) * s - 0.5
    my = (ty + 0.5) * s - 0.5

    finite = np.isfinite(rendered).all(axis=0)

    numerator, numerator_valid = bilinear_sample(
        rendered[0],
        finite,
        mx,
        my,
        require_all_neighbors=False,
    )

    support, support_valid = bilinear_sample(
        rendered[1],
        finite,
        mx,
        my,
        require_all_neighbors=False,
    )

    valid = (
        target_valid
        & numerator_valid
        & support_valid
        & (support > 1e-6)
    )

    reconstructed = np.full(tx.shape, np.nan)

    reconstructed[valid] = (
        numerator[valid] / support[valid]
    ) * z_scale + z_min

    valid &= np.isfinite(reconstructed)

    if not valid.any():
        raise ValueError("No valid reconstructed heights.")

    # 7. Return reconstructed AFM data
    return replace(
        afm,
        height_map=np.where(valid, reconstructed, np.nan),
        x_coordinates=np.interp(
            target_x,
            np.arange(width),
            afm.x_coordinates,
        ),
        y_coordinates=np.interp(
            target_y,
            np.arange(height),
            afm.y_coordinates,
        ),
        valid_mask=valid,
    )


def _run_upa(
    rgb: np.ndarray,
    features: np.ndarray,
) -> np.ndarray:

    try:
        import torch
        from upsample_anything import UPA

    except ImportError as exc:
        raise ImportError(
            "Upsample Anything is not available."
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError(
            "Upsample Anything requires CUDA."
        )

    with torch.inference_mode(False), torch.enable_grad():

        tensor = torch.from_numpy(
            features
        ).unsqueeze(0).cuda()

        result = UPA(rgb, tensor)

    return result.detach().float().cpu().numpy()[0]