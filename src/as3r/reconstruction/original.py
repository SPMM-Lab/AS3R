from __future__ import annotations

import numpy as np

from as3r.io.afm import AFMData
from as3r.io.sem import SEMData

from .base import (
    BaseReconstruction,
    ReconstructionResult,
)


class OriginalReconstruction(BaseReconstruction):
    """
    Preserve the original AFM height map without
    modifying its resolution or height values.
    """

    name = "original"
    requires_sem = False

    def _reconstruct(
        self,
        afm: AFMData,
        sem: SEMData | None,
        afm_to_sem_transform: np.ndarray | None,
    ) -> ReconstructionResult:

        return ReconstructionResult(
            afm=afm,
            afm_to_sem_transform=(
                afm_to_sem_transform.copy()
                if afm_to_sem_transform is not None
                else None
            ),
            method=self.name,
        )