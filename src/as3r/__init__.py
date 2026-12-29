"""AS3R: AFM-SEM Multimodal 3D Surface Reconstruction."""

from importlib.metadata import PackageNotFoundError, version

# ==================================
# Package Version
# ==================================

try:
    __version__ = version("as3r")
except PackageNotFoundError:
    __version__ = "0+unknown"


# ==================================
# Public API
# ==================================

from as3r.api import (
    PairRegistrationResult,
    PairReconstructionResult,
    register_pair,
    reconstruct_pair,
)


# ==================================
# Public Symbols
# ==================================

__all__ = [
    "__version__",
    "PairRegistrationResult",
    "PairReconstructionResult",
    "register_pair",
    "reconstruct_pair",
]