from __future__ import annotations

import os

from dataclasses import dataclass
from pathlib import Path


# ==========================================
# Default Configuration
# ==========================================

DEFAULT_STORAGE_ROOT = Path(
    "/workspace/storage"
)


# ==========================================
# Path Utilities
# ==========================================

def _resolve_path(
    env_name: str,
    default: Path,
) -> Path:
    """
    Resolve a directory path from an environment variable.

    If the environment variable is not defined,
    use the default path.
    """

    value = os.environ.get(env_name)

    if value:
        path = Path(value).expanduser()
    else:
        path = default

    return path.resolve()


def _is_within(
    path: Path,
    parent: Path,
) -> bool:
    """
    Check whether path is equal to or inside parent.
    """

    try:
        path.relative_to(parent)
        return True

    except ValueError:
        return False


def _paths_overlap(
    first: Path,
    second: Path,
) -> bool:
    """
    Check whether two directory paths overlap.
    """

    return (
        _is_within(first, second)
        or _is_within(second, first)
    )


# ==========================================
# AS3R Configuration
# ==========================================

@dataclass(frozen=True)
class AS3RConfig:
    """
    Central configuration for AS3R.

    Attributes:
        project_root: AS3R source project directory.
        storage_root: Root directory for research data.
        data_dir: Original experimental data.
        processed_dir: Processed experimental data.
        outputs_dir: Experimental results.
    """

    project_root: Path

    storage_root: Path

    data_dir: Path

    processed_dir: Path

    outputs_dir: Path

    # ======================================
    # Validate Directory Layout
    # ======================================

    def validate_layout(self) -> None:
        """
        Validate storage directory separation.

        Original data must not overlap with
        processed data or experimental outputs.
        """

        if _paths_overlap(
            self.data_dir,
            self.processed_dir,
        ):
            raise ValueError(
                "Raw data directory and processed "
                "directory must be separated."
            )

        if _paths_overlap(
            self.data_dir,
            self.outputs_dir,
        ):
            raise ValueError(
                "Raw data directory and outputs "
                "directory must be separated."
            )

        if _paths_overlap(
            self.processed_dir,
            self.outputs_dir,
        ):
            raise ValueError(
                "Processed directory and outputs "
                "directory must be separated."
            )

    # ======================================
    # Validate Raw Data Directory
    # ======================================

    def validate_data_dir(self) -> None:
        """
        Check whether the original data directory exists.

        This method never creates or modifies raw data.
        """

        if not self.data_dir.exists():
            raise FileNotFoundError(
                f"Raw data directory does not exist: "
                f"{self.data_dir}"
            )

        if not self.data_dir.is_dir():
            raise NotADirectoryError(
                f"Raw data path is not a directory: "
                f"{self.data_dir}"
            )

    # ======================================
    # Create Writable Directories
    # ======================================

    def ensure_output_dirs(self) -> None:
        """
        Create processed and output directories.

        The raw data directory is intentionally excluded.
        """

        self.processed_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.outputs_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    # ======================================
    # Convert Configuration to Dictionary
    # ======================================

    def to_dict(self) -> dict[str, str]:
        """
        Convert configuration into a serializable dictionary.
        """

        return {
            "project_root": str(self.project_root),
            "storage_root": str(self.storage_root),
            "data_dir": str(self.data_dir),
            "processed_dir": str(self.processed_dir),
            "outputs_dir": str(self.outputs_dir),
        }


# ==========================================
# Load Configuration
# ==========================================

def get_config() -> AS3RConfig:
    """
    Load AS3R configuration from environment variables.

    Supported environment variables:

        AS3R_STORAGE_ROOT
        AS3R_DATA_DIR
        AS3R_PROCESSED_DIR
        AS3R_OUTPUTS_DIR

    Returns:
        AS3RConfig
    """

    # Project root.

    project_root = Path(
        __file__
    ).resolve().parents[2]

    # Storage root.

    storage_root = _resolve_path(
        "AS3R_STORAGE_ROOT",
        DEFAULT_STORAGE_ROOT,
    )

    # Individual directory configurations.

    data_dir = _resolve_path(
        "AS3R_DATA_DIR",
        storage_root / "data",
    )

    processed_dir = _resolve_path(
        "AS3R_PROCESSED_DIR",
        storage_root / "processed",
    )

    outputs_dir = _resolve_path(
        "AS3R_OUTPUTS_DIR",
        storage_root / "outputs",
    )

    config = AS3RConfig(
        project_root=project_root,
        storage_root=storage_root,
        data_dir=data_dir,
        processed_dir=processed_dir,
        outputs_dir=outputs_dir,
    )

    # Validate directory separation.

    config.validate_layout()

    return config