from __future__ import annotations

import os
import unittest

from dataclasses import FrozenInstanceError
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from as3r.config import (
    AS3RConfig,
    get_config,
)


class TestGetConfig(unittest.TestCase):
    """
    Tests for loading AS3R configuration.
    """

    # ==========================================
    # Test 1: Default directory configuration
    # ==========================================

    def test_default_directories(self):

        with TemporaryDirectory() as temp_dir:

            storage_root = Path(temp_dir) / "storage"

            with patch.dict(
                os.environ,
                {
                    "AS3R_STORAGE_ROOT": str(storage_root),
                },
                clear=True,
            ):

                config = get_config()

                self.assertEqual(
                    config.storage_root,
                    storage_root.resolve(),
                )

                self.assertEqual(
                    config.data_dir,
                    (storage_root / "data").resolve(),
                )

                self.assertEqual(
                    config.processed_dir,
                    (storage_root / "processed").resolve(),
                )

                self.assertEqual(
                    config.outputs_dir,
                    (storage_root / "outputs").resolve(),
                )

                self.assertTrue(
                    config.project_root.is_dir()
                )

    # ==========================================
    # Test 2: Environment variable overrides
    # ==========================================

    def test_environment_variable_overrides(self):

        with TemporaryDirectory() as temp_dir:

            root = Path(temp_dir)

            custom_data = root / "raw_data"

            custom_processed = root / "processed_data"

            custom_outputs = root / "experiment_results"

            env = {
                "AS3R_STORAGE_ROOT": str(root / "storage"),
                "AS3R_DATA_DIR": str(custom_data),
                "AS3R_PROCESSED_DIR": str(custom_processed),
                "AS3R_OUTPUTS_DIR": str(custom_outputs),
            }

            with patch.dict(
                os.environ,
                env,
                clear=True,
            ):

                config = get_config()

                self.assertEqual(
                    config.data_dir,
                    custom_data.resolve(),
                )

                self.assertEqual(
                    config.processed_dir,
                    custom_processed.resolve(),
                )

                self.assertEqual(
                    config.outputs_dir,
                    custom_outputs.resolve(),
                )


class TestAS3RConfig(unittest.TestCase):
    """
    Tests for AS3RConfig validation and directory management.
    """

    @staticmethod
    def create_config(root: Path) -> AS3RConfig:
        """
        Create a temporary AS3R configuration.
        """

        storage_root = root / "storage"

        return AS3RConfig(
            project_root=root,
            storage_root=storage_root,
            data_dir=storage_root / "data",
            processed_dir=storage_root / "processed",
            outputs_dir=storage_root / "outputs",
        )

    # ==========================================
    # Test 3: Raw data and processed overlap
    # ==========================================

    def test_raw_data_processed_overlap(self):

        with TemporaryDirectory() as temp_dir:

            root = Path(temp_dir)

            config = self.create_config(root)

            # Force two directories to overlap.

            config = AS3RConfig(
                project_root=config.project_root,
                storage_root=config.storage_root,
                data_dir=config.storage_root / "data",
                processed_dir=config.storage_root / "data",
                outputs_dir=config.storage_root / "outputs",
            )

            with self.assertRaisesRegex(
                ValueError,
                "Raw data directory and processed",
            ):

                config.validate_layout()

    # ==========================================
    # Test 4: Nested directory overlap
    # ==========================================

    def test_nested_directory_overlap(self):

        with TemporaryDirectory() as temp_dir:

            root = Path(temp_dir)

            config = AS3RConfig(
                project_root=root,
                storage_root=root / "storage",
                data_dir=root / "storage" / "outputs" / "raw",
                processed_dir=root / "storage" / "processed",
                outputs_dir=root / "storage" / "outputs",
            )

            with self.assertRaisesRegex(
                ValueError,
                "Raw data directory and outputs",
            ):

                config.validate_layout()

    # ==========================================
    # Test 5: Raw data directory validation
    # ==========================================

    def test_validate_data_dir(self):

        with TemporaryDirectory() as temp_dir:

            root = Path(temp_dir)

            config = self.create_config(root)

            # The raw data directory does not exist.

            with self.assertRaises(
                FileNotFoundError
            ):

                config.validate_data_dir()

            # Create the directory manually.

            config.data_dir.mkdir(
                parents=True
            )

            # Validation should succeed.

            config.validate_data_dir()

            # A file cannot be used as a data directory.

            file_path = root / "not_a_directory.txt"

            file_path.write_text(
                "test",
                encoding="utf-8",
            )

            invalid_config = AS3RConfig(
                project_root=root,
                storage_root=root,
                data_dir=file_path,
                processed_dir=root / "processed",
                outputs_dir=root / "outputs",
            )

            with self.assertRaises(
                NotADirectoryError
            ):

                invalid_config.validate_data_dir()

    # ==========================================
    # Test 6: Create writable directories only
    # ==========================================

    def test_ensure_output_dirs(self):

        with TemporaryDirectory() as temp_dir:

            root = Path(temp_dir)

            config = self.create_config(root)

            # Initially no directories exist.

            self.assertFalse(
                config.data_dir.exists()
            )

            self.assertFalse(
                config.processed_dir.exists()
            )

            self.assertFalse(
                config.outputs_dir.exists()
            )

            # Create writable directories.

            config.ensure_output_dirs()

            # Processed directory should exist.

            self.assertTrue(
                config.processed_dir.is_dir()
            )

            # Outputs directory should exist.

            self.assertTrue(
                config.outputs_dir.is_dir()
            )

            # Raw data directory must not be created.

            self.assertFalse(
                config.data_dir.exists()
            )

    # ==========================================
    # Test 7: Configuration immutability
    # ==========================================

    def test_config_is_immutable(self):

        with TemporaryDirectory() as temp_dir:

            root = Path(temp_dir)

            config = self.create_config(root)

            with self.assertRaises(
                FrozenInstanceError
            ):

                config.storage_root = root / "new_storage"


if __name__ == "__main__":

    unittest.main()