from __future__ import annotations

import tempfile
import unittest

from pathlib import Path

import numpy as np

from as3r.io.afm import load_afm_xyz
from as3r.io.sem import load_sem_csv


class TestAFMIO(unittest.TestCase):
    """
    Unit tests for AFM data loading.
    """

    @staticmethod
    def create_afm_xyz(path: Path):
        """
        Create a synthetic AFM XYZ file.

        X coordinates: 0, 1, 2
        Y coordinates: 0, 1, 2, 3

        Height = 10 * Y + X

        The complete height map has four rows.
        The first two rows represent forward scan.
        The last two rows represent retrace scan.
        """

        x_coordinates = np.array([
            0, 1, 2
        ], dtype=np.float64)

        y_coordinates = np.array([
            0, 1, 2, 3
        ], dtype=np.float64)

        x_grid, y_grid = np.meshgrid(
            x_coordinates,
            y_coordinates,
            indexing="xy",
        )

        height_map = (
            10 * y_grid + x_grid
        )

        xyz_data = np.column_stack([
            x_grid.ravel(),
            y_grid.ravel(),
            height_map.ravel(),
        ])

        np.savetxt(
            path,
            xyz_data,
            fmt="%.6f",
        )

        return height_map

    # ==========================================
    # Test 1: AFM forward scan - first half
    # ==========================================

    def test_afm_forward_scan_first(self):

        with tempfile.TemporaryDirectory() as temp_dir:

            path = Path(temp_dir) / "afm.txt"

            full_height_map = self.create_afm_xyz(
                path
            )

            afm = load_afm_xyz(
                path,
                forward_scan_only=True,
                forward_scan_half="first",
            )

            expected_height_map = (
                full_height_map[:2, :]
            )

            # Check height map shape.

            self.assertEqual(
                afm.height_map.shape,
                (2, 3),
            )

            # Check height values.

            np.testing.assert_allclose(
                afm.height_map,
                expected_height_map,
            )

            # Check coordinates.

            np.testing.assert_allclose(
                afm.x_coordinates,
                [0, 1, 2],
            )

            np.testing.assert_allclose(
                afm.y_coordinates,
                [0, 1],
            )

            # Check valid pixels.

            self.assertEqual(
                afm.valid_mask.sum(),
                6,
            )

            # Check scan direction.

            self.assertEqual(
                afm.scan_direction,
                "trace",
            )

    # ==========================================
    # Test 2: AFM forward scan - last half
    # ==========================================

    def test_afm_forward_scan_last(self):

        with tempfile.TemporaryDirectory() as temp_dir:

            path = Path(temp_dir) / "afm.txt"

            full_height_map = self.create_afm_xyz(
                path
            )

            afm = load_afm_xyz(
                path,
                forward_scan_only=True,
                forward_scan_half="last",
            )

            expected_height_map = (
                full_height_map[2:, :]
            )

            # Check height map shape.

            self.assertEqual(
                afm.height_map.shape,
                (2, 3),
            )

            # Check height values.

            np.testing.assert_allclose(
                afm.height_map,
                expected_height_map,
            )

            # Check coordinates.

            np.testing.assert_allclose(
                afm.y_coordinates,
                [2, 3],
            )

            self.assertEqual(
                afm.scan_direction,
                "trace",
            )

    # ==========================================
    # Test 3: AFM complete data
    # ==========================================

    def test_afm_full_scan(self):

        with tempfile.TemporaryDirectory() as temp_dir:

            path = Path(temp_dir) / "afm.txt"

            expected_height_map = self.create_afm_xyz(
                path
            )

            afm = load_afm_xyz(
                path,
                forward_scan_only=False,
            )

            # Complete data should be retained.

            self.assertEqual(
                afm.height_map.shape,
                (4, 3),
            )

            np.testing.assert_allclose(
                afm.height_map,
                expected_height_map,
            )

            self.assertEqual(
                afm.valid_mask.sum(),
                12,
            )


class TestSEMIO(unittest.TestCase):
    """
    Unit tests for SEM CSV loading.
    """

    # ==========================================
    # Test 4: Basic SEM CSV loading
    # ==========================================

    def test_sem_csv_loading(self):

        with tempfile.TemporaryDirectory() as temp_dir:

            path = Path(temp_dir) / "sem.csv"

            expected_image = np.array([
                [10, 20, 30],
                [40, 50, 60],
            ], dtype=np.float64)

            np.savetxt(
                path,
                expected_image,
                delimiter=",",
                fmt="%.6f",
            )

            sem = load_sem_csv(
                path
            )

            # Check image shape.

            self.assertEqual(
                sem.image.shape,
                (2, 3),
            )

            # Check image values.

            np.testing.assert_allclose(
                sem.image,
                expected_image,
            )

            # Check valid mask.

            self.assertEqual(
                sem.valid_mask.sum(),
                6,
            )

            # Check source path.

            self.assertEqual(
                Path(sem.source_path).resolve(),
                path.resolve(),
            )

    # ==========================================
    # Test 5: SEM invalid pixels and trailing columns
    # ==========================================

    def test_sem_invalid_pixels(self):

        with tempfile.TemporaryDirectory() as temp_dir:

            path = Path(temp_dir) / "sem.csv"

            # The last column contains only NaN.
            # The internal NaN represents invalid data.

            image = np.array([
                [10, 20, 30, np.nan],
                [40, np.nan, 60, np.nan],
            ], dtype=np.float64)

            np.savetxt(
                path,
                image,
                delimiter=",",
                fmt="%.6f",
            )

            sem = load_sem_csv(
                path
            )

            # Trailing all-NaN column should be removed.

            self.assertEqual(
                sem.image.shape,
                (2, 3),
            )

            # Internal NaN should remain invalid.

            expected_mask = np.array([
                [True, True, True],
                [True, False, True],
            ])

            np.testing.assert_array_equal(
                sem.valid_mask,
                expected_mask,
            )

            # Valid pixel count.

            self.assertEqual(
                sem.valid_mask.sum(),
                5,
            )

            # Invalid position should remain NaN.

            self.assertTrue(
                np.isnan(sem.image[1, 1])
            )


if __name__ == "__main__":

    unittest.main()