from __future__ import annotations

import unittest

from types import SimpleNamespace

import numpy as np

from as3r.reconstruction.height_map import (
    height_map_to_mesh,
)


class TestHeightMapToMesh(unittest.TestCase):
    """
    Unit tests for AFM height-map reconstruction.
    """

    @staticmethod
    def create_afm_data(
        height_map,
        x_coordinates=None,
        y_coordinates=None,
        valid_mask=None,
    ):
        """
        Create simulated AFM data for testing.

        SimpleNamespace is used because
        height_map_to_mesh only requires
        four attributes from AFMData.
        """

        height_map = np.asarray(
            height_map,
            dtype=np.float64,
        )

        height, width = height_map.shape

        if x_coordinates is None:
            x_coordinates = np.arange(
                width,
                dtype=np.float64,
            )

        if y_coordinates is None:
            y_coordinates = np.arange(
                height,
                dtype=np.float64,
            )

        if valid_mask is None:
            valid_mask = np.ones(
                height_map.shape,
                dtype=bool,
            )

        return SimpleNamespace(
            height_map=height_map,
            x_coordinates=np.asarray(
                x_coordinates,
                dtype=np.float64,
            ),
            y_coordinates=np.asarray(
                y_coordinates,
                dtype=np.float64,
            ),
            valid_mask=np.asarray(
                valid_mask,
                dtype=bool,
            ),
        )

    # ==========================================
    # Test 1: Basic 2x2 height map
    # ==========================================

    def test_basic_2x2_height_map(self):

        height_map = np.array([
            [10, 20],
            [30, 40],
        ])

        afm = self.create_afm_data(
            height_map
        )

        mesh = height_map_to_mesh(afm)

        # Four pixels should generate four vertices.

        self.assertEqual(
            mesh.vertices.shape,
            (4, 3),
        )

        # One grid cell should generate two triangles.

        self.assertEqual(
            mesh.faces.shape,
            (2, 3),
        )

        # Check vertex coordinates.

        expected_vertices = np.array([
            [0, 0, 10],
            [1, 0, 20],
            [0, 1, 30],
            [1, 1, 40],
        ])

        np.testing.assert_allclose(
            mesh.vertices,
            expected_vertices,
        )

        # Check triangle indices.

        expected_faces = np.array([
            [0, 1, 3],
            [0, 3, 2],
        ])

        np.testing.assert_array_equal(
            mesh.faces,
            expected_faces,
        )

        self.assertEqual(
            mesh.source_shape,
            (2, 2),
        )

    # ==========================================
    # Test 2: Complete 4x4 height map
    # ==========================================

    def test_basic_4x4_height_map(self):

        height_map = np.arange(
            16,
            dtype=np.float64,
        ).reshape(4, 4)

        afm = self.create_afm_data(
            height_map
        )

        mesh = height_map_to_mesh(afm)

        # 4 x 4 = 16 vertices.

        self.assertEqual(
            len(mesh.vertices),
            16,
        )

        # 3 x 3 cells, each containing two triangles.

        self.assertEqual(
            len(mesh.faces),
            18,
        )

    # ==========================================
    # Test 3: Invalid pixel handling
    # ==========================================

    def test_invalid_pixel_handling(self):

        height_map = np.arange(
            16,
            dtype=np.float64,
        ).reshape(4, 4)

        valid_mask = np.ones(
            (4, 4),
            dtype=bool,
        )

        # Set the central pixel as invalid.

        valid_mask[1, 1] = False

        afm = self.create_afm_data(
            height_map,
            valid_mask=valid_mask,
        )

        mesh = height_map_to_mesh(afm)

        # One invalid pixel should be excluded.

        self.assertEqual(
            len(mesh.vertices),
            15,
        )

        # Four neighboring cells become invalid.
        # Five valid cells remain.
        # Each valid cell generates two triangles.

        self.assertEqual(
            len(mesh.faces),
            10,
        )

        # All face indices must reference existing vertices.

        self.assertTrue(
            np.all(mesh.faces >= 0)
        )

        self.assertTrue(
            np.all(
                mesh.faces < len(mesh.vertices)
            )
        )

    # ==========================================
    # Test 4: Invalid coordinate ordering
    # ==========================================

    def test_invalid_coordinate_order(self):

        height_map = np.ones(
            (2, 2),
        )

        afm = self.create_afm_data(
            height_map,
            x_coordinates=[1, 0],
            y_coordinates=[0, 1],
        )

        with self.assertRaisesRegex(
            ValueError,
            "strictly increasing",
        ):

            height_map_to_mesh(afm)

    # ==========================================
    # Test 5: No valid pixels
    # ==========================================

    def test_no_valid_pixels(self):

        height_map = np.ones(
            (2, 2),
        )

        valid_mask = np.zeros(
            (2, 2),
            dtype=bool,
        )

        afm = self.create_afm_data(
            height_map,
            valid_mask=valid_mask,
        )

        with self.assertRaisesRegex(
            ValueError,
            "no valid pixels",
        ):

            height_map_to_mesh(afm)


if __name__ == "__main__":

    unittest.main()