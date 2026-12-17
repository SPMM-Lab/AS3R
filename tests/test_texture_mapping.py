from __future__ import annotations

import unittest
import tempfile

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from as3r.fusion.texture_mapping import (
    map_sem_texture_to_afm,
    save_textured_mesh_ply,
)


class TestTextureMapping(unittest.TestCase):
    """
    Unit tests for AFM-SEM texture mapping.
    """

    # ==========================================
    # Helper functions
    # ==========================================

    @staticmethod
    def create_afm_data(
        height_map,
        x_coordinates=None,
        y_coordinates=None,
        valid_mask=None,
    ):
        """
        Create simulated AFM data.
        """

        height_map = np.asarray(
            height_map,
            dtype=np.float64,
        )

        height, width = height_map.shape

        if x_coordinates is None:
            x_coordinates = np.arange(width)

        if y_coordinates is None:
            y_coordinates = np.arange(height)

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

    @staticmethod
    def create_sem_data(
        image,
        valid_mask=None,
    ):
        """
        Create simulated SEM data.
        """

        image = np.asarray(
            image,
            dtype=np.float64,
        )

        if valid_mask is None:
            valid_mask = np.ones(
                image.shape,
                dtype=bool,
            )

        return SimpleNamespace(
            image=image,
            valid_mask=np.asarray(
                valid_mask,
                dtype=bool,
            ),
        )

    # ==========================================
    # Test 1: Basic texture mapping
    # ==========================================

    def test_basic_texture_mapping(self):

        # Create AFM height map.

        afm = self.create_afm_data(
            np.array([
                [1, 2],
                [3, 4],
            ])
        )

        # Create SEM grayscale image.

        sem = self.create_sem_data(
            np.array([
                [0, 10],
                [20, 30],
            ])
        )

        # Identity transformation.

        transform = np.array([
            [1, 0, 0],
            [0, 1, 0],
        ], dtype=np.float64)

        mesh = map_sem_texture_to_afm(
            afm=afm,
            sem=sem,
            afm_to_sem_transform=transform,
            intensity_percentiles=(0, 100),
        )

        # Four AFM pixels should produce
        # four textured vertices.

        self.assertEqual(
            mesh.vertices.shape,
            (4, 3),
        )

        # One grid cell should produce two triangles.

        self.assertEqual(
            mesh.faces.shape,
            (2, 3),
        )

        # Check SEM intensities.

        expected_intensity = np.array([
            0,
            10,
            20,
            30,
        ])

        np.testing.assert_allclose(
            mesh.sem_intensity,
            expected_intensity,
        )

        # Check RGB colors.

        expected_colors = np.array([
            [0, 0, 0],
            [85, 85, 85],
            [170, 170, 170],
            [255, 255, 255],
        ])

        np.testing.assert_array_equal(
            mesh.colors,
            expected_colors,
        )

        # Check source information.

        self.assertEqual(
            mesh.source_shape,
            (2, 2),
        )

        self.assertEqual(
            mesh.source_vertex_count,
            4,
        )

        self.assertEqual(
            mesh.source_face_count,
            2,
        )

    # ==========================================
    # Test 2: Bilinear interpolation
    # ==========================================

    def test_bilinear_interpolation(self):

        afm = self.create_afm_data(
            np.array([
                [1, 2],
                [3, 4],
            ])
        )

        # Create a 3x3 SEM image.
        #
        # Intensity = 10*x + 20*y

        sem = self.create_sem_data(
            np.array([
                [0, 10, 20],
                [20, 30, 40],
                [40, 50, 60],
            ])
        )

        # Map AFM coordinates:
        #
        # (0, 0) -> (0.5, 0.5)
        # (1, 0) -> (1.0, 0.5)
        # (0, 1) -> (0.5, 1.0)
        # (1, 1) -> (1.0, 1.0)

        transform = np.array([
            [0.5, 0, 0.5],
            [0, 0.5, 0.5],
        ], dtype=np.float64)

        mesh = map_sem_texture_to_afm(
            afm=afm,
            sem=sem,
            afm_to_sem_transform=transform,
            intensity_percentiles=(0, 100),
        )

        expected_intensity = np.array([
            15,
            20,
            25,
            30,
        ])

        np.testing.assert_allclose(
            mesh.sem_intensity,
            expected_intensity,
            atol=1e-10,
        )

        expected_coordinates = np.array([
            [0.5, 0.5],
            [1.0, 0.5],
            [0.5, 1.0],
            [1.0, 1.0],
        ])

        np.testing.assert_allclose(
            mesh.texture_coordinates,
            expected_coordinates,
        )

    # ==========================================
    # Test 3: Out-of-bounds vertices
    # ==========================================

    def test_out_of_bounds_vertices(self):

        afm = self.create_afm_data(
            np.arange(
                9,
                dtype=np.float64,
            ).reshape(3, 3)
        )

        sem = self.create_sem_data(
            np.arange(
                9,
                dtype=np.float64,
            ).reshape(3, 3)
        )

        # Only the upper-left 2x2 AFM region
        # maps inside the SEM image.

        transform = np.array([
            [0.5, 0, 1.5],
            [0, 0.5, 1.5],
        ], dtype=np.float64)

        mesh = map_sem_texture_to_afm(
            afm=afm,
            sem=sem,
            afm_to_sem_transform=transform,
        )

        # Original AFM has nine vertices.

        self.assertEqual(
            mesh.source_vertex_count,
            9,
        )

        # Only four vertices overlap SEM.

        self.assertEqual(
            len(mesh.vertices),
            4,
        )

        # Only one valid grid cell remains.

        self.assertEqual(
            len(mesh.faces),
            2,
        )

        # All face indices must be valid.

        self.assertTrue(
            np.all(mesh.faces >= 0)
        )

        self.assertTrue(
            np.all(
                mesh.faces < len(mesh.vertices)
            )
        )

    # ==========================================
    # Test 4: Singular transformation matrix
    # ==========================================

    def test_singular_transform(self):

        afm = self.create_afm_data(
            np.ones((2, 2))
        )

        sem = self.create_sem_data(
            np.ones((2, 2))
        )

        # Determinant = 0.

        transform = np.array([
            [1, 0, 0],
            [2, 0, 0],
        ], dtype=np.float64)

        with self.assertRaisesRegex(
            ValueError,
            "singular",
        ):

            map_sem_texture_to_afm(
                afm=afm,
                sem=sem,
                afm_to_sem_transform=transform,
            )

    # ==========================================
    # Test 5: No valid overlap
    # ==========================================

    def test_no_valid_overlap(self):

        afm = self.create_afm_data(
            np.ones((2, 2))
        )

        sem = self.create_sem_data(
            np.ones((3, 3))
        )

        # Move the entire AFM outside SEM.

        transform = np.array([
            [1, 0, 100],
            [0, 1, 100],
        ], dtype=np.float64)

        with self.assertRaisesRegex(
            ValueError,
            "Insufficient AFM vertices",
        ):

            map_sem_texture_to_afm(
                afm=afm,
                sem=sem,
                afm_to_sem_transform=transform,
            )

    # ==========================================
    # Test 6: Save textured mesh as PLY
    # ==========================================

    def test_save_textured_mesh_ply(self):

        afm = self.create_afm_data(
            np.array([
                [1, 2],
                [3, 4],
            ])
        )

        sem = self.create_sem_data(
            np.array([
                [0, 10],
                [20, 30],
            ])
        )

        transform = np.array([
            [1, 0, 0],
            [0, 1, 0],
        ], dtype=np.float64)

        mesh = map_sem_texture_to_afm(
            afm=afm,
            sem=sem,
            afm_to_sem_transform=transform,
        )

        with tempfile.TemporaryDirectory() as temp_dir:

            output_path = (
                Path(temp_dir)
                / "textured_surface.ply"
            )

            saved_path = save_textured_mesh_ply(
                mesh,
                output_path,
            )

            # Check file existence.

            self.assertTrue(
                saved_path.is_file()
            )

            # Read PLY header.

            with saved_path.open(
                "r",
                encoding="ascii",
            ) as file:

                header = []

                for line in file:

                    header.append(
                        line.strip()
                    )

                    if line.strip() == "end_header":
                        break

            # Check vertex count.

            self.assertIn(
                "element vertex 4",
                header,
            )

            # Check face count.

            self.assertIn(
                "element face 2",
                header,
            )

            # Check RGB properties.

            self.assertIn(
                "property uchar red",
                header,
            )

            self.assertIn(
                "property uchar green",
                header,
            )

            self.assertIn(
                "property uchar blue",
                header,
            )

            # Check SEM information.

            self.assertIn(
                "property double sem_intensity",
                header,
            )


if __name__ == "__main__":

    unittest.main()