from __future__ import annotations

import unittest

import numpy as np

from as3r.registration.manual_affine import (
    ManualAffineRegistration,
)


class TestManualAffineRegistration(unittest.TestCase):
    """
    Unit tests for manual affine registration.

    Moving image: AFM
    Reference image: SEM

    Transformation direction: AFM -> SEM
    """

    def setUp(self):
        """
        Create a registration instance.
        """

        self.registration = ManualAffineRegistration()

    # ==========================================
    # Test 1: Identity transformation
    # ==========================================

    def test_identity_registration(self):

        # Create AFM image.

        moving = np.arange(
            16 * 16,
            dtype=np.float32,
        ).reshape(16, 16)

        # Create SEM reference image.

        reference = np.zeros(
            (20, 22),
            dtype=np.float32,
        )

        # Four corresponding landmarks.

        moving_points = np.array([
            [2, 2],
            [12, 2],
            [2, 12],
            [12, 12],
        ], dtype=np.float32)

        reference_points = moving_points.copy()

        # Perform registration.

        result = self.registration.register(
            moving=moving,
            reference=reference,
            moving_points=moving_points,
            reference_points=reference_points,
            ransac_reproj_threshold=0.1,
        )

        # Expected transformation.

        expected_transform = np.array([
            [1, 0, 0],
            [0, 1, 0],
        ], dtype=np.float64)

        np.testing.assert_allclose(
            result.transform,
            expected_transform,
            atol=1e-5,
        )

        # Check output shape.

        self.assertEqual(
            result.registered_moving.shape,
            reference.shape,
        )

        self.assertEqual(
            result.overlap_mask.shape,
            reference.shape,
        )

        # Check overlap.

        self.assertTrue(
            np.all(result.overlap_mask[:16, :16])
        )

        self.assertFalse(
            np.any(result.overlap_mask[16:, :])
        )

        self.assertFalse(
            np.any(result.overlap_mask[:, 16:])
        )

        # Check registered values.

        np.testing.assert_allclose(
            result.registered_moving[:16, :16],
            moving,
            atol=1e-5,
        )

        # Invalid regions should be NaN.

        self.assertTrue(
            np.isnan(
                result.registered_moving[16:, :]
            ).all()
        )

        self.assertTrue(
            np.isnan(
                result.registered_moving[:, 16:]
            ).all()
        )

        self.assertEqual(
            result.method,
            "manual_affine",
        )

    # ==========================================
    # Test 2: Known affine transformation
    # ==========================================

    def test_known_affine_transformation(self):

        # Create synthetic AFM and SEM images.

        moving = np.zeros(
            (40, 40),
            dtype=np.float32,
        )

        reference = np.zeros(
            (80, 90),
            dtype=np.float32,
        )

        # Define AFM landmark coordinates.
        #
        # x = column
        # y = row

        moving_points = np.array([
            [2, 2],
            [30, 2],
            [2, 30],
            [30, 30],
            [12, 8],
            [8, 22],
            [25, 18],
            [20, 35],
        ], dtype=np.float64)

        # Define a known affine transformation.

        expected_transform = np.array([
            [1.1, 0.08, 7.0],
            [-0.04, 0.95, 9.0],
        ], dtype=np.float64)

        # Generate corresponding SEM points.

        reference_points = (
            moving_points
            @ expected_transform[:, :2].T
            + expected_transform[:, 2]
        )

        # Perform registration.

        result = self.registration.register(
            moving=moving,
            reference=reference,
            moving_points=moving_points,
            reference_points=reference_points,
            ransac_reproj_threshold=0.05,
        )

        # Check estimated transformation.

        np.testing.assert_allclose(
            result.transform,
            expected_transform,
            atol=1e-4,
        )

        # Check output dimensions.

        self.assertEqual(
            result.registered_moving.shape,
            reference.shape,
        )

        # Check all landmarks are inliers.

        self.assertEqual(
            result.metadata["num_points"],
            len(moving_points),
        )

        self.assertEqual(
            result.metadata["num_inliers"],
            len(moving_points),
        )

        # Check registration error.

        self.assertLess(
            result.metadata["rmse_pixels"],
            1e-4,
        )

    # ==========================================
    # Test 3: RANSAC outlier rejection
    # ==========================================

    def test_ransac_outlier_rejection(self):

        moving = np.zeros(
            (40, 40),
            dtype=np.float32,
        )

        reference = np.zeros(
            (80, 80),
            dtype=np.float32,
        )

        moving_points = np.array([
            [5, 5],
            [25, 5],
            [5, 25],
            [25, 25],
            [15, 10],
            [10, 15],
            [20, 18],
            [30, 30],
        ], dtype=np.float64)

        # Ground-truth transformation.

        expected_transform = np.array([
            [1, 0, 5],
            [0, 1, 7],
        ], dtype=np.float64)

        reference_points = (
            moving_points
            @ expected_transform[:, :2].T
            + expected_transform[:, 2]
        )

        # Introduce one incorrect correspondence.

        reference_points[-1] += np.array([
            25,
            -20,
        ])

        # Perform RANSAC registration.

        result = self.registration.register(
            moving=moving,
            reference=reference,
            moving_points=moving_points,
            reference_points=reference_points,
            ransac_reproj_threshold=0.5,
            max_iters=2000,
            confidence=0.99,
            refine_iters=10,
        )

        # Retrieve inlier mask.

        inlier_mask = np.asarray(
            result.metadata["inlier_mask"]
        ).reshape(-1).astype(bool)

        # Seven correct points should be retained.

        self.assertEqual(
            result.metadata["num_inliers"],
            7,
        )

        # The last point should be rejected.

        self.assertFalse(
            inlier_mask[-1]
        )

        # The other seven points should be inliers.

        self.assertTrue(
            np.all(inlier_mask[:-1])
        )

        # Check estimated transformation.

        np.testing.assert_allclose(
            result.transform,
            expected_transform,
            atol=1e-4,
        )

    # ==========================================
    # Test 4: Registration result validation
    # ==========================================

    def test_registration_result(self):

        moving = np.ones(
            (16, 16),
            dtype=np.float32,
        )

        reference = np.zeros(
            (20, 20),
            dtype=np.float32,
        )

        points = np.array([
            [2, 2],
            [12, 2],
            [2, 12],
            [12, 12],
        ], dtype=np.float32)

        result = self.registration.register(
            moving=moving,
            reference=reference,
            moving_points=points,
            reference_points=points,
        )

        # Check transformation matrix.

        self.assertEqual(
            result.transform.shape,
            (2, 3),
        )

        # Check registered image.

        self.assertEqual(
            result.registered_moving.ndim,
            2,
        )

        # Check overlap mask.

        self.assertEqual(
            result.overlap_mask.dtype,
            np.bool_,
        )

        self.assertEqual(
            result.overlap_mask.shape,
            reference.shape,
        )

        # Check metadata.

        self.assertIn(
            "num_points",
            result.metadata,
        )

        self.assertIn(
            "num_inliers",
            result.metadata,
        )

        self.assertIn(
            "rmse_pixels",
            result.metadata,
        )

        self.assertIn(
            "inlier_mask",
            result.metadata,
        )


if __name__ == "__main__":

    unittest.main()