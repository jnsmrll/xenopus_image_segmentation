"""Vertex detection on synthetic label images. No microscopy data required."""

import unittest

import numpy as np

from segment import find_vertices


def quadrants(top_left, top_right, bottom_left, bottom_right, size=40):
    """Four blocks that meet in the image center. Label 0 is unassigned."""
    labels = np.zeros((size, size), dtype=int)
    half = size // 2
    labels[:half, :half] = top_left
    labels[:half, half:] = top_right
    labels[half:, :half] = bottom_left
    labels[half:, half:] = bottom_right
    return labels


class FindVerticesTests(unittest.TestCase):
    def test_two_cells_beside_background_are_no_vertex(self):
        # The 1|2 boundary ends in a gap: only two cells meet there.
        vertices = find_vertices(quadrants(1, 2, 0, 0))
        self.assertTrue(vertices.empty)

    def test_three_cells_beside_background_have_degree_three(self):
        vertices = find_vertices(quadrants(1, 2, 3, 0))
        self.assertEqual(vertices.degree.tolist(), [3])
        np.testing.assert_allclose(vertices[["y", "x"]].iloc[0], [19.5, 19.5], atol=1)

    def test_four_cells_have_degree_four(self):
        vertices = find_vertices(quadrants(1, 2, 3, 4))
        self.assertEqual(vertices.degree.tolist(), [4])
        np.testing.assert_allclose(vertices[["y", "x"]].iloc[0], [19.5, 19.5], atol=1)


if __name__ == "__main__":
    unittest.main()
