"""Q8_K scale sharing must use original-column tie breaking."""

import unittest

import numpy as np

from q35_gdn_precision import cast
from q35_q8k_shards import quantize_shards


class BoundaryScales(unittest.TestCase):
    def test_signed_peak_ties_across_shards(self):
        x = np.zeros((3, 512), dtype="f4")
        x[0, [2, 176, 342, 288, 13, 203, 391, 310]] = [3, -3, -4, 4, .7, .4, -.5, .1]
        x[1] = np.random.default_rng(123).normal(size=512).astype("f4")
        owners = [np.arange(lo, hi) for lo, hi in ((320, 512), (160, 320), (0, 160))]
        local, shared, counts = quantize_shards(x, owners)
        self.assertEqual(counts, [2, 2])
        np.testing.assert_array_equal(shared, cast(x, "q8_K"))
        self.assertFalse(np.array_equal(local[:2], shared[:2]))
        np.testing.assert_array_equal(shared[-1], x[-1])
        _, _, _, scales, codes = quantize_shards(x, [o[::-1] for o in owners], check_layout=True)
        self.assertLess(scales[0, 0], 0)
        self.assertLess(scales[0, 1], 0)
        np.testing.assert_array_equal(scales[..., None] * codes, shared.reshape(3, 2, 256))

    def test_bad_partition_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "partition"):
            quantize_shards(np.zeros((1, 256), dtype="f4"), [np.arange(255), np.array([0])])


if __name__ == "__main__":
    unittest.main()
