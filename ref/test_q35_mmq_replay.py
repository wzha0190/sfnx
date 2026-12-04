"""CPU fixtures for the 35B matched-operation diagnostic."""

from types import SimpleNamespace
import unittest

import numpy as np
from gguf import GGMLQuantizationType

from q35_margin_trace import cutoff
from q35_mmq_replay import project


class MmqReplay(unittest.TestCase):
    def test_q4_scale_and_quantized_sum_are_rounded_independently(self):
        raw = np.full((1, 144), 0x33, dtype=np.uint8)
        raw[0, 0:4] = np.array([.75, 1.25], dtype="<f2").view(np.uint8)
        raw[0, 4:16] = 0x11
        x = np.resize(np.linspace(-.675, .75, 32, dtype=np.float32), (1, 256))
        exp = 0.
        for g in range(8):
            v = x[0, 32*g:32*(g+1)]
            inv = np.float32(127) / max(abs(v))
            d = np.float32(1) / inv
            qsum = sum(int(np.copysign(np.floor(abs(z * inv) + .5), z)) for z in v)
            sc, mn = (17, 17) if g < 4 else (1, 1)
            exp += .75 * sc * 3 * float(np.float16(d)) * qsum - 1.25 * mn * float(np.float16(d * qsum))
        mat = SimpleNamespace(data=raw, tensor_type=GGMLQuantizationType.Q4_K)
        np.testing.assert_allclose(project(mat, x, "mmq"), [[exp]], rtol=1.e-6)
        np.testing.assert_array_equal(project(mat, np.zeros_like(x), "mmq"), [[0.]])

    def test_q6_uses_f32_activation_scale(self):
        raw = np.full((1, 210), 0x22, dtype=np.uint8)
        raw[0, 128:192] = 0
        raw[0, 192:208] = 3
        raw[0, 208:210] = np.array([.5], dtype="<f2").view(np.uint8)
        x = np.full((1, 256), .43775, dtype=np.float32)
        mat = SimpleNamespace(data=raw, tensor_type=GGMLQuantizationType.Q6_K)
        np.testing.assert_allclose(project(mat, x, "mmq"), [[-.5 * 30 * 3 * 256 * float(x[0, 0])]], rtol=1.e-6)
        self.assertNotEqual(project(mat, x, "mmq").item(), project(mat, x, "q8_1").item())

    def test_top_boundary_tracks_reference_pair_after_reordering(self):
        before = np.array([[9, 8, 7, 6, 5, 4, 3, .25, .24, 0]])
        after = np.array([[9, 8, 7, 6, 5, 4, 3, .22, .23, 0]])
        r = cutoff(before, after)["rows"][0]
        self.assertTrue(r["route_changed"])
        self.assertEqual((r["reference_rank8"], r["reference_rank9"]), (7, 8))
        self.assertAlmostEqual(r["reference_margin"], .01)
        self.assertAlmostEqual(r["candidate_same_pair"], -.01)


if __name__ == "__main__":
    unittest.main()
