"""Synthetic CPU state round-trip using the pinned graph diagnostic helper."""

import argparse
from pathlib import Path

import numpy as np

from q35_cpu_gdn_replay import CpuAttention, CpuGdn


def check(library):
    gdn = CpuGdn(library)
    rng = np.random.default_rng(421)

    def noise(*shape):
        return rng.normal(0, .1, shape).astype("f4")

    q, ab = noise(6, 12288), noise(6, 64)
    weights = {"ssm_conv1d.weight": noise(8192, 4), "ssm_dt.bias": noise(32),
               "ssm_a": -np.exp(noise(32)), "ssm_norm.weight": np.ones(128, "f4")}
    eps = 1e-6
    ref, state = gdn(q, ab, weights, eps, keep_state=True)
    split, split_state = gdn(q, ab, weights, eps, cuts=(1, 2, 3, 5), keep_state=True)
    np.testing.assert_array_equal(split, ref)
    np.testing.assert_array_equal(split_state, state)
    _, prior = gdn(q[:2], ab[:2], weights, eps, keep_state=True)
    hist = np.vstack((np.zeros((1, 8192), "f4"), q[:2, :8192]))
    resumed, resumed_state = gdn(q[2:], ab[2:], weights, eps, cuts=(1,), keep_state=True,
                                 prior=prior, history=hist)
    np.testing.assert_array_equal(resumed, ref[2:])
    np.testing.assert_array_equal(resumed_state, state)
    attn = CpuAttention(library)
    qg, k, v = noise(6, 8192), noise(6, 512), noise(6, 512)
    norm = np.ones(256, "f4")
    initial = attn(qg, k, v, norm, norm, eps, 1e7, 1 / 16)
    last = attn(qg[-1:], k, v, norm, norm, eps, 1e7, 1 / 16)
    # Grouped and single-query CPU paths can reduce in a different order.
    np.testing.assert_allclose(last, initial[-1:], rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    check(p.parse_args().library)
    print("pinned CPU graph state controls passed")
