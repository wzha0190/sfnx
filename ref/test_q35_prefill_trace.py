import unittest

import numpy as np

from q35_prefill_trace import BUDGET, CARDS, POOL, expert_cutoff, qsa_check, ring_check


class PrefillTraceTest(unittest.TestCase):
    def test_ring_tracks_chunk_dependent_association(self):
        pos = 100
        trace = {(pos, 0, f"gdn_local{c}"): np.array([x], dtype=np.float32)
                 for c, x in enumerate((1.e8, -1.e8, 1.))}
        trace[pos, 0, "gdn_sum"] = np.array([1.], dtype=np.float32)
        np.testing.assert_array_equal(ring_check(trace, pos, False), [1.])
        with self.assertRaisesRegex(ValueError, "observed shard"):
            ring_check(trace, pos, True)

    def test_cutoff_ignores_shared_and_breaks_ties_by_id(self):
        chosen, margin = expert_cutoff(np.array([0.] * 256 + [100.]))
        self.assertEqual(chosen, set(range(8)))
        self.assertEqual(margin, 0)

    def test_qsa_oracle_respects_ties_card_ownership_and_tail(self):
        pos = (BUDGET + 1) * POOL + 1
        trace = {(pos, 3, "qsa_scores"): np.zeros(BUDGET + 1)}
        chosen = [*range(BUDGET * POOL), pos - 1, pos]
        for c in range(CARDS):
            local = [(p // POOL // CARDS) * POOL + p % POOL for p in chosen if p // POOL % CARDS == c]
            trace[pos, 3, f"qsa_cells{c}"] = np.array([len(local), *local], dtype=np.float32)
        self.assertEqual(qsa_check(trace, pos), (set(range(BUDGET)), 0))
        trace[pos, 3, "qsa_cells0"][-1] -= 4
        with self.assertRaisesRegex(ValueError, "score oracle"):
            qsa_check(trace, pos)


if __name__ == "__main__":
    unittest.main()
