from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from floor_match.similarity import (  # noqa: E402
    clip_mismatch_penalty,
    mix_adjusted_weights,
    plank_mix,
    scores_to_ranks,
)


class FusionInvariantTests(unittest.TestCase):
    def test_plank_mix_is_feature_not_filename(self):
        self.assertEqual(plank_mix(0.0), 0.0)
        self.assertGreater(plank_mix(0.30), plank_mix(0.14))
        self.assertEqual(plank_mix(1.0), 1.0)

    def test_clip_penalty_scales_with_catalog_size(self):
        ranks_20 = np.arange(1, 21, dtype=np.float32)
        ranks_40 = np.arange(1, 41, dtype=np.float32)
        pen_20 = clip_mismatch_penalty(ranks_20, 20)
        pen_40 = clip_mismatch_penalty(ranks_40, 40)
        # Rank 13/20 and rank 26/40 are the same fraction (0.65) → zero penalty.
        self.assertAlmostEqual(float(pen_20[12]), 0.0, places=5)
        self.assertAlmostEqual(float(pen_40[25]), 0.0, places=5)
        # Last rank is fully penalized on both catalogs.
        self.assertGreaterEqual(float(pen_20[-1]), 0.99)
        self.assertGreaterEqual(float(pen_40[-1]), 0.99)

    def test_mix_weights_do_not_use_query_names(self):
        base = {"clip": 0.36, "color": 0.38, "texture": 0.12, "pattern": 0.14, "material": 0.0}
        high, mix_high = mix_adjusted_weights(base, 0.40)
        low, mix_low = mix_adjusted_weights(base, 0.05)
        self.assertGreater(mix_high, mix_low)
        self.assertLess(high["clip"], low["clip"])
        self.assertGreater(high["color"], low["color"])

    def test_scores_to_ranks_order(self):
        ranks = scores_to_ranks(np.array([0.1, 0.9, 0.5], dtype=np.float32))
        np.testing.assert_array_equal(ranks, np.array([3, 1, 2], dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
