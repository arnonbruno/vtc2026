"""Offline checks for preview encoding and event-trigger behavior."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vtc2026" / "project" / "v2x_ieee_experiments"))
from preview_codec import decode_preview, encode_preview, event_trigger_threshold


class PreviewCodecTests(unittest.TestCase):
    def test_uncompressed_round_trip(self):
        values = np.array([0.0, 1.5, -2.0, 3.0], dtype=np.float32)
        payload, kept = encode_preview(values, len(values))
        self.assertEqual(kept, len(values))
        np.testing.assert_array_equal(decode_preview(payload, len(values)), values)

    def test_constant_preview_survives_one_coefficient(self):
        values = np.full(16, 3.25, dtype=np.float32)
        payload, kept = encode_preview(values, 1)
        self.assertEqual(kept, 1)
        np.testing.assert_allclose(decode_preview(payload, len(values)), values, atol=1e-5)

    def test_event_trigger_threshold(self):
        self.assertTrue(event_trigger_threshold([1.0], None, 0.5))
        self.assertFalse(event_trigger_threshold([1.2], [1.0], 0.5))
        self.assertTrue(event_trigger_threshold([1.6], [1.0], 0.5))
        self.assertTrue(event_trigger_threshold([1.0], [1.0], 0.0))


if __name__ == "__main__":
    unittest.main()
