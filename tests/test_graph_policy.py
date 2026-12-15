import os
import unittest
from unittest.mock import Mock, patch

from elephas.gpu.bench_graphs import samples, summary
from elephas.gpu.text_graphs import TextGraphs


class GraphPolicyTest(unittest.TestCase):
    def test_default_eager_and_strict_cap(self):
        with patch.dict(os.environ, {}, clear=True):
            cache = TextGraphs()
        self.assertEqual(cache.stats()["capacity"], 0)
        for _ in range(5):
            self.assertFalse(cache._promote((1, 32, False)))
        for capacity in (-1, 9, True, "2"):
            with self.assertRaises(ValueError):
                TextGraphs(capacity)

    def test_bounded_candidates_and_padded_dispatch_are_independent(self):
        cache = TextGraphs(2)
        for i in range(100, 300):
            self.assertFalse(cache._promote((1, i, False)))
        self.assertEqual(len(cache._pending), 64)
        for shape in [(1, 0), (33, 32), (1, 1025), (5, 1024)]:
            for _ in range(4):
                self.assertFalse(cache._promote((*shape, False)))
        for padded in (True, False):
            key = (8, 21, padded)
            self.assertEqual([cache._promote(key) for _ in range(3)], [False, False, True])
            cache._slots[key] = object()
        for _ in range(5):
            self.assertFalse(cache._promote((8, 22, False)))

    def test_capture_mismatch_disables_replay_and_returns_reference(self):
        tensors = Mock(shape=(1, 20))
        data = {"input_ids": tensors, "attention_mask": tensors}
        cache = TextGraphs(2)
        torch = Mock()
        torch.equal.return_value = False
        model = Mock()
        with (
            patch.dict("sys.modules", {"torch": torch}),
            patch.object(cache, "_eligible", return_value=True),
            patch("elephas.gpu.text_graphs._Slot") as slot,
            patch("elephas.gpu.text_graphs._pool", return_value="reference"),
        ):
            slot.return_value.replay.return_value = "incorrect"
            for _ in range(8):
                self.assertEqual(cache.pooled(model, data, padded=False), "reference")
        slot.assert_called_once()
        self.assertTrue(cache.stats()["disabled"])
        self.assertEqual(cache.stats()["slots"], 0)
        self.assertEqual(cache.stats()["rejections"], 1)

    def test_dataset_and_timing(self):
        first, second = (samples(i, 8, True) for i in (2, 3))
        self.assertEqual(max(map(len, first)), max(map(len, second)))
        self.assertNotEqual(sorted(map(len, first)), sorted(map(len, second)))
        self.assertEqual(summary([3, 2, 1, 4]), {"median_ms": 2.5, "p95_ms": 4})


if __name__ == "__main__":
    unittest.main()
