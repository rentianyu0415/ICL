import unittest

from dynamic_rubrics_rl.metrics import binary_metrics, rank_metrics, spearman_correlation


class MetricTests(unittest.TestCase):
    def test_retrieval_uses_ground_truth_pids(self):
        scores = [[0.9, 0.1, 0.2], [0.1, 0.8, 0.3]]
        result = rank_metrics(scores, [10, 20], [10, 20, 30])
        self.assertEqual(result["rank1"], 100.0)
        self.assertEqual(result["mAP"], 100.0)

    def test_binary_metrics(self):
        result = binary_metrics([True, False, False], [True, True, False])
        self.assertAlmostEqual(result["false_accept_rate"], 0.5)

    def test_spearman(self):
        self.assertAlmostEqual(spearman_correlation([1, 2, 3], [2, 4, 8]), 1.0)


if __name__ == "__main__":
    unittest.main()
