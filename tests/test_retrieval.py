import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


class RetrievalTests(unittest.TestCase):
    def test_official_rde_tuple_config_loads_safely(self):
        from dynamic_rubrics_rl.retrieval import ICLRDERetriever

        with TemporaryDirectory() as directory:
            path = Path(directory) / "configs.yaml"
            path.write_text("img_size: !!python/tuple\n- 384\n- 128\n", encoding="utf-8")
            config = ICLRDERetriever._load_yaml(path)
        self.assertEqual(config["img_size"], (384, 128))

    def test_vectorized_best_positive_rank(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed in the CPU authoring environment")
        from dynamic_rubrics_rl.retrieval import batch_best_positive_ranks

        scores = torch.tensor([[0.9, 0.1, 0.8], [0.2, 0.7, 0.6]])
        ranks = batch_best_positive_ranks(scores, [3, 2], [1, 2, 3])
        self.assertEqual(ranks, [2, 1])


if __name__ == "__main__":
    unittest.main()
