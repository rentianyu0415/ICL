import tempfile
import unittest
from pathlib import Path


class ParquetContractTests(unittest.TestCase):
    def test_multimodal_image_dictionary_round_trip(self):
        try:
            import pandas as pd
            import pyarrow  # noqa: F401
        except ImportError:
            self.skipTest("pandas/pyarrow are not installed in the CPU authoring environment")
        from dynamic_rubrics_rl.states import write_parquet

        row = {
            "data_source": "rstp",
            "prompt": [{"role": "user", "content": "<image>\nquery"}],
            "images": [{"image": "/tmp/person.jpg", "min_pixels": 50176, "max_pixels": 50176}],
            "ability": "person_retrieval_policy",
            "reward_model": {"style": "rule", "ground_truth": {"decision": "reject", "attributes": []}},
            "extra_info": {"state_id": "x", "allowed_attributes": [], "reward_lookup": []},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.parquet"
            write_parquet([row], path)
            restored = pd.read_parquet(path).iloc[0]
            image = restored["images"][0]
            self.assertEqual(image["image"], "/tmp/person.jpg")
            self.assertEqual(image["min_pixels"], 50176)


if __name__ == "__main__":
    unittest.main()
