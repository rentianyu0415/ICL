import unittest

from dynamic_rubrics_rl.verify_runs import compare_configs


class VerifyRunTests(unittest.TestCase):
    def test_only_reward_and_output_may_differ(self):
        left = {
            "data": {"seed": 42},
            "custom_reward_function": {"name": "compute_outcome_scores"},
            "trainer": {"experiment_name": "outcome"},
        }
        right = {
            "data": {"seed": 42},
            "custom_reward_function": {"name": "compute_rubric_scores"},
            "trainer": {"experiment_name": "rubric"},
        }
        self.assertTrue(compare_configs(left, right)["passed"])

    def test_seed_difference_fails(self):
        result = compare_configs({"data": {"seed": 1}}, {"data": {"seed": 2}})
        self.assertFalse(result["passed"])


if __name__ == "__main__":
    unittest.main()
