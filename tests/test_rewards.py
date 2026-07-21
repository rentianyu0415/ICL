import unittest

from dynamic_rubrics_rl.rewards import (
    anchor_reward,
    compute_outcome_scores,
    normalized_rank_change,
    score_action,
)
from dynamic_rubrics_rl.gates import analyze_decision_semantics, analyze_exploration


EXTRA = {
    "allowed_attributes": ["backpack", "shoes"],
    "dynamic_rubrics": [{"category": "backpack", "weight": 1.0, "confidence": 1.0}],
    "should_accept": True,
    "rank_before": 10,
    "gallery_size": 100,
    "reward_lookup": [
        {"attributes": [], "rank_after": 10, "ret_reward": 0.0},
        {"attributes": ["backpack"], "rank_after": 5, "ret_reward": 5 / 9},
        {"attributes": ["shoes"], "rank_after": 10, "ret_reward": 0.0},
        {"attributes": ["backpack", "shoes"], "rank_after": 5, "ret_reward": 5 / 9},
    ],
}


class RewardTests(unittest.TestCase):
    def test_rank_normalization(self):
        self.assertEqual(normalized_rank_change(10, 1, 100), 0.9)
        self.assertEqual(normalized_rank_change(1, 100, 100), -0.99)
        self.assertEqual(normalized_rank_change(10, 10, 100), 0.0)
        self.assertEqual(normalized_rank_change(1, 2, 100), -0.5)

    def test_anchor_is_symmetric(self):
        self.assertEqual(anchor_reward("accept", False), -1.0)
        self.assertEqual(anchor_reward("reject", False), 1.0)
        self.assertEqual(anchor_reward("reject", True), -1.0)

    def test_decision_reward_balances_split_class_frequency(self):
        weighted = dict(EXTRA, should_accept=True, decision_weight=1.25)
        result = score_action('{"decision":"accept","attributes":["backpack"]}', weighted, "outcome")
        self.assertAlmostEqual(result.anchor, 1.25)

    def test_rubric_reward_components(self):
        result = score_action('{"decision":"accept","attributes":["backpack"]}', EXTRA, "rubric")
        self.assertTrue(result.schema_valid)
        self.assertAlmostEqual(result.ret, 0.5)
        self.assertEqual(result.anchor, 1.0)
        self.assertEqual(result.attr, 1.0)
        self.assertEqual(result.eff, 1.0)

    def test_redundant_attribute_is_penalized(self):
        result = score_action('{"decision":"accept","attributes":["backpack","shoes"]}', EXTRA, "rubric")
        self.assertEqual(result.eff, 0.0)

    def test_harmful_attribute_is_penalized(self):
        harmful = dict(EXTRA)
        harmful["reward_lookup"] = [
            {"attributes": [], "rank_after": 10, "ret_reward": 0.0},
            {"attributes": ["shoes"], "rank_after": 20, "ret_reward": -0.2},
        ]
        result = score_action('{"decision":"accept","attributes":["shoes"]}', harmful, "rubric")
        self.assertEqual(result.eff, -1.0)

    def test_invalid_json_is_negative(self):
        result = score_action("accept", EXTRA, "rubric")
        self.assertFalse(result.schema_valid)
        self.assertLess(result.score, 0)

    def test_batch_entrypoint(self):
        result = compute_outcome_scores(
            ["rstp"],
            ['{"decision":"accept","attributes":["backpack"]}'],
            [None],
            [EXTRA],
        )
        self.assertEqual(len(result), 1)
        self.assertIn("score", result[0])
        self.assertTrue(result[0]["acc"])

    def test_acc_means_decision_correct_not_schema_valid(self):
        negative = dict(EXTRA, should_accept=False)
        result = compute_outcome_scores(
            ["rstp"],
            ['{"decision":"accept","attributes":["backpack"]}'],
            [None],
            [negative],
        )[0]
        self.assertTrue(result["schema_valid"])
        self.assertFalse(result["decision_correct"])
        self.assertFalse(result["acc"])

    def test_exact_total_weights(self):
        result = score_action('{"decision":"accept","attributes":["backpack"]}', EXTRA, "outcome")
        self.assertAlmostEqual(result.score, 0.65 * 0.5 + 0.35)

    def test_wrong_candidate_accept_cannot_gain_from_retrieval_or_attributes(self):
        negative = dict(EXTRA, should_accept=False)
        accepted = score_action('{"decision":"accept","attributes":["backpack"]}', negative, "rubric")
        rejected = score_action('{"decision":"reject","attributes":[]}', negative, "rubric")
        self.assertEqual(accepted.ret, -1.0)
        self.assertEqual(accepted.attr, -1.0)
        self.assertEqual(accepted.eff, -1.0)
        self.assertLess(accepted.score, rejected.score)

    def test_correct_decision_beats_wrong_decision_in_both_modes(self):
        for should_accept in (True, False):
            extra = dict(EXTRA, should_accept=should_accept)
            accept = score_action('{"decision":"accept","attributes":["backpack"]}', extra, "outcome")
            reject = score_action('{"decision":"reject","attributes":[]}', extra, "outcome")
            self.assertEqual(accept.score > reject.score, should_accept)

    def test_decision_semantics_gate(self):
        positive = dict(EXTRA, state_id="positive")
        negative = dict(EXTRA, state_id="negative", should_accept=False)
        result = analyze_decision_semantics([positive, negative])
        self.assertTrue(result["decision_semantics_passed"])
        self.assertGreater(result["minimum_correct_decision_margin"], 0)

    def test_exploration_gate_checks_group_variance_and_negative_rejects(self):
        positive = dict(EXTRA, state_id="positive")
        negative = dict(EXTRA, state_id="negative", should_accept=False)
        accept = '{"decision":"accept","attributes":["backpack"]}'
        reject = '{"decision":"reject","attributes":[]}'
        outputs = [accept, reject] * 2
        extras = [positive, positive, negative, negative]
        result = analyze_exploration(outputs, extras)
        self.assertTrue(result["exploration_passed"])
        self.assertEqual(result["negative_reject_coverage_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
