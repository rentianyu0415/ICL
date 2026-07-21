import unittest
from collections import Counter

from dynamic_rubrics_rl.states import action_combinations, build_state_drafts


class StateTests(unittest.TestCase):
    def test_action_combinations(self):
        combos = action_combinations(["a", "b", "c", "d"])
        self.assertEqual(len(combos), 1 + 4 + 6 + 4)
        self.assertIn(("a", "b", "c"), combos)

    def test_state_counts_and_balanced_positions(self):
        gallery_pids = list(range(20))
        queries = []
        summaries = []
        for index in range(40):
            pid = index % 20
            queries.append({"query_id": f"q{index}", "pid": pid, "caption": "person"})
            row = [0.0] * 20
            # The first 20 queries have a positive in Top-5. The rest have all-negative Top-5.
            if index < 20:
                row[pid] = 1.0
            for offset in range(5):
                candidate = (pid + offset + 1) % 20
                row[candidate] = 0.9 - offset * 0.01
            order = sorted(range(len(row)), key=row.__getitem__, reverse=True)
            positive_index = pid
            summaries.append(
                {
                    "top5": order[:5],
                    "top5_scores": [row[item] for item in order[:5]],
                    "rank_before": order.index(positive_index) + 1,
                    "best_positive_index": positive_index,
                    "best_positive_score": row[positive_index],
                }
            )
        drafts = build_state_drafts(
            queries,
            summaries,
            gallery_pids,
            natural_count=10,
            injected_count=5,
            hard_negative_count=5,
            seed=7,
        )
        self.assertEqual(len(drafts), 20)
        counts = Counter(draft.state_type for draft in drafts)
        self.assertEqual(counts["natural_top5"], 10)
        self.assertEqual(counts["positive_injected"], 5)
        self.assertEqual(counts["hard_negative"], 5)
        for state_type in counts:
            positions = Counter(draft.candidate_position for draft in drafts if draft.state_type == state_type)
            self.assertEqual(set(positions), set(range(5)))


if __name__ == "__main__":
    unittest.main()
