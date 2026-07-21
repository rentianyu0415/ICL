import unittest

from dynamic_rubrics_rl.balance_states import build_class_conditioned_rows


def _row(index: int, should_accept: bool) -> dict:
    return {"extra_info": {"state_id": str(index), "should_accept": should_accept}, "index": index}


class BalanceStateTests(unittest.TestCase):
    def test_every_batch_has_both_decisions(self):
        rows = [_row(i, i < 5) for i in range(10)]
        output = build_class_conditioned_rows(rows, batch_size=4, seed=42, steps=2)
        self.assertEqual(len(output), 8)
        for start in range(0, len(output), 4):
            labels = [row["extra_info"]["should_accept"] for row in output[start : start + 4]]
            self.assertEqual(sum(labels), 2)

    def test_no_rows_are_duplicated(self):
        rows = [_row(i, i % 3 != 0) for i in range(12)]
        output = build_class_conditioned_rows(rows, batch_size=2, seed=7)
        ids = [row["index"] for row in output]
        self.assertEqual(len(ids), len(set(ids)))

    def test_odd_batch_is_rejected(self):
        with self.assertRaises(ValueError):
            build_class_conditioned_rows([_row(0, True), _row(1, False)], batch_size=3)
