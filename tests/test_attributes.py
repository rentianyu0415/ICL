import unittest

from dynamic_rubrics_rl.attributes import (
    AttributeValue,
    attribute_relation,
    extract_query_attributes,
    parse_qa_captions,
    select_dynamic_attributes,
)


QA = """1. The person is male.
2. The person has short black hair.
3. The person is wearing a red jacket.
4. The person is wearing black pants.
5. The clothes have no visible patterns.
6. The shoes are not clearly visible.
7. The person is not wearing glasses.
8. The person is not wearing a scarf.
9. The person is holding a phone.
10. The person is carrying a black backpack.
11. The person is not wearing a hat.
12. The person is wearing a belt.
13. The person is walking.
14. The background contains cars.
15. There are other people.
"""


class AttributeTests(unittest.TestCase):
    def test_parse_13_identity_categories(self):
        values = parse_qa_captions(QA)
        self.assertEqual(len(values), 13)
        self.assertFalse(values["shoes"].visible)
        self.assertEqual(values["shoes"].confidence, 0.0)
        self.assertNotIn("background", values)

    def test_duplicate_relation(self):
        query = extract_query_attributes("A man wearing a red jacket and black pants.")
        values = parse_qa_captions(QA)
        duplicate, conflict = attribute_relation(query, values["upper_body"])
        self.assertTrue(duplicate)
        self.assertFalse(conflict)

    def test_positive_candidate_conflicts_with_negative_query(self):
        query = extract_query_attributes("A man without a backpack.")
        values = parse_qa_captions(QA)
        duplicate, conflict = attribute_relation(query, values["backpack"])
        self.assertFalse(duplicate)
        self.assertTrue(conflict)

    def test_color_conflict(self):
        query = extract_query_attributes("A man wearing a blue jacket.")
        values = parse_qa_captions(QA)
        duplicate, conflict = attribute_relation(query, values["upper_body"])
        self.assertFalse(duplicate)
        self.assertTrue(conflict)

    def test_dynamic_selection_uses_visible_novel_difference(self):
        candidate = parse_qa_captions(QA)
        peer_qa = QA.replace("black backpack", "white backpack").replace("holding a phone", "holding an umbrella")
        peer = parse_qa_captions(peer_qa)
        allowed, rubrics = select_dynamic_attributes(
            "A man wearing a red jacket and black pants.", candidate, [candidate, peer, peer, peer, peer]
        )
        self.assertIn("backpack", allowed)
        self.assertTrue(1 <= len(rubrics) <= 3)


if __name__ == "__main__":
    unittest.main()
