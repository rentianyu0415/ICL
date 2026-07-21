import unittest

from dynamic_rubrics_rl.actions import parse_action


class ActionTests(unittest.TestCase):
    def test_accept_action(self):
        result = parse_action('{"decision":"accept","attributes":["backpack","shoes"]}', ["backpack", "shoes"])
        self.assertTrue(result.schema_valid)
        self.assertEqual(result.action.attributes, ("backpack", "shoes"))

    def test_reject_requires_empty_attributes(self):
        result = parse_action('{"decision":"reject","attributes":["hat"]}', ["hat"])
        self.assertFalse(result.schema_valid)
        self.assertTrue(result.json_valid)
        self.assertTrue(result.decision_valid)

    def test_strict_json_rejects_markdown(self):
        result = parse_action('```json\n{"decision":"reject","attributes":[]}\n```', [])
        self.assertFalse(result.json_valid)

    def test_disallowed_attribute(self):
        result = parse_action('{"decision":"accept","attributes":["background"]}', ["background"])
        self.assertFalse(result.attributes_valid)


if __name__ == "__main__":
    unittest.main()
