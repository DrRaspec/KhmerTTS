import unittest

from studio.script_controls import parse_script


class ScriptControlTests(unittest.TestCase):
    def test_directions_persist_and_reset_in_both_languages(self):
        plan = parse_script("[tone=curious][pitch=low]តើអ្នកដឹងទេ? [pause=0.7]Hello. [reset]Goodbye.")
        self.assertIn("curiosity", plan[0]["direction"])
        self.assertIn("lower", plan[2]["direction"])
        self.assertEqual(plan[1], 0.7)
        self.assertEqual(plan[-1]["direction"], "")
        self.assertTrue(all("[" not in item["text"] for item in plan if isinstance(item, dict)))

    def test_invalid_controls_and_excess_silence_are_rejected(self):
        for script in ("Hi [happy]", "Hi [tone=unknown]", "Hi [pause=nan]", "Hi [pause=6]",
                       "Hi [pause=-1]", "Hi [pitch=low", "[pause=1]", "Hi " + "[pause=5]" * 7):
            with self.subTest(script=script), self.assertRaises(ValueError):
                parse_script(script)
