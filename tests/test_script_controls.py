import unittest

from studio.script_controls import auto_tone, parse_script


class ScriptControlTests(unittest.TestCase):
    def test_directions_persist_and_reset_in_both_languages(self):
        plan = parse_script("[tone=curious][pitch=low]តើអ្នកដឹងទេ? [pause=0.7]Hello. [reset]Goodbye.")
        self.assertIn("curiosity", plan[0]["direction"])
        self.assertIn("lower", plan[2]["direction"])
        self.assertEqual(plan[1], 0.7)
        self.assertEqual(plan[-1]["direction"], "")
        self.assertTrue(all("[" not in item["text"] for item in plan if isinstance(item, dict)))

    def test_auto_tone_marks_questions_exclamations_and_paragraphs(self):
        script, changes = auto_tone("សួស្ដី។ តើអ្នកសុខសប្បាយទេ? ល្អណាស់!\n\nHello. Ready?")
        self.assertEqual(script, (
            "សួស្ដី។ [tone=curious] តើអ្នកសុខសប្បាយទេ? [tone=excited] ល្អណាស់! [pause=0.5]\n\n"
            "[reset] Hello. [tone=curious] Ready?"
        ))
        self.assertEqual(changes, 5)
        plan = parse_script(script)
        self.assertEqual(plan[0]["direction"], "")
        self.assertIn(0.5, plan)

    def test_auto_tone_detects_khmer_questions_without_question_mark(self):
        for question in ("ហេតុអ្វីអ្នកមកយឺត។", "អ្នកទៅណាម៉េច។", "ថ្លៃប៉ុន្មាន។", "អ្នកមកឬទេ។", "អ្នកញ៉ាំបាយហើយឬអត់។"):
            script, _ = auto_tone(question)
            self.assertTrue(script.startswith("[tone=curious]"), question)
        for statement in ("ខ្ញុំមិនដឹងអ្វីទេ។", "គ្មាននរណាមកទេ។"):
            self.assertEqual(auto_tone(statement), (statement, 0))

    def test_auto_tone_leaves_plain_and_marked_scripts_alone(self):
        self.assertEqual(auto_tone("សួស្ដី។ Hello."), ("សួស្ដី។ Hello.", 0))
        marked = "[tone=warm]សួស្ដី?"
        self.assertEqual(auto_tone(marked), (marked, 0))
        self.assertEqual(auto_tone(""), ("", 0))

    def test_invalid_controls_and_excess_silence_are_rejected(self):
        for script in ("Hi [happy]", "Hi [tone=unknown]", "Hi [pause=nan]", "Hi [pause=6]",
                       "Hi [pause=-1]", "Hi [pitch=low", "[pause=1]", "Hi " + "[pause=5]" * 7):
            with self.subTest(script=script), self.assertRaises(ValueError):
                parse_script(script)
