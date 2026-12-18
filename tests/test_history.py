import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from studio import history


class HistoryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.outputs = self.root / "outputs"
        self.outputs.mkdir()
        patcher = patch.object(history, "OUTPUT_DIR", self.outputs)
        patcher.start()
        self.addCleanup(patcher.stop)

    def take(self, name, seconds=1.5):
        sf.write(self.outputs / name, np.zeros(int(16000 * seconds)), 16000)

    def test_rows_and_summary_describe_takes(self):
        self.take("a.wav", 65)
        rows = history.history_rows()
        self.assertEqual(rows[0][0], "a.wav")
        self.assertEqual(rows[0][1], "1:05")
        self.assertEqual(history.history_summary()[0], 1)

    def test_delete_refuses_paths_outside_outputs(self):
        outside = self.root / "voices.wav"
        sf.write(outside, np.zeros(1600), 16000)
        (self.outputs / "notes.txt").write_text("keep")
        for name in ("../voices.wav", str(outside), "notes.txt", "", None, "missing.wav"):
            self.assertFalse(history.delete_take(name), name)
        self.assertTrue(outside.exists())
        self.assertTrue((self.outputs / "notes.txt").exists())

    def test_delete_and_clear_remove_only_takes(self):
        self.take("a.wav")
        self.take("b.wav")
        (self.outputs / "notes.txt").write_text("keep")
        self.assertTrue(history.delete_take("a.wav"))
        self.assertFalse((self.outputs / "a.wav").exists())
        self.assertEqual(history.clear_takes(), 1)
        self.assertEqual(history.history_rows(), [])
        self.assertTrue((self.outputs / "notes.txt").exists())


if __name__ == "__main__":
    unittest.main()
