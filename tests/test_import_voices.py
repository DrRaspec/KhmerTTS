import unittest

import numpy as np

from training.import_voices import SAMPLE_RATE, build_reference, noise_ratio


def clip(seconds, text, level=0.1, noise=0.0):
    audio = np.full(int(seconds * SAMPLE_RATE), level, dtype=np.float32)
    audio[::7] = noise
    return {"audio": audio, "text": text, "noise": noise_ratio(audio)}


class ImportVoicesTests(unittest.TestCase):
    def test_prefers_single_clean_clip_near_target_length(self):
        audio, transcript = build_reference([clip(3, "short"), clip(10, "ten"), clip(19, "long")])
        self.assertEqual(transcript, "ten")
        self.assertAlmostEqual(len(audio) / SAMPLE_RATE, 10, places=2)
        self.assertLessEqual(float(np.max(np.abs(audio))), 0.95 + 1e-6)

    def test_joins_short_clips_with_matching_transcript_within_limit(self):
        audio, transcript = build_reference([clip(3, f"part{i}") for i in range(10)])
        words = transcript.split()
        self.assertEqual(len(words), len(set(words)))
        expected = len(words) * 3 + (len(words) - 1) * 0.3
        self.assertAlmostEqual(len(audio) / SAMPLE_RATE, expected, places=2)
        self.assertGreaterEqual(len(audio) / SAMPLE_RATE, 7)
        self.assertLessEqual(len(audio) / SAMPLE_RATE, 20)

    def test_skips_clipped_audio_when_clean_audio_exists(self):
        _, transcript = build_reference([clip(10, "clipped", level=1.0), clip(9, "clean")])
        self.assertEqual(transcript, "clean")


if __name__ == "__main__":
    unittest.main()
