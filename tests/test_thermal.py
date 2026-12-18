import unittest

from studio.thermal import DEFAULT_HEAT_LIMIT, heat_label, too_hot


class ThermalTests(unittest.TestCase):
    def test_limits_compare_levels(self):
        self.assertFalse(too_hot(DEFAULT_HEAT_LIMIT, "warm"))
        self.assertTrue(too_hot(DEFAULT_HEAT_LIMIT, "hot"))
        self.assertTrue(too_hot(DEFAULT_HEAT_LIMIT, "critical"))
        self.assertTrue(too_hot("Warm · stop early", "warm"))
        self.assertFalse(too_hot("Critical only", "hot"))
        self.assertFalse(too_hot("Off", "critical"))

    def test_unknown_heat_never_blocks(self):
        from unittest.mock import patch
        with patch("studio.thermal.heat_level", return_value=None):
            self.assertFalse(too_hot(DEFAULT_HEAT_LIMIT))
            self.assertEqual(heat_label(), "Not available")
