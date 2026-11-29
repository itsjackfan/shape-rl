"""Test how the table ranks predicted changes in the chance of a correct answer within problems and sampled responses.
Paired comparisons use only spans shared by the forecasts, each connecting two scored positions in one response.

Usage: python tests/credit_studies/test_band_table.py
"""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from credit_studies import band_table as band
import numpy as np
import pandas as pd


class BandTableTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(band, "SCORES", self.folder))

    def save_scores(self, tag, points, on, off):
        folder = self.folder / tag
        folder.mkdir(exist_ok=True)
        path = folder / "score_old.values.npz"
        np.savez(path, keys=points.trace_id.to_numpy(), t=points.t.to_numpy(), on=on, off=off)
        return path

    def test_missing_launch_is_reported_and_excluded_from_mean(self):
        # Fourteen scored positions give ten spans from position i to i + 4, all far enough before the answer.
        first, second, third, *_ = band.LAUNCHES
        tag = first + "_u500"
        target = np.linspace(0, 1, 14) ** 2
        points = pd.DataFrame({"prompt_id": 1, "trace_id": "x", "g": 0, "t": np.arange(14),
                               "first": 2000, "T1": 2000, "v": target, "v_out": [[0, 1] * 4] * 14})
        meta = pd.DataFrame({"prompt_id": [1, 1], "g": [0, 1], "cat": [0, 1], "y1": [1, 0]})
        available = {name + "_u500": target for name in (first, third, *band.EARLIER)}
        available[second + "_u500"] = -target

        paths = {tag: self.save_scores(tag, points, on, -target) for tag, on in available.items()}
        with patch.object(band.yardstick, "score_points", return_value=(points, meta)):
            full = band.build(500)
            paths[third + "_u500"].unlink()
            report = band.build(500)
        self.assertEqual(report["spans"], full["spans"])
        for key, col in report["columns"].items():
            full_rows = full["columns"][key]["rows"]
            self.assertEqual(col["rows"].keys(), full_rows.keys())
            for name in full_rows.keys() - {band.MEAN, third}:
                self.assertEqual(col["rows"][name], full_rows[name], (key, name))
            self.assertEqual(col["rows"][third], {"status": "missing"})
            self.assertEqual(full_rows[third]["rank"], 1)
            self.assertAlmostEqual(full_rows[band.MEAN]["rank"], 1 / 3, places=4)
            mean = col["rows"][band.MEAN]
            self.assertEqual(mean["rank"], 0)
            self.assertEqual(mean["differences"][band.OFF]["ci95"], [1, 1])
            self.assertEqual(col["spread"]["launches"], 2)
        missing = third + "_u500"
        self.assertIn(missing, report["missing"])
        self.assertNotIn(tag, report["missing"])
        rendered = band.table(report)
        self.assertIn(missing + " | " + " | ".join(["missing"] * 4), rendered)
        self.assertIn(missing, rendered.splitlines()[-1])


if __name__ == "__main__":
    unittest.main()
