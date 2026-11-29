"""Test how the table ranks predicted changes in the chance of a correct answer within problems and sampled responses.
Paired comparisons use only spans shared by the forecasts, each connecting two scored positions in one response.

Usage: python tests/credit_studies/test_band_table.py
"""
import sys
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

    def test_all_distances_includes_sparse_bands(self):
        points = pd.DataFrame(dict(trace_id="x", t=np.arange(16) * 100, first=1500, T1=1500))
        finite = np.ones(len(points), dtype=bool)
        finite[5] = False
        _, spans = band.span_sets(points, finite)
        starts, ends = spans["All"]
        expected = [i for i in range(12) if i != 5 and i + 4 != 5]
        np.testing.assert_array_equal(starts, expected)
        np.testing.assert_array_equal(ends, np.array(expected) + 4)
        self.assertEqual(len(spans["Early"][0]), 0)

    def test_table_arguments_select_distinct_output_files(self):
        variants = [[], ["--arms", "a"], ["--arms", "a=a_u500", "b"],
                    ["--arms", "a", "b", "--groups", "pair=a+b"],
                    ["--arms", "a", "b", "--groups", "pair=b+a"]]
        with patch.object(band, "TABLES", self.folder), patch.object(band, "build", return_value={}), \
                patch.object(band, "table", return_value="report"):
            for args in variants:
                with patch.object(sys, "argv", ["band_table", "500", *args]):
                    band.main()
        for suffix in ("json", "txt"):
            self.assertEqual(len(list(self.folder.glob(f"band_table_500*.{suffix}"))), len(variants))

    def test_no_answered_peer_has_one_baseline_grade(self):
        points = pd.DataFrame(dict(prompt_id=["sole", "none"], g=[0, 0]))
        meta = points.assign(y1=[1, 0], cat=[0, -1])
        own, peers = band.own_and_peer_grades(points, meta)
        np.testing.assert_array_equal(own, [1, 0])
        np.testing.assert_array_equal(peers, [0, 0])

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
