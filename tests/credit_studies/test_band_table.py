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

    def arm_report(self, points, scores, arms, groups=None):
        points = points.assign(g=0, v_out=[[0, 1] * 4] * len(points))
        meta = points[["prompt_id", "g"]].drop_duplicates().assign(cat=0, y1=0)
        off = points.v.to_numpy()
        self.save_scores("rate_control_s1_u250", points, off, off)
        for tag, on in scores.items():
            self.save_scores(tag, points, on, off)
        with patch.object(band.yardstick, "score_points", return_value=(points, meta)):
            return band.build(250, arms, groups)

    def test_nested_variance_and_absolute_gaps(self):
        a, b, c, d, e, _ = band.LAUNCHES
        ranks = {a: 0.0, b: 0.25, c: 0.5, d: 0.75}
        stats = band.spread(ranks)
        # Within-seed differences are 1/4. The seed means are 1/8 and 5/8.
        self.assertAlmostEqual(stats["repeat variance"], 1 / 32)
        self.assertAlmostEqual(stats["seed variance"], 1 / 8 - 1 / 64)
        self.assertAlmostEqual(stats["sample SD"], (5 / 48) ** 0.5)
        self.assertEqual(stats["mean same-seed gap"], 0.25)
        self.assertEqual(stats["mean different-seed gap"], 0.5)
        partial = band.spread({**ranks, e: 1.0})
        self.assertEqual(partial["complete seeds"], [1, 2])
        self.assertEqual(partial["repeat variance"], stats["repeat variance"])
        self.assertEqual(partial["seed variance"], stats["seed variance"])
        self.assertEqual(partial["different-seed pairs"], 8)
        self.assertEqual(band.spread({a: 0, b: 1, c: 0, d: 1})["seed variance"], 0)
        self.assertIsNone(band.spread({a: 0, c: 1})["repeat variance"])
        self.assertIsNone(band.spread({a: 0, b: 1})["seed variance"])

    def test_six_launch_spread(self):
        ranks = dict(zip(band.LAUNCHES, [0, 0.2, 0.4, 0.6, 0.8, 1]))
        stats = band.spread(ranks)
        self.assertEqual(stats["complete seeds"], [1, 2, 3])
        self.assertEqual(stats["launches"], 6)
        self.assertEqual(stats["same-seed pairs"], 3)
        self.assertEqual(stats["different-seed pairs"], 12)
        self.assertAlmostEqual(stats["sample SD"], 0.14 ** 0.5)
        self.assertAlmostEqual(stats["mean same-seed gap"], 0.2)
        self.assertAlmostEqual(stats["mean different-seed gap"], 8 / 15)
        self.assertAlmostEqual(stats["repeat variance"], 0.02)
        self.assertAlmostEqual(stats["seed variance"], 0.15)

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

    def test_arm_pair_uses_shared_points_and_command_order(self):
        problems = np.repeat([0, 1, 2], 14)
        times = np.tile(np.arange(14), 3)
        target = times.astype(float) ** 2
        points = pd.DataFrame({"prompt_id": problems, "trace_id": problems, "t": times,
                               "first": 2000, "T1": 2000, "v": target})
        left = np.where(problems == 0, np.nan, np.where(problems == 1, target, -target))
        right = np.where(problems == 1, np.nan, np.where(problems == 0, -target, target))
        files = {"left_u250": left, "right_u250": right}

        report = self.arm_report(points, files, ["left", "right", "absent"])
        self.assertEqual(report["arm coverage"], {"left": 14, "right": 14, "absent": None})
        for col in report["columns"].values():
            for name in ("left", "right"):
                row = col["arms"][name]
                self.assertEqual((row["rank"], row["problems"], row["spans"]), (0, 2, 20))
                self.assertEqual(row["differences"][band.OFF]["shared_problems"], 2)
                self.assertEqual(row["differences"]["baseline_cur_s1_a"], {"status": "missing"})
            pairs = col["arm pairs"]
            self.assertEqual(list(pairs), ["right minus left", "absent minus left", "absent minus right"])
            self.assertEqual(pairs["right minus left"]["mean"], 2)
            self.assertEqual(pairs["right minus left"]["shared_problems"], 1)
            self.assertEqual(pairs["absent minus left"], {"status": "missing"})

    def test_arm_mean_ranks_every_launch_on_the_points_all_share(self):
        # Each problem has 14 scored positions and ten spans. A missing final position removes one span.
        problems = np.repeat([0, 1, 2], 14)
        times = np.tile(np.arange(14), 3)
        target = times.astype(float) ** 2
        points = pd.DataFrame({"prompt_id": problems, "trace_id": problems, "t": times,
                               "first": 2000, "T1": 2000, "v": target})
        # Only the last span moves from highest to lowest rank, giving a rank correlation of 5/11 instead of 1.
        plain_b = np.where(times == 13, 80.0, target)
        files = {"plain_a_u250": target, "plain_b_u250": plain_b,
                 "odd_u250_h100": np.where((problems == 1) & (times == 13), np.nan, target), "new_b_u250": -target}

        groups = {"plain": ["plain_a", "plain_b"], "new": ["new_a", "new_b"], "absent": ["gone"]}
        report = self.arm_report(points, files, ["plain_a", "plain_b", "new_a=odd_u250_h100", "new_b", "gone"], groups)
        self.assertEqual(report["arm tags"]["new_a"], "odd_u250_h100")
        for col in report["columns"].values():
            # With all ten spans, the two predictions have mean rank (1 + 5/11) / 2 per problem.
            self.assertAlmostEqual(col["arm groups"]["plain"]["rank"], 8 / 11, places=4)
            self.assertEqual(col["arm groups"]["absent"], {"status": "missing"})
            pair = col["arm group pairs"]["new minus plain"]
            # Problem 1 has nine shared spans with perfect rank. The other two have ten each with mean rank 8/11.
            self.assertEqual(pair["spans"], 29)
            self.assertAlmostEqual(pair["arm means"]["plain"], 259 / 319, places=12)
            self.assertAlmostEqual(pair["unrounded"], -259 / 319, places=12)
            self.assertAlmostEqual(pair["ranks"]["plain_b"], (10 * 5 / 11 * 2 + 9) / 29, places=12)
            self.assertAlmostEqual(np.mean([gap["unrounded"] for gap in pair["cross-arm"].values()]), pair["unrounded"], places=12)
            self.assertEqual(list(pair["cross-arm"]), ["new_a minus plain_a", "new_b minus plain_a",
                                                       "new_a minus plain_b", "new_b minus plain_b"])
            self.assertEqual(list(pair["same-arm"]), ["plain_b minus plain_a", "new_b minus new_a"])
            # On 20 of 29 shared spans the problem-level rank gap is 5/11 - 1. The other nine have zero gap.
            self.assertAlmostEqual(pair["same-arm"]["plain_b minus plain_a"]["unrounded"], -(20 * 6 / 11) / 29, places=12)
            self.assertAlmostEqual(pair["same-arm"]["new_b minus new_a"]["unrounded"], -2, places=12)
            # Resampling only problem 1 gives a gap of -1. Omitting it gives -8/11.
            self.assertEqual(pair["ci95"], [-1.0, -0.7273])
            self.assertEqual(col["arm group pairs"]["absent minus new"], {"status": "missing"})
        columns = [report["columns"][key] for key in band.COLUMNS]
        rendered = "\n".join(band.arm_lines(report, columns))
        self.assertIn("Arm odd_u250_h100 | ", rendered)
        self.assertIn("new minus plain, arm means | -0.8119 [-1.0000,-0.7273]", rendered)
        self.assertIn("  plain_b on those spans | 0.6238", rendered)
        del report["arm tags"]
        for col in columns:
            col["arm group pairs"]["new minus plain"] = {key: col["arm group pairs"]["new minus plain"][key]
                                                         for key in ("mean", "ci95", "shared_problems")}
        old = "\n".join(band.arm_lines(report, columns))
        self.assertIn("Arm new_a_u250 | ", old)
        self.assertIn("new minus plain, arm means | -0.8119", old)
        self.assertNotIn("on those spans", old)

    def test_arm_mean_keeps_an_empty_cell(self):
        # Two scored positions cannot supply endpoints four indices apart.
        problems, times = np.repeat([0, 1, 2], 2), np.tile(np.arange(2), 3)
        target = times.astype(float)
        points = pd.DataFrame({"prompt_id": problems, "trace_id": problems, "t": times,
                               "first": 2000, "T1": 2000, "v": target})
        names = ["a", "b", "c", "d"]
        files = {name + "_u250": target for name in names}
        report = self.arm_report(points, files, names, {"one": ["a", "b"], "two": ["c", "d"]})
        columns = [report["columns"][key] for key in band.COLUMNS]
        pair = columns[0]["arm group pairs"]["two minus one"]
        self.assertEqual((pair["spans"], pair["unrounded"], pair["shared_problems"]), (0, None, 0))
        self.assertIn("  a on those spans | n/a", "\n".join(band.arm_lines(report, columns)))

    def test_rejects_ambiguous_arms_and_groups(self):
        for spec, message in [("twin=rate_control_s2_u900_h100", "does not name update 250"),
                              ("twin=some_folder", "does not name update 250"),
                              ("twin=a_u250/../other", "does not name update 250"),
                              ("twin=./a_u250", "does not name update 250"), ("a minus b", "minus"),
                              (band.LENGTH + "=a_u250", "reference row"), ("baseline_cur_s1_a", "reference row")]:
            with self.subTest(spec=spec), self.assertRaisesRegex(ValueError, message):
                band.arm_tag(spec, 250)
        self.assertEqual(band.arm_tag("twin=rate_control_s2_u250_h100", 250), ("twin", "rate_control_s2_u250_h100"))
        points = pd.DataFrame({"prompt_id": [0], "trace_id": ["x"], "first": [100], "T1": [100], "t": [0], "v": [0.]})
        for specs in (["a", "a"], ["a", "b=a_u250"]):
            with self.subTest(specs=specs), self.assertRaisesRegex(ValueError, "repeated"):
                self.arm_report(points, {}, specs)
        for groups in ({"one": ["a", "a"]}, {"one": ["a", "b"], "two": ["a", "c"]}):
            with self.subTest(groups=groups), self.assertRaisesRegex(ValueError, "twice"):
                self.arm_report(points, {}, ["a", "b", "c"], groups)

    def test_rejects_mismatched_files(self):
        points = pd.DataFrame({"trace_id": ["x", "x"], "t": [0, 1]})
        reference = np.array([1.0, np.nan])
        self.save_scores("reference", points, reference, reference)
        for on, off, message in [(reference, [2, np.nan], "adapter-off array"),
                                 ([1, 0], reference, "finite mask")]:
            self.save_scores("other", points, on, off)
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    band.load_values(points, {"a": "reference", "b": "other"})

    def test_h100_preference_and_900_alias(self):
        for tag in ("rate_control_s1_u500", "rate_control_s1_u500_h100", "rate_control_s1"):
            (self.folder / tag).mkdir()
            (self.folder / tag / "score_old.values.npz").touch()
        self.assertEqual(band.select_tags(500, self.folder)["rate_control_s1"], "rate_control_s1_u500_h100")
        self.assertEqual(band.select_tags(900, self.folder)["rate_control_s1"], "rate_control_s1")
        self.assertIsNone(band.select_tags(1800, self.folder)["rate_control_s1"])


if __name__ == "__main__":
    unittest.main()
