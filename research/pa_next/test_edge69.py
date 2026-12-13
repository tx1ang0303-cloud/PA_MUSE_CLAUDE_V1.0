from types import SimpleNamespace as NS
from unittest import TestCase, main

import numpy as np

from edge69_account import choose
from edge69_signal import cluster, excluded, groups, manifest, observation, wave, week


class Cases(TestCase):
    def setUp(self):
        self.x = np.array(
            [(t, 100, 101, 99, 100, 1) for t in range(60, 11100, 60)], float
        )
        self.f = np.empty((0, 2))

    def examine(self, d=1, h=60, deadline=10000):
        return observation(self.x, self.f, 5400, d, h, deadline)

    def test_manifest(self):
        manifest()

    def test_flat(self):
        r = self.examine()
        self.assertEqual(
            (r["net"], r["opposite"], r["low"], r["hard"]), (-28, -28, -14, -38)
        )

    def test_at_signal(self):
        self.x[self.x[:, 0] == 5400, 1] = 1000.0
        self.assertEqual(self.examine()["gross"], 0)

    def test_one_minute(self):
        self.assertEqual(self.examine()["a"], 5460)

    def test_move(self):
        self.x[self.x[:, 0] == 9060, 1] = 101.0
        self.assertAlmostEqual(self.examine()["net"], 100 - 14 * 2.01)

    def test_opposite(self):
        self.x[self.x[:, 0] == 9060, 1] = 99.0
        self.assertAlmostEqual(self.examine(-1)["net"], self.examine()["opposite"])

    def test_fee(self):
        self.f = np.array([[5460, 0.1], [7200, 0.001], [9120, 0.2]])
        self.assertAlmostEqual(self.examine()["funding"], 10)
        self.assertAlmostEqual(self.examine(-1)["funding"], -10)

    def test_no_lookahead(self):
        self.x[self.x[:, 0] > 6360, 1] = 300
        self.assertEqual(self.examine(h=15)["net"], -28)

    def test_cutoff(self):
        self.assertIsNone(self.examine(deadline=9059))

    def test_missing(self):
        self.x = self.x[self.x[:, 0] != 5520]
        self.assertIsNone(self.examine())

    def test_skip_empty(self):
        self.x[self.x[:, 0] == 9060, 5] = 0
        self.assertIsNone(self.examine())

    def test_unknown(self):
        self.assertRaises(ValueError, self.examine, h=10)

    def test_sides(self):
        self.assertRaises(ValueError, self.examine, d=True)

    def test_wave_boundary(self):
        self.assertRaises(ValueError, wave, self.x[45:90], 1, 5400, 100)

    def test_flat_no_wave(self):
        self.assertEqual(wave(self.x[44:89], 1, 5400, 100), 0)

    def test_two_weekends(self):
        self.assertEqual(week(1704067200) + 1, week(1704672000))

    def test_groups(self):
        self.assertEqual(
            set(groups({"pattern": 1, "both": 0, "wave": 1})),
            {"all", "pattern", "joint", "wave"},
        )

    def test_leave_best(self):
        rows = [{"week": 1, "net": 1}, {"week": 2, "net": 3}, {"week": 2, "net": 2}]
        self.assertEqual(excluded(rows, "week"), 1)

    def test_one_week(self):
        self.assertEqual(
            cluster([{"week": 1, "net": 1}], np.random.default_rng(1)), (None, None)
        )

    def test_cluster(self):
        self.assertEqual(
            cluster(
                [{"week": i, "net": 1.0} for i in range(9)], np.random.default_rng(3)
            ),
            (1.0, 1.0),
        )

    def test_family(self):
        p = NS(end=3, key="a", setup="L1")
        s = {"a": {"rank": 1, "pattern": 1, "family": "continuation"}}
        self.assertEqual(choose([p], s, 3, "continuation"), [p])
        self.assertEqual(choose([p], s, 3, "rejection"), [])
        self.assertEqual(choose([p], s, 4, "raw"), [])

    def test_bad_filter(self):
        self.assertRaises(ValueError, choose, [], {}, 0, "other")


if __name__ == "__main__":
    main()
