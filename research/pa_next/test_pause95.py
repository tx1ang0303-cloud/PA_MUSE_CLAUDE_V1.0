import unittest
from dataclasses import replace

import numpy as np

from pause95_audit import confirm, first_touch
from pause95_review import major
from pause95_signal import check, inside, points, select, setup, shape
from pause95_stock import include, unpack


class PauseTests(unittest.TestCase):
    def test_exploratory_partition(self):
        ii = replace(self.plan(), m="stock", source="flip_ii")
        ioi = replace(ii, source="flip_ioi")
        self.assertTrue(include(ii, "layer"))
        self.assertFalse(include(ioi, "layer"))
        self.assertTrue(include(ioi, "extra"))
        self.assertFalse(include(ii, "stock20"))
        self.assertFalse(include(replace(ii, m="crypto"), "extra"))
        self.assertTrue(include(replace(ii, source="parent"), "bank"))

    def test_round_trip(self):
        from edge93_signal import Entry

        plan = Entry(**vars(self.plan()), method="bank", initial=57600, listed=57600)
        z = {k: str(v) for k, v in vars(plan).items()}
        self.assertEqual(plan, unpack(z))
        z["flag"] = "no"
        with self.assertRaises(ValueError):
            unpack(z)

    def setUp(self):
        self.x = np.array(
            [
                [0, 100, 111, 99, 103],
                [1, 103, 108, 97, 102],
                [2, 102, 106, 98, 101],
                [3, 101, 105, 99, 104],
            ],
            dtype=float,
        )
        self.x[:, 0] *= 14400
        self.ok = np.ones(4, dtype=bool)
        self.spec = {"tickSz": "0.1", "market": "crypto"}
        self.info = (0.18, 2, 3, 16)

    def plan(self):
        return setup("ETH", self.spec, self.x, 3, "ii", self.info)

    def test_spec(self):
        check()
        self.assertTrue(major("side", "second", "stress"))
        self.assertFalse(major("joint", "full", "delay"))

    def test_inside(self):
        self.assertEqual(
            [True, False, True, False],
            inside(np.array([7, 7, 7, 6, 7]), np.array([2, 3, 3, 3, 2])).tolist(),
        )

    def test_ii(self):
        self.assertEqual([(3, "ii")], list(points(self.x, self.ok)))
        self.assertEqual("ii", shape(self.x, self.ok, 3, "ii", 1))
        self.assertIsNone(shape(self.x, self.ok, 3, "ii", -1))
        p = self.plan()
        self.assertEqual((105.1, 97.9, 57600), (p.entry, p.stop, p.t))

    def test_ioi(self):
        self.x[1, 2:4] = 105, 101
        self.assertEqual([(3, "ioi")], list(points(self.x, self.ok)))
        self.x[2, 2] = 105
        self.assertFalse(list(points(self.x, self.ok)))

    def test_symmetric(self):
        self.x[:, 1:5] = 200 - self.x[:, [1, 3, 2, 4]]
        self.assertEqual([(3, "ii")], list(points(self.x, self.ok)))
        self.assertEqual("ii", shape(self.x, self.ok, 3, "ii", -1))
        p = self.plan()
        self.assertEqual((94.9, 102.1, -1), (p.entry, p.stop, p.side))

    def test_turn(self):
        x = np.vstack((np.tile([0, 100, 103, 99, 102], (18, 1)), self.x))
        ok = np.ones(len(x), dtype=bool)
        self.assertEqual("flip_ii", shape(x, ok, 21, "ii", -1))
        x[-5, 3] = 97
        self.assertIsNone(shape(x, ok, 21, "ii", -1))

    def test_missing_end(self):
        for k in range(4):
            ok = self.ok.copy()
            ok[k] = False
            self.assertFalse(list(points(self.x, ok)))

    def test_no_future_read(self):
        a = np.vstack((self.x, [57600, 105, 140, 50, 127]))
        self.assertEqual("ii", shape(a, self.ok, 3, "ii", 1))
        self.assertEqual(self.plan(), setup("ETH", self.spec, a, 3, "ii", self.info))

    def test_preserve_original(self):
        p = self.plan()
        old = replace(p, source="break", score=0.01)
        self.assertEqual([old], select([old], [p], "ii"))
        self.assertEqual([], select([], [p], "turn"))
        self.assertEqual([p], select([old], [p], "alone"))

    def test_first_cross(self):
        z = {
            "t": "900",
            "start": "1800",
            "mode": "base",
            "side": "1",
            "entry": "100",
            "stop": "90",
            "fill": "100",
        }
        data = np.array([[900, 96, 99, 95, 98, 1], [1800, 99, 101, 98, 100, 1]])
        first_touch(z, data)
        data[0, 2] = 100
        with self.assertRaises(ValueError):
            first_touch(z, data)

    def test_audit_rejects_lookahead(self):
        x = np.repeat(self.x, 16, axis=0)
        x[:, 0] = 900 * np.arange(64)
        a = np.column_stack((x, np.ones(64)))
        p = self.plan()
        z = {k: str(v) for k, v in vars(p).items()} | {
            "mode": "base",
            "initial": str(p.t),
        }
        confirm(z, a, 0.1, {"ETH": self.info})
        z["stop"] = "98.9"
        with self.assertRaises(ValueError):
            confirm(z, a, 0.1, {"ETH": self.info})
