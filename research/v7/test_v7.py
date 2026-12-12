import tempfile
import unittest
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

from policy import Account, Candidate, Exposure, Limits, admit, classify, exit_scope
from protection import ProtectionBook, Snapshot, Stop


class ManualTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "paper.db"
        self.book = ProtectionBook(self.path)
        self.addCleanup(lambda: self.book.close())
        self.entry = Snapshot("paper", "SOXS", "long", "position-1", 1, "manual",
                              "10", "99", "100", "0.1", "98", complete=True)

    def sample(self, sequence, **changes):
        return self.book.observe(replace(self.entry, sequence=sequence, **changes))

    def initial_stop(self):
        placed = self.sample(1)
        self.assertEqual(placed.action, "PLAN_PLACE_SL")
        return Stop("guard", placed.ref, placed.price, placed.units, verified=True)

    def test_loss_does_not_follow_new_reference(self):
        stop = self.initial_stop()
        result = self.sample(2, initial="89.5", mark="98.4", stops=(stop,))
        self.assertEqual((result.action, result.price), ("HOLD", "98"))

    def test_profit_ratchet_long_and_short(self):
        for side, initial, quotes, expected in (
            ("long", "98", ("99", "101", "104", "103"), ("98", "100.5", "102", "102")),
            ("short", "102", ("101", "99", "96", "97"), ("102", "99.5", "98", "98")),
        ):
            stops = ()
            for sequence, quote in enumerate(quotes, 1):
                result = self.sample(sequence, side=side, initial=initial, mark=quote, stops=stops)
                self.assertEqual(Decimal(result.price), Decimal(expected[sequence-1]))
                self.assertIn(result.action, ("PLAN_PLACE_SL", "PLAN_AMEND_SL", "HOLD"))
                if result.action.startswith("PLAN_"):
                    stops = (Stop("guard", result.ref, result.price, result.units, verified=True),)
            self.assertEqual(result.action, "HOLD")

    def test_costs_and_tick(self):
        stop = self.initial_stop()
        self.assertEqual(self.sample(2, mark="100.1", breakeven="100.2", stops=(stop,)).action, "HOLD")
        self.assertEqual(self.sample(3, mark="100.25", breakeven="100.2", stops=(stop,)).action, "HOLD")
        self.assertEqual(self.sample(4, mark="101.1", breakeven="100.2", stops=(stop,)).price, "100.7")

    def test_no_double_after_restart(self):
        stop = self.initial_stop()
        self.book.close()
        self.book = ProtectionBook(self.path)
        self.assertEqual(self.sample(2, mark="106").reason, "awaiting_readback")
        proposal = self.sample(3, mark="105", stops=(stop,))
        self.assertEqual(Decimal(proposal.price), Decimal("103"))
        self.assertEqual(self.sample(4, mark="105", stops=(stop,)).reason, "awaiting_readback")
        self.assertEqual(self.sample(5, mark="99", stops=(stop,)).action, "REVIEW")

    def test_replayed_event_and_missing_stop(self):
        stop = self.initial_stop()
        self.assertEqual(self.sample(1).action, "IGNORE")
        self.assertEqual(self.sample(2, stops=(stop,)).action, "HOLD")
        self.assertEqual(self.sample(3).reason, "missing_expected_order")

    def test_ownership_is_mandatory(self):
        for sequence, owner in enumerate(("mixed", "unknown", "system"), 1):
            self.assertIn(self.sample(sequence, owner=owner).action, ("REVIEW", "SKIP"))
        stop = self.sample(4)
        self.assertEqual(stop.action, "PLAN_PLACE_SL")
        self.assertEqual(self.sample(5, owner="system").action, "REVIEW")

    def test_order_binding(self):
        stop = self.initial_stop()
        for sequence, orders in enumerate(((replace(stop, ref="unknown"),), (stop, stop),
                                            (replace(stop, verified=False),)), 2):
            self.assertEqual(self.sample(sequence, stops=orders).action, "REVIEW")

    def test_user_orders_are_never_changed(self):
        user = Stop("user", "user-ref", "98.5", "10", verified=True)
        self.assertEqual(self.sample(1, stops=(user,)).action, "HOLD")
        self.assertEqual(self.sample(2, mark="104", stops=(user,)).action, "REVIEW")
        self.assertEqual(self.sample(3, stops=(replace(user, units="3"),)).action, "REVIEW")
        self.assertEqual(self.sample(4).action, "REVIEW")

    def test_position_size_change(self):
        stop = self.initial_stop()
        grown = self.sample(2, units="20", stops=(stop,))
        self.assertEqual((grown.action, grown.price, grown.units, grown.alert),
                         ("PLAN_AMEND_SL", "98", "20", "above_initial_budget"))
        smaller = self.sample(3, units="4", stops=(replace(stop, units="20"),))
        self.assertEqual((smaller.price, smaller.units), ("98", "4"))

    def test_lifecycle_reuse(self):
        self.initial_stop()
        self.assertEqual(self.sample(2, units="0").action, "REVIEW")
        self.assertEqual(self.sample(3, lifecycle="position-2").action, "REVIEW")
        self.assertEqual(self.sample(4, units="0", flat_reconciled=True).action, "CLOSED")
        self.assertEqual(self.sample(5).action, "IGNORE")
        self.assertEqual(self.sample(6, lifecycle="position-2", initial="97").price, "97")

    def test_incomplete_or_unplaceable(self):
        self.assertEqual(self.sample(1, complete=False).action, "REVIEW")
        self.assertEqual(self.sample(2, mark="NaN").action, "REVIEW")
        self.assertEqual(self.sample(3, initial="").action, "REVIEW")
        self.assertEqual(self.sample(4, mark="97").action, "REVIEW")


class PermissionTest(unittest.TestCase):
    def test_order_evidence(self):
        self.assertEqual(classify(["fill"], ["fill"], [], complete=True), "system")
        self.assertEqual(classify(["manual"], [], ["manual"], complete=True), "manual")
        self.assertEqual(classify(["one", "two"], ["one"], ["two"], complete=True), "mixed")
        self.assertEqual(classify(["one"], ["one"], ["one"], complete=True), "unknown")
        self.assertEqual(classify(["one"], ["one"], [], complete=False), "unknown")
        self.assertEqual(classify(["one"], ["one"], [], complete=True, previous="manual"), "unknown")
        self.assertEqual(classify(["CLI"], [], [], complete=True), "unknown")
        self.assertEqual(classify([], [], [], complete=True), "unknown")

    def test_manual_never_receives_take_profit(self):
        evidence = dict(verified=True, closes_only=True, target_owned=True)
        self.assertTrue(exit_scope("manual", "PLAN_AMEND_SL", **evidence))
        self.assertTrue(exit_scope("system", "PLAN_TP", **evidence))
        for action in ("PLAN_TP", "PLAN_EXIT", "ENTRY", "CANCEL", "ADD"):
            self.assertFalse(exit_scope("manual", action, **evidence))
        for role in ("mixed", "unknown"):
            self.assertFalse(exit_scope(role, "PLAN_PLACE_SL", **evidence))
        for flag in evidence:
            self.assertFalse(exit_scope("manual", "PLAN_AMEND_SL", **{**evidence, flag: False}))


class PortfolioTest(unittest.TestCase):
    def setUp(self):
        self.account = Account("1000", "1000", "1000", (), True, False)
        self.signal = Candidate("ETH", "crypto", True, False)
        self.manual = Exposure("SOXS", "6", "manual", "open", True)

    def test_policy_is_not_permission(self):
        self.assertEqual(admit(self.account, self.signal).ceiling, Decimal("3"))
        for key in ({"reconciled": False}, {"stopped": True}, {"equity": "NaN"}, {"day_peak": "950"}):
            self.assertEqual(admit(replace(self.account, **key), self.signal).ceiling, 0)
        self.assertEqual(admit(self.account, replace(self.signal, cooldown=True)).ceiling, 0)
        self.assertEqual(admit(self.account, replace(self.signal, market="stock")).ceiling, 0)

    def test_global_slots_and_reservations(self):
        pending = Exposure("BTC", "8", "system", "pending", True)
        account = replace(self.account, exposures=(self.manual, pending))
        self.assertEqual(admit(account, self.signal).ceiling, Decimal("1"))
        self.assertEqual(admit(account, self.signal, Limits(slots=2)).reason, "slots_full")

    def test_group_and_unknown_state(self):
        signal = Candidate("SOXL", "stock", True, False)
        account = replace(self.account, exposures=(self.manual,))
        self.assertEqual(admit(account, signal, Limits(allow_stocks=True)).reason, "occupied_group")
        for changes in ({"risk": "NaN"}, {"risk": "-5"}, {"risk": "0"}, {"owner": "unknown"},
                        {"verified": False}, {"status": "cancel_requested"}):
            account = replace(self.account, exposures=(replace(self.manual, **changes),))
            self.assertEqual(admit(account, self.signal).ceiling, 0)

    def test_drawdown_and_peak_floor(self):
        for current, peak, ceiling in (("980", "1000", "0"), ("981", "1000", "1"),
                                        ("1005", "1010", "0"), ("1011", "1020", "1")):
            account = replace(self.account, equity=current, day_peak=peak)
            self.assertEqual(admit(account, self.signal).ceiling, Decimal(ceiling))

    def test_malformed_limits(self):
        for limits in (Limits(slots=0), Limits(unit="NaN"), Limits(day_loss="0"), Limits(retention="1.2")):
            self.assertEqual(admit(self.account, self.signal, limits).ceiling, 0)


if __name__ == "__main__":
    unittest.main()

