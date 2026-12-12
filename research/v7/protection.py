"""Offline, single-purpose manual stop planner. No exchange or network adapter."""

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR


@dataclass(frozen=True)
class Stop:
    owner: str
    ref: str
    price: str
    units: str
    verified: bool = False


@dataclass(frozen=True)
class Snapshot:
    account: str
    symbol: str
    side: str
    lifecycle: str
    sequence: int
    owner: str
    units: str
    mark: str
    breakeven: str
    tick: str
    initial: str = ""
    stops: tuple[Stop, ...] = ()
    complete: bool = False
    flat_reconciled: bool = False


@dataclass(frozen=True)
class Decision:
    action: str
    reason: str
    price: str = ""
    units: str = ""
    ref: str = ""
    alert: str = ""


def positive(value):
    if not isinstance(value, str):
        raise ValueError("use decimal strings")
    number = Decimal(value)
    if not number.is_finite() or number <= 0:
        raise ValueError("expected a positive finite number")
    return number


class ProtectionBook:
    def __init__(self, filename, retain="0.50"):
        self.retain = positive(retain)
        if self.retain >= 1:
            raise ValueError("retain must be between zero and one")
        self.db = sqlite3.connect(filename, isolation_level=None)
        self.db.execute("CREATE TABLE IF NOT EXISTS guard (slot TEXT PRIMARY KEY, state TEXT NOT NULL)")

    def close(self):
        self.db.close()

    def observe(self, snapshot):
        identity = (snapshot.account, snapshot.symbol, snapshot.lifecycle)
        if (snapshot.side not in ("long", "short") or type(snapshot.sequence) is not int
                or snapshot.sequence < 0 or any(not isinstance(part, str) or not part.strip() for part in identity)):
            return Decision("REVIEW", "invalid_identity")
        slot = json.dumps([snapshot.account, snapshot.symbol, snapshot.side])
        self.db.execute("BEGIN IMMEDIATE")
        try:
            row = self.db.execute("SELECT state FROM guard WHERE slot=?", (slot,)).fetchone()
            state = json.loads(row[0]) if row else {"sequence": -1, "retired": []}
            if snapshot.sequence <= state["sequence"]:
                decision = Decision("IGNORE", "old_snapshot")
            else:
                state["sequence"] = snapshot.sequence
                updated = dict(state)
                try:
                    decision = self._plan(snapshot, updated, slot)
                    state = updated
                except (ArithmeticError, ValueError, TypeError):
                    decision = Decision("REVIEW", "invalid_numbers")
                self.db.execute("INSERT OR REPLACE INTO guard VALUES (?, ?)", (slot, json.dumps(state)))
            self.db.commit()
            return decision
        except Exception:
            self.db.rollback()
            raise

    def _plan(self, snapshot, state, slot):
        if snapshot.complete is not True:
            return Decision("REVIEW", "incomplete_snapshot")
        if snapshot.lifecycle in state["retired"]:
            return Decision("IGNORE", "retired_lifecycle")
        if state.get("life", snapshot.lifecycle) != snapshot.lifecycle:
            return Decision("REVIEW", "previous_lifecycle_unresolved")
        if snapshot.owner != "manual":
            if snapshot.owner == "system" and "life" not in state:
                return Decision("SKIP", "system_position")
            return Decision("REVIEW", "unknown_or_changed_owner")
        if not isinstance(snapshot.units, str) or not isinstance(snapshot.stops, tuple):
            return Decision("REVIEW", "invalid_snapshot")
        if Decimal(snapshot.units) == 0:
            if snapshot.flat_reconciled is not True or snapshot.stops:
                return Decision("REVIEW", "flat_without_terminal_evidence")
            retired = state["retired"] + [snapshot.lifecycle]
            state.clear()
            state.update(sequence=snapshot.sequence, retired=retired)
            return Decision("CLOSED", "verified_flat")
        state["life"] = snapshot.lifecycle
        sign = 1 if snapshot.side == "long" else -1
        rounding = ROUND_CEILING if sign == 1 else ROUND_FLOOR
        units, mark, basis, tick = map(positive, (snapshot.units, snapshot.mark, snapshot.breakeven, snapshot.tick))
        if len(snapshot.stops) > 1:
            return Decision("REVIEW", "multiple_stops")
        observed = snapshot.stops[0] if snapshot.stops else None
        if snapshot.stops:
            if (not isinstance(observed, Stop) or not isinstance(observed.ref, str) or not observed.ref.strip()
                    or observed.verified is not True or observed.owner not in ("user", "guard")):
                return Decision("REVIEW", "unverified_order")
            current, covered = positive(observed.price), positive(observed.units)
            if current % tick != 0:
                return Decision("REVIEW", "invalid_order_tick")
            if observed.owner == "guard" and observed.ref != state.get("ref"):
                return Decision("REVIEW", "unrecognized_guard")
            if observed.owner == "user" and state.get("ref"):
                return Decision("REVIEW", "order_ownership_changed")
            if observed.owner == "user" and covered != units:
                return Decision("REVIEW", "user_coverage_mismatch")
            if state.get("user_ref", observed.ref) != observed.ref:
                return Decision("REVIEW", "user_order_changed")
            if observed.owner == "user":
                state["user_ref"] = observed.ref
        elif state.get("user_ref"):
            return Decision("REVIEW", "user_order_missing")
        if "initial" not in state:
            if not snapshot.initial and not observed:
                return Decision("REVIEW", "missing_initial_stop")
            anchor = positive(snapshot.initial) if snapshot.initial else current
            if anchor % tick != 0:
                return Decision("REVIEW", "invalid_initial_tick")
            state["initial"] = str(anchor)
            state["risk"] = str(units * max(Decimal(0), sign * (basis - anchor)))
        floor = positive(state["initial"])
        if observed and sign * (current - floor) > 0:
            floor = current
        if "target" in state:
            previous = positive(state["target"])
            if sign * (previous - floor) > 0:
                floor = previous
        if sign * (mark - basis) > 0:
            candidate = basis + self.retain * (mark - basis)
            candidate = (candidate / tick).to_integral_value(rounding=rounding) * tick
            if sign * (candidate - floor) > 0 and sign * (mark - candidate) >= tick:
                floor = candidate
        state["target"] = str(floor)
        exposure = units * max(Decimal(0), sign * (basis - floor))
        warning = "above_initial_budget" if exposure > Decimal(state["risk"]) else ""
        if floor % tick != 0 or sign * (mark - floor) < tick:
            return Decision("REVIEW", "target_crossed_or_invalid", str(floor), alert=warning)
        if observed and observed.owner == "user":
            if sign * (current - floor) < 0:
                return Decision("REVIEW", "user_stop_weaker_no_takeover", str(floor), alert=warning)
            return Decision("HOLD", "user_covered", str(current), alert=warning)
        if "pending" in state:
            request = state["pending"]
            if (not observed or sign * (current - Decimal(request["price"])) < 0
                    or covered != Decimal(request["units"])):
                return Decision("REVIEW", "awaiting_readback", str(floor), alert=warning)
            del state["pending"]
        if observed:
            if current == floor and covered == units:
                return Decision("HOLD", "confirmed", str(current), alert=warning)
            action = "PLAN_AMEND_SL"
        elif "ref" in state:
            return Decision("REVIEW", "missing_expected_order", str(floor), alert=warning)
        else:
            ref = hashlib.sha256((slot + ":" + snapshot.lifecycle).encode()).hexdigest()[:24]
            state["ref"] = "v7" + ref
            action = "PLAN_PLACE_SL"
        state["pending"] = {"price": str(floor), "units": str(units)}
        return Decision(action, "stop_only", str(floor), str(units), state["ref"], warning)

