"""Simulate full-size marketable equity legs at the available displayed depth, offline."""

import json
from collections import defaultdict

from depth_extract import DELAYS, trigger, verify_prints
from depth_pricing import sweep, validate
from depth_verify import average
from lock_sample import legs
from verify_minute import require, same


def quotes(
    depth,
    seq,
    table,
    meta,
    events,
    *,
    rules=("staged", "instant", "reject"),
    timing=None,
    rollover=False,
):
    rows = json.loads(depth.read_text())
    shots = {}
    by_order = defaultdict(list)
    for rec in rows:
        r = rec["row"]
        k = r["key"]
        s = r["symbol"]
        require(s == table[k]["symbol"] and table[k]["market"] == "stock")
        if timing is not None:
            same(r["signal_trigger"], timing[r["rule"]][k].entry)
        else:
            require("signal_trigger" not in r)
        verify_prints(r, rec["ticks"], float(meta[s]["ctVal"]))
        at = trigger(r, rec["ticks"], table[k])
        pullback = (
            "return" in rules
            and r["rule"] in ("return", "early")
            and r["leg"] == "entry"
        )
        require(bool(r.get("through")) == pullback)
        if pullback:
            from decimal import Decimal

            require(
                (Decimal(table[k]["entry"]) - Decimal(r["through"]))
                * int(table[k]["side"])
                == Decimal(str(meta[s]["tickSz"]))
            )
        require(at == rec["trigger"] and at // 60000 * 60 == int(r["time"]))
        key = (k, r["rule"], r["leg"])
        require(key not in shots)
        shots[key] = {}
        by_order[key[:2]].append((r["leg"], int(r["time"]), float(r["px"]), r["kind"]))
        for lag, shot in zip(DELAYS, rec["shots"], strict=True):
            validate(shot)
            require(
                shot["at"] == at + lag
                and shot["symbol"] == s
                and (
                    shot["at"] // 60000 == at // 60000
                    or (rollover and r["leg"] in ("entry", "exit"))
                    or (r["leg"] == "entry" and r.get("through"))
                )
            )
            shots[key][lag] = shot
    expected = {
        (p.key, rule)
        for p in seq
        if p.market == "stock"
        for rule in rules
        if p.key in events[rule]
    }
    require(by_order.keys() == expected)
    for (k, rule), order in by_order.items():
        require(order == list(legs(events[rule][k])))
        for lag in DELAYS:
            stamps = [shots[k, rule, leg][lag]["at"] for leg, _, _, _ in order]
            require(stamps == sorted(set(stamps)))
    return shots


def price(shot, d, q, limit=None):
    a = sweep(shot, d, q, limit)
    check = average(shot, d, q, limit)
    if a is None:
        require(check is None)
    else:
        same(a, check)
    return a


class Execution:
    def __init__(
        self,
        shots,
        rule,
        bp,
        lag,
        *,
        rules=("staged", "instant", "reject"),
        rollover=False,
    ):
        self.rollover = rollover
        if (
            type(lag) is not int
            or type(bp) is not int
            or lag not in DELAYS
            or bp not in (7, 14, 19)
            or rule not in rules
        ):
            raise ValueError("invalid sensitivity")
        self.shots = shots
        self.rule = rule
        self.bp = bp
        self.lag = lag
        self.log = []

    def __call__(self, p, e, q):
        require(
            p.market == "stock"
            and e["key"] == p.key
            and q > 0
            and not (e["first"] and e["trim"])
        )
        left = q
        updated = dict(e)
        for leg, t, px, kind in legs(e):
            opening = leg == "entry"
            shot = self.shots[p.key, self.rule, leg][self.lag]
            validate(shot)
            require(
                shot["symbol"] == p.symbol
                and (
                    shot["at"] // 60000 * 60 == t
                    or self.rollover
                    and leg in ("entry", "exit")
                    or opening
                    and self.rule in ("return", "early")
                )
                and (shot["at"] - self.lag) // 60000 * 60 == t
            )
            qty = q / 2 if leg in ("first", "trim") else left
            d = p.side if opening else -p.side
            offer = price(shot, d, qty, px if opening else None)
            age = shot["at"] - shot["last"]
            require(age > 0)
            status = "fill"
            if opening and shot["at"] // 60000 * 60 != t:
                status = "cross_minute"
            elif age > 1000:
                status = "stale"
            elif opening and shot["at"] >= p.expiry * 1000:
                status = "late"
            elif offer is None:
                status = "insufficient"
            self.log.append(
                dict(
                    key=p.key,
                    leg=leg,
                    time=shot["at"],
                    age=age,
                    planned=px,
                    qty=qty,
                    vwap=offer,
                    status=status,
                )
            )
            if status != "fill":
                # Never remove a losing exit because a book is incomplete.
                if not opening:
                    raise ValueError("unverified exit " + p.key)
                return None
            if opening:
                require(p.side * (offer - px) <= px * 1e-12)
            else:
                if leg == "exit" and shot["at"] // 60000 * 60 != t:
                    require(
                        self.rollover
                        and shot["at"] // 60000 * 60 == t + 60
                        and e["exit_end"] == t + 60
                    )
                    updated["exit_end"] = t + 120
                left -= qty
            updated[
                {
                    "entry": "entry",
                    "first": "half",
                    "trim": "trim_px",
                    "exit": "final_px",
                }[leg]
            ] = offer
        require(left == 0)
        a = updated["entry"]
        b = updated["final_px"]
        if e["first"]:
            b = (b + updated["half"]) / 2
        if e["trim"]:
            b = (b + updated["trim_px"]) / 2
        gross = p.side * (b - a) / e["unit"]
        cost = (a + b) * 0.0007 / e["unit"]
        before = gross - e["carry_r"]
        # Guard / target timings remain referenced to the worst allowed entry.
        # Do not present reference-path excursion fields as realized market P&L.
        updated.update(
            gross_r=gross,
            cost_r=cost,
            net_r=before - cost * self.bp / 7,
            stress_r=before - 2 * cost,
        )
        return updated
