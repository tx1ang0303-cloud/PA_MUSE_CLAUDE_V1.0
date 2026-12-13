"""Supplement to PA68. Ratchet pre-sale stops only on completed, cost-covered closes."""

from dataclasses import replace
from decimal import Decimal as D

from cushion_panel import at
from exits import grid, ratchet
from legs_inputs import rates
from proof66_entry import Combined
from quote68_price import Reserved, observe
from regime_study import replay
from verify_minute import require, same


def near(mark, entry, tick, d, funding, reserve):
    m, e, h, carry, pad = [D(str(x)) for x in (mark, entry, tick, funding, reserve)]
    if (
        type(d) is not int
        or d not in (1, -1)
        or not all(x.is_finite() for x in (m, e, h, carry, pad))
        or min(m, e, h) <= 0
        or pad < 0
    ):
        raise ValueError("bad close")
    x = grid(m - d * h, h, -d)
    stop = D(str(x))
    if stop <= 0:
        return None
    pnl = d * (stop - e) - D(".0019") * e - D(".0024") * stop - max(D(0), carry) - pad
    if pnl <= 0:
        return None
    require(h <= d * (m - stop) < 2 * h)
    return x


class Tight(Combined):
    def __init__(self, p, tick):
        super().__init__(p, tick, "proof66_protect")
        self.tighter = []

    def close(self, t, mark, entry, gross, turnover, funding, reserve, left, tp1, stop):
        current = super().close(
            t, mark, entry, gross, turnover, funding, reserve, left, tp1, stop
        )
        if left != 1 or tp1:
            return current
        improved = near(mark, entry, self.tick, self.side, funding, reserve)
        if improved is None:
            return current
        new = ratchet(self.side, current, improved)
        if new != current:
            self.tighter.append((t, mark, funding, reserve, current, new))
        return new

    def result(self):
        return dict(super().result(), trial="quote68_tick", tighter=self.tighter)


def change(db, tape, p, old):
    q = replace(p, entry=old["entry"])
    a, f = tape.prices("range", p.symbol)
    receipt = observe(
        p,
        float(tape.meta[p.symbol]["tickSz"]),
        q.entry,
        "paid_guard",
        at(a, p.end, p.expiry),
        owner="system",
    )
    require(receipt.hit == old["entry_time"])
    r = replay(
        q,
        db.table[p.key],
        tape.meta,
        set(),
        a,
        rates(f, p.end),
        rule="reserve",
        overlay="staged",
        not_before=receipt.armed,
        wait_minutes=15,
        take_bounce=True,
        trial="quote68_tick",
        entry_test="proof66_post",
    )
    require(
        r
        and r["entry_time"] == old["entry_time"]
        and r["exit_end"] <= old["exit_end"]
        and r["initial_stop"] == p.stop
        and not r["missing"]
    )
    same(r["entry"], old["entry"])
    for t, mark, carry, reserve, initial, after in r["tighter"]:
        i = a[:, 0].searchsorted(t - 60)
        require(
            a[i, 0] == t - 60
            and old["entry_time"] < t < r["exit_end"]
            and p.side * (after - initial) > 0
            and p.side * (initial - p.stop) >= 0
        )
        same(a[i, 4], mark)
        space = (
            p.side * (after - r["entry"])
            - 0.0019 * r["entry"]
            - 0.0024 * after
            - max(0.0, carry)
            - reserve
        )
        require(space >= -1e-10)
        h = float(tape.meta[p.symbol]["tickSz"])
        require(0.999999 < p.side * (mark - after) / h < 2.000001)
    return r


def guarded(db, book, which, tag, out):
    if which not in ("original", "improved"):
        raise ValueError("guard")
    base = book.bank["halves"]
    revised = {}
    for k, e in base.items():
        p = db.plans[k]
        r = change(db, book.tape, p, e)
        for t, c, fee, reserve, before, after in r["tighter"]:
            out["edits"].append(
                dict(
                    **tag,
                    path=which,
                    key=k,
                    symbol=p.symbol,
                    d=p.side,
                    stamp=t,
                    entry=e["entry"],
                    mark=c,
                    funding=fee,
                    reserve=reserve,
                    before=before,
                    after=after,
                    end=r["exit_end"],
                    exit=r["final_px"],
                    reason=r["reason"],
                )
            )
        revised[k] = r
    return Reserved(book.tape, {"halves": revised}, db.plans)
