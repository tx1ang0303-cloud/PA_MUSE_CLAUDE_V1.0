"""Paired whole-account arrival simulations. The clock and order are hypothetical."""

import math
from functools import lru_cache
from pathlib import Path

from account import choose
from admit import CheckCapacity
from allocation import quality
from balance_study import StudyTape
from chain_cash import Journal
from chain_check import validate, verify_positions
from chain_inputs import END as OLD_END
from chain_inputs import START as OLD_START
from chain_queue import audit
from chain_study import FloorBudget, cost, load
from compare import export
from entry_sources import END, START
from entry_study import attribution
from entry_verify import evidence
from queue_probe import arrivals
from verify_minute import require, same
from window_account import run
from window_costs import concentration


class Arrivals:
    def __init__(
        self,
        seed,
        plans,
        delay,
        grades=None,
        *,
        gate="defend",
        locks=None,
        final=False,
        forecasts=None,
        projected_cap=False,
    ):
        self.final = final
        self.locks = locks
        self.seed, self.plans, self.delay = seed, plans, delay
        self.grades = grades
        self.gate = gate
        self.events = []
        self.forecasts = forecasts
        self.projected_cap = projected_cap

    def __call__(self, now, block, held, cash, meta, limits, guards, pending):
        order = arrivals(block, self.seed)
        swap = self.delay is not None
        if self.grades is not None and swap and self.gate == "impulse":
            from impulse import bound

            for p in block:
                bound(p, self.grades)
        upgrade = None
        if self.grades is not None and swap:
            if self.gate in ("press", "near"):
                from reach import permissions

                upgrade = permissions(block, self.grades, self.gate)
            else:
                upgrade = {p: self.grades[p.key].allow(self.gate) for p in block}
        if swap:
            self.delay.log.clear()
        final = self.final and swap
        if final:
            from reach import shortlist, unchanged

            before, original, _, _ = choose(
                now,
                order,
                held,
                cash,
                meta,
                "fifo",
                limits,
                input_order=True,
                side_limits=guards,
            )
            order = shortlist(order, before)
        chosen, sizes, swaps, counts = choose(
            now,
            order,
            held,
            cash,
            meta,
            "bounded" if swap else "fifo",
            limits,
            input_order=True,
            side_limits=guards,
            delay=self.delay,
            dual=swap,
            shock=swap,
            upgrade=upgrade,
            single_attempt=final,
            projected_cap=self.projected_cap,
            forecasts=(
                {p: self.forecasts[p] for p in block if p in self.forecasts}
                if self.forecasts is not None
                else None
            ),
        )
        if final:
            unchanged(chosen, sizes, before, original, self.delay.log)
        require(
            len(chosen) + len(held) <= 5 and len(swaps) == counts.get("confirmed", 0)
        )
        # In this sample the next decision is hours later. No other signal can
        # cross the assumed cancellation minute. Recheck even abandoned requests.
        clock = self.locks if self.locks is not None else pending
        for x in chosen:
            item = clock[x.key]
            require((item.hit or x.request.plan.expiry) >= x.request.checked_at)
        if swap:
            require(len(self.delay.log) == counts.get("requests", 0))
            retained = {x.key for x in chosen}
            for r in self.delay.log:
                audit(r, self.plans, clock)
                if upgrade is not None:
                    require(
                        upgrade[self.plans[r["new"]]]
                        and not upgrade[self.plans[r["old"]]]
                    )
                require((r["outcome"] == "uncertain") == (r["old"] in retained))
                self.events.append(
                    dict(
                        seed=self.seed,
                        old_score=quality(self.plans[r["old"]]),
                        new_score=quality(self.plans[r["new"]]),
                        **r,
                    )
                )
        return chosen, sizes, counts


def trial_delay(windows):
    # Reuse only prices. A key can denote different triggers across trials.
    delay = CheckCapacity([], None)
    delay.windows.update(windows)
    return delay


def paired(
    src,
    bank,
    out,
    *,
    timing=None,
    impulse=False,
    follow=False,
    reach=False,
    final=False,
):
    require(not final or reach)
    require(not reach or follow)
    require(not follow or (timing is not None and not impulse))
    periods, pending, events, pools = load(src, bank)
    seq, caps, guards = pools["focus"]
    entries = events["staged"]
    labels = ("focus", "defend", "upgrade")
    if timing is not None:
        from timing_bank import prepared

        choices, timed_events, states = prepared(src, bank, timing, follow=follow)
        labels = ("focus", "five", "hybrid")
    bounds = (START, END) if periods[seq[0].key] == "historic" else (OLD_START, OLD_END)
    if follow:
        from follow import ARRIVALS, ProbeDelay, lock_clock

        labels = ARRIVALS
        if periods[seq[0].key] == "bridge":
            from bridge_sources import END as upper
            from bridge_sources import START as lower

            bounds = (lower, upper)
    if impulse:
        from impulse import ARRIVALS
        from impulse import evidence as pressure

        require(timing is None)
        labels = ARRIVALS
        if periods[seq[0].key] == "bridge":
            from bridge_sources import END as upper
            from bridge_sources import START as lower

            bounds = (lower, upper)
    plans = {p.key: p for p in seq}
    require(
        all(
            b - a >= 900
            for a, b in zip(
                sorted({p.end for p in seq}), sorted({p.end for p in seq})[1:]
            )
        )
    )
    out.mkdir()
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        grades = (
            pressure(src, seq, periods)
            if impulse
            else evidence(src, seq, periods, tape.meta)
            if timing is None
            else None
        )
        if reach:
            from reach import FINAL, QUEUE, bound, grades_for

            trials = FINAL if final else QUEUE
            labels = tuple(trials)
            grades = grades_for(tape, seq, periods)
        windows = {}
        for p in seq:
            a, _ = tape.prices(periods[p.key], p.symbol)
            i, j = a[:, 0].searchsorted([p.end - 900, p.expiry])
            windows[p.key] = a[i:j]
        for policy in labels:
            mode, promotion = trials[policy] if reach else (policy, None)
            delay = trial_delay(windows)
            locks = None
            if follow and mode != "focus":
                delay = ProbeDelay([], None)
                delay.windows.update(windows)
                locks = lock_clock(states["focus"])
            if timing is not None:
                plans, entries, pending = (
                    choices[mode],
                    timed_events[mode],
                    states[mode],
                )
                subset = list(plans.values())
                if reach and policy == "onlyPress":
                    subset = [p for p in subset if bound(p, grades).allow("press")]
            else:
                subset = [
                    p for p in seq if policy == "upgrade" or grades[p.key].allow(policy)
                ]
            ledger = cost(entries, 14)
            rows, requests, fills = [], [], []
            for seed in range(30):
                z = dict(seed=seed)
                for name, handler in [("fifo", None), ("swap", delay)]:
                    test = Arrivals(
                        seed,
                        plans,
                        handler,
                        grades if policy == "upgrade" or promotion else None,
                        gate=promotion or ("impulse" if impulse else "defend"),
                        locks=locks,
                        final=final,
                    )
                    budget, journal = FloorBudget(), Journal(tape, periods, 14)
                    t, d, h, c = run(
                        subset,
                        tape.meta,
                        caps,
                        guards,
                        pending,
                        ledger,
                        shock=True,
                        budget=budget,
                        journal=journal,
                        arrivals_test=test,
                    )
                    money = validate(
                        t, d, h, budget, journal.entries, plans, tape.meta, "floor"
                    )
                    _, _, _, risk = verify_positions(
                        t,
                        entries,
                        tape,
                        periods,
                        14,
                        journal.entries,
                        bounds=bounds,
                    )
                    sums = concentration(t)
                    require(
                        c["peak_slots"] <= 5 and not c.get("pending_across_batches")
                    )
                    for k, v in dict(
                        n=len(t),
                        debit=sums["debit"],
                        net=sums["net"],
                        back=money["back"],
                        breaches=money["breaches"],
                        dd=risk["dd"],
                        slots=c["peak_slots"],
                        risk=money["max_total"],
                    ).items():
                        z[name + "_" + k] = v
                    fills.extend(
                        dict(
                            seed=seed,
                            mode=name,
                            key=r["key"],
                            qty=r["qty"],
                            net=r["net"],
                            first=r["first"],
                            end=r["exit_end"],
                        )
                        for r in t
                    )
                    if name == "fifo":
                        base = t
                    else:
                        requests.extend(test.events)
                        z.update(attribution(base, t))
                        same(z["delta"], z["swap_net"] - z["fifo_net"])
                        for k in ("requests", "confirmed", "uncertain", "missed"):
                            z[k] = c.get(k, 0)
                        require(
                            z["requests"]
                            == z["confirmed"] + z["uncertain"] + z["missed"]
                        )
                        if not z["requests"]:
                            same(z["delta"], 0)
                rows.append(z)
            export(out / (policy + "_paired.csv"), rows)
            export(out / (policy + "_requests.csv"), requests)
            export(out / (policy + "_fills.csv"), fills)
            print(
                policy,
                len(requests),
                sum(r["confirmed"] for r in rows),
                len(set((r["old"], r["new"]) for r in requests)),
                math.fsum(r["delta"] for r in rows) / len(rows),
                flush=True,
            )


if __name__ == "__main__":
    import sys

    source, bank, out, *folders = map(Path, sys.argv[1:])
    require(len(folders) <= 1)
    paired(source, bank, out, timing=folders[0] if folders else None)
