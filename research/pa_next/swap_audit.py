"""Counterfactual comparison only. Never read payoffs to generate orders."""

from evidence import BINS


def collapse(changes):
    roots = {}
    seen = set()
    for c in changes:
        old, new = c["old"], c["new"]
        if (
            old == new
            or new in seen
            or (old in seen and old not in roots)
            or c["weak"] >= c["strong"]
        ):
            raise ValueError("non-improving or conflicting swap")
        seen.update((old, new))
        previous = roots.pop(old, None)
        if previous:
            if previous["signal"] != c["signal"] or previous["strong"] != c["weak"]:
                raise ValueError("inconsistent chain")
            roots[new] = dict(
                c,
                old=previous["old"],
                weak=previous["weak"],
                links=previous["links"] + 1,
            )
        else:
            roots[new] = dict(c, links=1)
    return sorted(roots.values(), key=lambda c: (c["signal"], c["old"]))


def compare_pairs(changes, decisions, payoff):
    # Compare final vs initial intent without counting an intermediate order twice.
    selected = {d["key"] for d in decisions}
    rows = []
    for c in collapse(changes):
        if c["new"] not in selected or c["old"] in selected:
            raise AssertionError("allocation mismatch")
        r = dict(c)
        for side in ("old", "new"):
            e = payoff(c[side], "guard")
            if e and (e["signal"] != c["signal"] or e["key"] != c[side]):
                raise ValueError("mispaired")
            r[side + "_fill"] = int(e is not None)
            for k in ("net_r", "stress_r"):
                r[side + "_" + k] = e[k] if e else 0.0
        r["delta"] = r["new_net_r"] - r["old_net_r"]
        r["stress_delta"] = r["new_stress_r"] - r["old_stress_r"]
        rows.append(r)

    def summary(a):
        return dict(
            n=len(a),
            better=sum(r["delta"] > 1e-10 for r in a),
            worse=sum(r["delta"] < -1e-10 for r in a),
            ties=sum(abs(r["delta"]) <= 1e-10 for r in a),
            **{
                k: sum(r[k] for r in a)
                for k in (
                    "old_fill",
                    "new_fill",
                    "old_net_r",
                    "new_net_r",
                    "old_stress_r",
                    "new_stress_r",
                    "delta",
                    "stress_delta",
                )
            },
        )

    result = {"total": summary(rows)}
    for i, (left, right) in enumerate(zip(BINS, BINS[1:])):
        result["block" + str(i + 1)] = summary(
            [r for r in rows if left <= r["signal"] < right]
        )
    return result, rows
