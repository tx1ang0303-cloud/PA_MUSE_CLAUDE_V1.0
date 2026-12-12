"""Weekly rolling direction and exit attribution. No position or order API."""

from collections import defaultdict
from functools import lru_cache

import numpy as np

from channel import DAY, WEEK, monday
from compare import loadcsv
from floor_probe import readplan
from stage_rank import FEATURES, Record, train
from stage_study import vector
from verify_minute import require

DESIGNS = {
    "base": ("swing", False),
    "mirror": ("swing", True),
    "aligned": ("reserve", False),
    "shared": ("reserve", True),
}
METHODS = (*DESIGNS, "supported", "inside")
INDEX = [FEATURES.index(k) for k in ("width", "turnover")]


def mask(x, hide):
    return tuple(
        0.0 if k in ("side", "interaction") and hide else v
        for k, v in zip(FEATURES, x, strict=True)
    )


def bounds(records, week, market, kind):
    sub = [
        r
        for r in records
        if r.market == market
        and not r.reserved
        and not r.missing
        and week - 52 * WEEK <= r.signal < week - 4 * DAY
        and r.signal < r.settled < week
        and r.features[1] == kind
    ]
    if len(sub) < 60 or len({monday(r.signal) for r in sub}) < 8:
        return None
    return np.quantile(
        np.array([r.features for r in sub])[:, INDEX], [0.05, 0.95], axis=0
    )


def grade(src):
    rows = loadcsv(src / "universe.csv")
    by = {r["key"]: r for r in rows}
    require(len(by) == len(rows))
    bank = defaultdict(list)
    for name in ("swing", "reserve"):
        for e in loadcsv(src / (name + ".csv")):
            r = by[e["key"]]
            require(
                r["reserved"] == "0"
                and r["cohort"] == "prior"
                and e["signal"] == r["end"]
                and e["market"] == r["market"]
                and int(e["exit_end"]) > int(e["signal"])
            )
            for hide in (True, False):
                bank[name, hide].append(
                    Record(
                        e["key"],
                        e["market"],
                        int(e["signal"]),
                        int(e["exit_end"]),
                        False,
                        mask(vector(r), hide),
                        float(e["stress_r"]),
                        int(e["missing"]),
                    )
                )
    require(
        [i.key for i in bank["swing", False]] == [i.key for i in bank["reserve", False]]
    )

    @lru_cache(None)
    def fit(w, m, id):
        return train(
            bank[DESIGNS[id]], w, m, "swing" if DESIGNS[id][0] == "swing" else "staged"
        )

    @lru_cache(None)
    def region(w, m, kind):
        return bounds(bank["swing", False], w, m, kind)

    result = []
    for r in rows:
        if r["evaluate"] != "1":
            continue
        p = readplan(r)
        w = monday(p.end)
        x = vector(r)
        require(
            x[0] == p.side
            and x[1] == (1 if r["family"] == "follow" else -1)
            and x[2] == x[0] * x[1]
        )
        box = region(w, p.market, x[1])
        point = np.asarray(x)[INDEX]
        ok = box is not None and bool(np.all((point >= box[0]) & (point <= box[1])))
        rec = dict(key=p.key, asof=w, support=int(ok))
        for id, (name, hide) in DESIGNS.items():
            model = fit(w, p.market, id)
            avg, se, order = (
                model.predict(p, mask(x, hide)) if model else (None, None, None)
            )
            rec[id] = order.grade if order else 0
            rec[id + "_avg"] = avg
            rec[id + "_se"] = se
            if not hide:
                rec[name + "_size"] = model.size if model else 0
                rec[name + "_last"] = model.last_settlement if model else None
        rec["supported"] = rec["base"] if ok else 0
        rec["inside"] = rec["shared"] if ok else 0
        rec["any"] = int(any(rec[m] for m in METHODS))
        if r["cohort"] != "G" and rec["base"] != int(r["prior_grade"]):
            raise ValueError("reference grade mismatch " + p.key)
        result.append(rec)
    return result
