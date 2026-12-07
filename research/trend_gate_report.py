"""Read-only aggregate of macro gate observations. Counts evaluations, not fills."""
import json
import math
from collections import Counter, defaultdict

from .range_mtf_pool import POOL

OUTCOMES = frozenset(("trade", "wait", "reject", "error"))
ROUTES = frozenset(("stocks", "crypto4h", "crypto", "crypto15", "stocks1h", "stocks15"))


def summarize(lines, since, now):
    """Summarize only the requested rolling interval. Unknown data stays unknown."""
    totals, groups = Counter(), defaultdict(Counter)
    for line in lines:
        try:
            row = json.loads(line) if isinstance(line, str) else line
            epoch = row.get("epoch")
            inst, route = row.get("inst"), row.get("system")
            outcome = row.get("outcome")
            if not (type(epoch) in (int, float) and math.isfinite(epoch) and since <= epoch <= now
                    and inst in POOL and route in ROUTES and outcome in OUTCOMES):
                continue
        except (AttributeError, TypeError, ValueError):
            continue
        counts = Counter(evaluations=1)
        counts["outcome_" + outcome] += 1
        context = row.get("macro_context")
        if not isinstance(context, dict):
            counts["macro_unknown_or_not_reached"] += 1
        else:
            flags = []
            for tf in ("4h", "1d"):
                v = context.get(tf)
                aligned = v.get("aligned") if isinstance(v, dict) and v.get("available") is True else None
                if type(aligned) is not bool:
                    aligned = None
                flags.append(aligned)
                counts[tf + ("_unknown" if aligned is None else "_aligned" if aligned else "_not_aligned")] += 1
            h4, day = flags
            if h4 is None or day is None:
                counts["macro_missing_context"] += 1
            elif h4 and day:
                counts["macro_both_aligned"] += 1
                if outcome == "trade":
                    counts["baseline_candidates"] += 1
                    for name in ("4h_only", "daily_only", "either", "no_macro"):
                        counts[name + "_candidates"] += 1
            else:
                counts["macro_blocked"] += 1
                probe = row.get("macro_probe")
                if not isinstance(probe, dict) or probe.get("status") != "evaluated":
                    counts["macro_probe_unavailable"] += 1
                else:
                    counts["macro_probe_evaluated"] += 1
                    q = probe.get("downstream_outcome")
                    if q == "trade":
                        counts["macro_probe_candidates"] += 1
                        counts["no_macro_candidates"] += 1
                        if h4:
                            counts["4h_only_candidates"] += 1
                        if day:
                            counts["daily_only_candidates"] += 1
                        if h4 or day:
                            counts["either_candidates"] += 1
                    elif isinstance(q, str) and q in OUTCOMES:
                        counts["probe_" + q] += 1
                    else:
                        counts["probe_unknown"] += 1
        totals.update(counts)
        groups[(inst, route)].update(counts)

    return {"schema": 1, "window": {"since": since, "until": now},
            "count_type": "evaluations_not_unique_signals_or_fills",
            "source": "rules_shadow", "research_only_probe": True,
            "totals": dict(totals),
            "instruments": [{"inst": inst, "system": route, "counts": dict(c)}
                            for (inst, route), c in sorted(groups.items())]}
