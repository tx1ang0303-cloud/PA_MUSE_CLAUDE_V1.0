"""Best-effort observations of trend entries. No exchange/account identifiers.

`rules_shadow` holds every evaluation. signal_key groups repeated evaluations
of the same signal bar and prices. plan_key joins one evaluation to its pending
record, bridge and later reconciliation. Missing observations remain unknown.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from uuid import uuid4


def log_path():
    return Path(os.environ.get("PA_BASE_DIR") or "/home/hatch/workspace/okx-demo-setup") / "rule_entry_events.jsonl"


def clock():
    try:
        return round(time.time(), 3)
    except Exception:
        return None


def _seconds(ms):
    try:
        value = float(ms)
        return value / 1000 if math.isfinite(value) and 1e12 <= value < 1e13 else None
    except (TypeError, ValueError, OverflowError):
        return None


def stamp(result, frame, early):
    """Call immediately after decide. ts_open in the source frame is Unix ms."""
    try:
        result["decided_at"] = clock()
        period = str((result.get("plan") or {}).get("signal_tf") or frame.timeframe).lower()
        match = re.fullmatch(r"([1-9][0-9]?)([mh])", period)
        result.update(bar_period=period if match else None, bar_close_at=None)
        if not match:
            return
        for view in (frame, early):
            if view and str(view.timeframe).lower() == period:
                bar = view.bars[0]
                opened = _seconds(bar.ts_open)
                if opened and getattr(bar, "closed", True):
                    end = opened + int(match[1]) * (60 if match[2] == "m" else 3600)
                    if end <= result["decided_at"]:
                        result["bar_close_at"] = end
                return
    except Exception:
        pass


def _key(parts):
    return hashlib.blake2s(json.dumps(parts).encode(), digest_size=8).hexdigest()


def _elapsed_ms(begin, end):
    if type(begin) in (int, float) and type(end) in (int, float) and 0 < begin <= end < 1e10:
        return round((end - begin) * 1000)
    return None


def prepare(result):
    try:
        plan = result.get("plan")
        if result.get("outcome") != "trade" or not plan:
            return
        meta = {k: result.get(k) for k in ("system", "symbol", "bar_period", "bar_close_at", "decided_at")}
        parts = [meta[k] for k in ("symbol", "system", "bar_period", "bar_close_at")]
        parts += [plan.get(k) for k in ("order_direction", "entry_price", "stop_loss_price")]
        meta["signal_key"] = _key(parts) if meta["bar_close_at"] else None
        meta["plan_key"] = uuid4().hex[:16]
        result["_entry_trace"] = meta
        event(result, "plan")
    except Exception:
        pass


def event(record, stage, reason=None, route=None, *, submit_at=None, reply_at=None,
          trigger_ms=None, last_fill_ms=None, first_fill_ms=None):
    """Append an observation once per stage/route on the pending record.

    Never inspect raw account/order identifiers. State from previous releases
    with no trace is still processed normally. After a crash duplicate events
    are possible, so count distinct plan_key per stage in reports.
    """
    try:
        meta = record.get("_entry_trace")
        if not isinstance(meta, dict):
            return
        if route is None:
            if record.get("market_client_id"):
                route = "market"
            elif record.get("algo_id") or record.get("trigger_client_id"):
                route = "trigger"
        fields = ("signal_key", "plan_key", "symbol", "system", "bar_period", "bar_close_at", "decided_at")
        row = {k: meta[k] for k in fields}
        if not re.fullmatch("[a-f0-9]{16}", row["plan_key"]):
            return
        token = stage + "/" + (route or "")
        observation = [reason, _seconds(trigger_ms), _seconds(last_fill_ms), _seconds(first_fill_ms)]
        seen = meta.get("_seen", {})
        if seen.get(token) == observation:
            return
        row.update(stage=stage, reason=reason, route=route, epoch=clock(),
                   submit_at=submit_at, reply_at=reply_at, trigger_at=observation[1],
                   last_fill_at=observation[2], first_fill_at=observation[3])
        if stage == "registered":
            # epoch 标记本地计划首次成功写盘后的观测，与交易所受理和成交分开。
            row["bar_to_decision_ms"] = _elapsed_ms(row["bar_close_at"], row["decided_at"])
            row["decision_to_registration_ms"] = _elapsed_ms(row["decided_at"], row["epoch"])
            row["bar_to_registration_ms"] = _elapsed_ms(row["bar_close_at"], row["epoch"])
        data = json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n"
        with log_path().open("a", encoding="utf-8") as out:
            out.write(data)
        meta["_seen"] = {**seen, token: observation}
    except Exception:
        pass


def blocked(reason):
    if not isinstance(reason, str):
        return "entry_policy"
    return {
        "规则入场已暂停": "rules_paused",
        "PA_CRYPTO_ENABLED 已暂停币种入场": "crypto_paused",
        "净赔率区间模式仅允许区间入场": "range_only",
        "标的不在当前可开仓池中": "inactive_symbol",
        "试仓档已关闭": "trial_disabled",
    }.get(reason, "entry_policy")


def withdraw_reason(why):
    # Bounded labels only. Classification has no effect on order handling.
    if not isinstance(why, str):
        return "other"
    for fragment, reason in (
            ("分钟内没有触发", "expired"), ("过期", "expired"), ("先到止损", "stop_before_touch"),
            ("离入场价超过", "excess_chase"), ("重算扣成本", "negative_expectancy"),
            ("重算盈亏比", "rr_too_low"), ("距止损不足", "stop_too_near"), ("距止损超过", "stop_too_far"),
            ("报价、计划价", "quote_invalid"), ("越过止损", "plan_invalid"),
            ("不是 trade", "signal_withdrawn"), ("换成新形态", "signal_replaced"),
            ("手动操作", "manual_busy"), ("收盘", "stock_session"), ("正股", "stock_session"),
            ("不在标的池", "inactive_symbol"), ("已有明确结果", "settled")):
        if fragment in why:
            return reason
    code = blocked(why)
    return code if code != "entry_policy" else "other"


def skip_batch(results, reason):
    try:
        for result in results or ():
            event(result, "skipped", reason)
    except Exception:
        pass
