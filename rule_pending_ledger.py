"""Read the durable entry snapshot shared by strategy execution and position ownership."""
import json
import math


def read(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        journals = (path.with_suffix(suffix) for suffix in
                    (".trigger-intents.sqlite3", ".market-intents.sqlite3"))
        if any(path.exists() for path in journals):
            raise ValueError("存在发送账但待触发单主账缺失；先恢复主账并按客户端订单号核对")
        return {}
    if not isinstance(data, dict) or any(not isinstance(st, dict) for st in data.values()):
        raise ValueError("趋势挂单存档格式错误，停止开仓，保留原文件以便核对")
    for inst, st in data.items():
        mode = st.get("mode")
        if ((mode == "trigger" and not (st.get("algo_id") or st.get("trigger_client_id")))
                or (mode == "trigger_submitting" and not st.get("trigger_client_id"))
                or ((st.get("market_order_id") or st.get("market_send_db")) and not st.get("market_client_id"))
                or ((st.get("trigger_client_id") or st.get("market_client_id")) and st.get("side") not in ("long", "short"))
                or (st.get("trigger_client_id") and st.get("market_client_id"))
                or (st.get("inst") and st["inst"] != inst)):
            raise ValueError(f"{inst} 的发送记录缺少关联号或标的不一致，保留原文件等待核验")
    return data


def poll_ready(st):
    """Old records without an exchange identity must have a usable local plan to enter."""
    try:
        values = [float(st[field]) for field in ("entry", "stop", "tp1", "expires")]
    except (KeyError, ValueError, TypeError, OverflowError):
        return False
    return bool(st.get("symbol") and st.get("side") in ("long", "short")
                and all(math.isfinite(v) and v > 0 for v in values))
