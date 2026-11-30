# r3.2 防插针（用户 2026-11-30：“需要防止假空或者假多”）：币的止损、条件触发单按标记价格触发，股票合约按最新成交价。
import auto_trade_cycle as cycle
import pa_agent_bridge_live_soxl as bridge


def _flag(cmd, name):
    vals = [c.split("=", 1)[1] for c in cmd if c.startswith(name + "=")]
    return vals[0] if len(vals) == 1 else (None if not vals else vals)


def test_stock_list_matches_pool():
    assert bridge.STOCK_PERP_SYMBOLS == {x["symbol"] for x in cycle._CORE_STOCKS} | set(cycle.EXTRA_STOCKS)   # r3.8
    assert all(x["inst"].split("-")[0] == x["symbol"] for x in cycle.POOL_STOCKS)
    assert not bridge.STOCK_PERP_SYMBOLS & ({x["symbol"] for x in cycle._CORE_CRYPTO} | set(cycle.EXTRA_CRYPTO))


def test_trigger_px_type():
    for x in cycle.POOL_CRYPTO:
        assert bridge.trigger_px_type(x["inst"]) == "mark"
    for x in cycle.POOL_STOCKS:
        assert bridge.trigger_px_type(x["inst"]) == "last"


def test_stop_orders_carry_px_type():
    assert _flag(bridge.build_sl_algo_cmd("ETH-USDT-SWAP", "long", 1640.0, 3), "--slTriggerPxType") == "mark"
    assert _flag(bridge.build_sl_algo_cmd("SOXL-USDT-SWAP", "short", 39.5, 3), "--slTriggerPxType") == "last"
    cmds = bridge.build_fallback_cmds("BTC-USDT-SWAP", "long", 90000.0, [(91000.0, 0.01), (92000.0, 0.01)])
    sl = [c for c in cmds if "--slTriggerPx" in c]
    tp = [c for c in cmds if "--tpTriggerPx" in c]
    assert len(sl) == 1 and _flag(sl[0], "--slTriggerPxType") == "mark"
    assert len(tp) == 2 and all(_flag(c, "--slTriggerPxType") is None and _flag(c, "--tpTriggerPxType") is None
                                for c in tp)   # 止盈不改


def test_entries_carry_px_type():
    d = {"side": "buy", "posSide": "long", "sz": 2, "entry_price": 70.5, "stop_loss_price": 70.0}
    t = bridge.build_trigger_entry_cmd("SOL-USDT-SWAP", d)
    assert _flag(t, "--triggerPxType") == "mark" and _flag(t, "--slTriggerPxType") == "mark"
    assert _flag(t, "--orderPx") == "-1" and _flag(t, "--slOrdPx") == "-1"
    t = bridge.build_trigger_entry_cmd("TSLA-USDT-SWAP", d)
    assert _flag(t, "--triggerPxType") == "last" and _flag(t, "--slTriggerPxType") == "last"
    r = bridge.build_range_entry_cmd("SOXL-USDT-SWAP", d)
    assert _flag(r, "--slTriggerPxType") == "last" and "post_only" in r
    r = bridge.build_range_entry_cmd("ETH-USDT-SWAP", d)
    assert _flag(r, "--slTriggerPxType") == "mark"
