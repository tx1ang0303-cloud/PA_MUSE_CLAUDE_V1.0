"""Journal persistence and price diagnostics, using synthetic market data."""
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from decimal import Decimal
from types import SimpleNamespace
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pytest

from research import range_mtf_journal as j
from research.range_mtf_pool import CRYPTO_SYMBOLS, STOCK_SYMBOLS, SYMBOLS, instrument

T = 1_800_000_000_000
F = 300_000
SOXL = "SOXL-USDT-SWAP"
BTC = "BTC-USDT-SWAP"


def bars(end, px=101):
    return [[t, px, px, px, px, 1] for t in range(end - F, end, 1000)]


def obs(t, side="long", symbol=SOXL):
    q = dict(quote=100, eligible_base=True, eligible_close_15s=True, eligible_strict_15s=False,
             eligible_close_1m=None, eligible_strict_1m=None, countertrend=False)
    meta = instrument(symbol)
    return dict(symbol=symbol, asset_type=meta["asset_type"], tick_size=meta["tick_size"],
                outcome="observe", asof_ms=t, expires_ms=t+F, trend_15m="neutral",
                micro_status={"15s": "ok", "1m": "missing"}, sides={side: q})


def test_first_observation_wins_and_reads_are_ordered(tmp_path):
    root = tmp_path / "research"
    assert list(j.read_observations(root, SOXL)) == []
    assert not root.exists()
    assert j.write_observation(root, obs(T+F), [], generated_ms=T+F+999)
    assert j.write_observation(root, obs(T), bars(T), generated_ms=T+42)
    assert not j.write_observation(root, obs(T, "short"), [], generated_ms=T+50)
    first, second = j.read_observations(root, SOXL)
    assert first["latency_ms"] == 42 and first["seconds"] == bars(T)
    assert first["observation"] == obs(T)
    assert second["asof_ms"] == T+F and second["seconds_status"] == "missing"
    assert list(j.read_observations(root, SOXL, since_ms=T, until_ms=T+F)) == [first]
    assert list(root.glob("*/*")) == [root / SOXL / j.DB_NAME]


def test_reader_releases_lock_between_results(tmp_path):
    for i in range(65):
        t = T + i*F
        j.write_observation(tmp_path, obs(t), [], generated_ms=t)
    stream = j.read_observations(tmp_path, SOXL)
    assert next(stream)["asof_ms"] == T
    t = T+65*F
    assert j.write_observation(tmp_path, obs(t), [], generated_ms=t)
    assert [r["asof_ms"] for r in stream] == list(range(T+F, t, F))


def test_bad_records_rejected_before_db_creation(tmp_path):
    for o, g in [(obs(T+1), T+1), (dict(obs(T), expires_ms=T), T),
                 (dict(obs(T), symbol=BTC), T), (obs(T), T-1),
                 (dict(obs(T), symbol="../other"), T), (dict(obs(T), tick_size="0.1"), T),
                 (dict(obs(T), asset_type="crypto"), T), (dict(obs(T), tick_size=0.01), T),
                 (dict(obs(T), outcome="order"), T)]:
        with pytest.raises(ValueError):
            j.write_observation(tmp_path, o, [], generated_ms=g)
    for seq in (bars(T+1000), bars(T)[:-1], bars(T)[::-1],
                bars(T, 1.123), bars(T, float("nan")), bars(T, 0)):
        with pytest.raises(ValueError):
            j.write_observation(tmp_path, obs(T), seq, generated_ms=T)
    assert not list(tmp_path.iterdir())


def test_ny_session_labels():
    try:
        ZoneInfo("America/New_York")
    except ZoneInfoNotFoundError:
        pytest.skip("timezone database unavailable")
    for t, label in [
        ("2026-12-01 14:29", "extended"), ("2026-12-01 14:30", "regular"),
        ("2026-07-01 13:30", "regular"), ("2026-07-01 20:00", "extended"),
        ("2026-12-05 14:30", "closed"), ("2026-11-26 15:30", "closed"),
        ("2026-11-27 17:59", "regular"), ("2026-11-27 18:00", "extended"),
        ("2026-11-27 22:00", "closed"), ("2028-01-03 17:00", "unknown"),
    ]:
        ms = int(datetime.fromisoformat(t+"+00:00").timestamp()*1000)
        assert all(j.session_label(ms, s) == label for s in STOCK_SYMBOLS)
        assert all(j.session_label(ms, s) == "crypto_24h" for s in CRYPTO_SYMBOLS)


def sample(delay=4000, side="long"):
    sign = 1 if side == "long" else -1
    pos = 3 if sign == 1 else 2
    a,b,c = (dict(asof_ms=t, generated_ms=t+delay, observation=obs(t, side), session="regular",
                  seconds_status="complete", seconds=bars(t,100+sign)) for t in (T,T+F,T+2*F))
    b["seconds"][0][pos] = 100 - sign
    b["seconds"][0][5] = 0
    b["seconds"][5][pos] = 100
    b["seconds"][7][pos] = 100 - 0.01*sign
    c["seconds"][5][1:5] = [100 + 0.1*sign]*4
    c["seconds"][6][5] = 0
    return [a,b,c]


def side_result(rows, side="long"):
    return next(j.followups(rows))["sides"][side]


@pytest.mark.parametrize("side", ["long", "short"])
def test_mark_uses_first_traded_cross_and_half_open_window(side):
    row = side_result(sample(side=side), side)
    assert row["status"] == "price_mark"
    assert row["first_touch_ms"] == T+5000 and row["crossed_ms"] == T+7000
    assert row["touch_timing"] == "after_generation"
    assert row["mark_ms"] == T+F+7000 and row["last_trade_second_ms"] == T+F+5000
    assert (row["gross_bp"], row["after_7bp"], row["after_10bp"], row["adverse_bp"]) == (10,3,0,1)


def test_no_retroactive_touch_and_expiration():
    for delay, status in [(5000, "same_second_unknown"), (5999, "same_second_unknown"),
                          (6000, "before_generation"), (8000, "before_generation"), (F, "expired")]:
        row = side_result(sample(delay))
        assert row["status"] == status and "gross_bp" not in row


def test_missing_windows_gaps_and_no_cross_are_distinct():
    a,b,c = sample()
    assert list(j.followups([])) == []
    for rows in ([a], [a,c], [a,dict(b,seconds=[]),c]):
        assert side_result(rows)["status"] == "missing_next_seconds"
    for rows in ([a,b], [a,b,dict(c,seconds=[])], [a,b,dict(c,asof_ms=T+3*F)]):
        assert side_result(rows)["status"] == "missing_followup"
    b["seconds"][7][3] = 100
    assert side_result([a,b,c])["status"] == "no_cross"
    assert len(list(j.followups([a,b,c]))) == 3


def test_summary_counts_anchors_and_sides_separately():
    item = next(j.followups(sample()))
    second = dict(item, asof_ms=T+2*F, sides={})
    third = dict(item, asof_ms=T+3*F, session="extended")
    result = j.summarize(iter([item,second,third]))
    assert result["missing_anchors_between_first_and_last"] == 1
    groups = result["by_tick_and_session"]["0.01"]
    assert groups["extended"]["anchors"] == 1
    m = groups["regular"]["models"]
    assert m["base"]["mean_after_7bp"] == 3 and m["base"]["marked_sides"] == 1
    assert m["close_15s"]["no_signal_anchors"] == 1
    assert m["strict_15s"]["no_signal_anchors"] == 2
    assert m["strict_15s"]["mean_after_10bp"] is None
    assert m["close_1m"]["no_signal_anchors"] == 0 and m["close_1m"]["unavailable_anchors"] == 2


def test_cli_views(tmp_path, capsys):
    j.write_observation(tmp_path, obs(T), bars(T), generated_ms=T)
    for arg, key in [([], "instruments"), (["--detail"], "sides"), (["--raw"], "seconds")]:
        j.main([str(tmp_path), *arg])
        out = json.loads(capsys.readouterr().out)
        assert key in out
        if arg:
            assert out["symbol"] == SOXL
        else:
            assert set(out[key]) == set(SYMBOLS)
            assert out[key][SOXL]["db_bytes"] > 0 and out[key][BTC]["db_bytes"] is None
    for name in (SOXL, "soxl"):
        j.main([str(tmp_path), "--symbol", name])
        assert list(json.loads(capsys.readouterr().out)["instruments"]) == [SOXL]
    with pytest.raises(SystemExit):
        j.main([str(tmp_path), "--symbol", "../other"])


def test_low_disk_space_preserves_existing_journal(tmp_path, monkeypatch):
    j.write_observation(tmp_path, obs(T), bars(T), generated_ms=T)
    path = j.journal_path(tmp_path, SOXL)
    old = path.read_bytes()
    monkeypatch.setattr(j.shutil, "disk_usage", lambda p: SimpleNamespace(free=j.MIN_FREE_BYTES-1))
    for symbol in [SOXL, BTC]:
        with pytest.raises(j.LowDiskSpace):
            j.write_observation(tmp_path, obs(T+F, symbol=symbol), [], generated_ms=T+F)
    assert path.read_bytes() == old
    assert not j.journal_path(tmp_path, BTC).exists()
    assert len(list(j.read_observations(tmp_path, SOXL))) == 1


def test_16_independent_journals_for_same_anchor(tmp_path):
    def write(s):
        return j.write_observation(tmp_path, obs(T, symbol=s), bars(T), generated_ms=T+1)
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(pool.map(write, SYMBOLS))
        assert not any(pool.map(write, SYMBOLS))
    assert len(list(tmp_path.glob("*/*.sqlite3"))) == 16
    for s in SYMBOLS:
        r, = j.read_observations(tmp_path, s)
        assert r["observation"]["symbol"] == r["symbol"] == s
        assert r["tick_size"] == instrument(s)["tick_size"]
        assert (r["session"] == "crypto_24h") == (s in CRYPTO_SYMBOLS)


def test_foreign_db_rejected_on_read(tmp_path):
    j.write_observation(tmp_path, obs(T), bars(T), generated_ms=T)
    foreign = j.journal_path(tmp_path, BTC)
    foreign.parent.mkdir()
    shutil.copyfile(j.journal_path(tmp_path, SOXL), foreign)
    with pytest.raises(ValueError):
        list(j.read_observations(tmp_path, BTC))


def test_no_cross_instrument_or_out_of_order_records():
    a,b,c = sample()
    foreign = dict(b, observation=obs(T+F, symbol=BTC))
    for records in ([a,foreign,c], [a,a], [b,a]):
        with pytest.raises(ValueError):
            list(j.followups(records))
    one,two,_ = j.followups([a,b,c])
    with pytest.raises(ValueError):
        j.summarize([one,dict(two,symbol=BTC)])


def test_historical_tick_changes_do_not_mix_samples(tmp_path, monkeypatch):
    old_meta = dict(instrument(SOXL))
    monkeypatch.setattr(j, "instrument", lambda s: dict(old_meta, tick_size="0.001"))
    old = dict(obs(T), tick_size="0.001")
    j.write_observation(tmp_path, old, bars(T), generated_ms=T)
    monkeypatch.setattr(j, "instrument", instrument)
    j.write_observation(tmp_path, obs(T+F), bars(T+F), generated_ms=T+F)
    rows = list(j.followups(j.read_observations(tmp_path, SOXL)))
    assert rows[0]["sides"]["long"]["status"] == "tick_changed"
    assert set(j.summarize(rows)["by_tick_and_session"]) == {"0.001","0.01"}
    a,b,c = sample()
    c["observation"]["tick_size"] = "0.001"
    assert side_result([a,b,c])["status"] == "tick_changed"


@pytest.mark.parametrize("symbol", SYMBOLS)
def test_exact_one_tick_cross_for_each_instrument(symbol):
    tick = Decimal(instrument(symbol)["tick_size"])
    def px(n):
        return float(n*tick)
    rows = sample()
    for row in rows:
        t = row["asof_ms"]
        row["observation"] = obs(t,symbol=symbol)
        row["observation"]["sides"]["long"]["quote"] = px(20000)
        row["seconds"] = bars(t, px(20004))
    rows[1]["seconds"][5][3] = px(20000)
    assert side_result(rows)["status"] == "no_cross"
    rows[1]["seconds"][6][3] = px(19999)
    marked = side_result(rows)
    assert marked["crossed_ms"] == T+6000
    assert marked["gross_ticks"] == 4 and marked["adverse_ticks"] == 1
    assert marked["gross_bp"] == 2 and marked["adverse_bp"] == 0.5
    rows[1]["seconds"][6][3] = px(Decimal("19999.5"))
    with pytest.raises(ValueError):
        side_result(rows)
