"""Read-only range snapshot checks with synthetic quotes and a broken contract journal."""
import json

from research import range_mtf_report as r
from research.range_mtf import observe_mtf
from research.range_mtf_journal import FIVE, journal_path, write_observation

T = 1_800_000_000_000
LONG = "SOXL-USDT-SWAP"
OTHER = "BTC-USDT-SWAP"


def write(directory, t, *, missing=False, delay=3000):
    obs = observe_mtf([t-FIVE, 100, 101, 99.99, 101, 1], None, asof_ms=t, symbol=LONG)
    obs["ignore"] = "/private/path"
    seconds = [[ms, 100.1, 100.1, 100.1, 100.1, 1] for ms in range(t-FIVE, t, 1000)]
    if t == T+FIVE:
        seconds[7][3] = 99.99
    write_observation(directory, obs, [] if missing else seconds, generated_ms=t+delay)


def test_report_crossing_fees_and_collection_use_separate_windows(tmp_path):
    now = T + 3*FIVE
    for t in (T, T+FIVE, T+2*FIVE, now):
        write(tmp_path, t, missing=t == T)
    before = journal_path(tmp_path, LONG).read_bytes()
    (tmp_path / "scheduler_status.json").write_text(json.dumps(
        dict(state="partial", started_ms=T, finished_ms=T+1, account="/private/path")))

    def snapshot(end):
        return r.report(tmp_path, since_ms=end-3_600_000, now_ms=end)

    report = snapshot(now)
    row = report["instruments"][LONG]
    assert row["status"] == "observed"
    counts = row["collection"]
    # The fourth observation had not been generated at export time.
    assert counts["observed_anchors"] == 3 and counts["seconds_complete"] == 2
    assert counts["first_observed_ms"] == T and counts["last_observed_ms"] == T+2*FIVE
    assert counts["unrecorded_grid_slots"] == 9 and counts["max_latency_ms"] == 3000
    assert report["scheduler"] == dict(state="partial", started_ms=T, finished_ms=T+1)
    assert report["mature_window"]["until_ms_inclusive"] == T
    assert row["mature"]["last_asof_ms"] == T
    session, = row["mature"]["by_tick_and_session"]["0.01"].values()
    assert session["models"]["strict_15s"]["unavailable_anchors"] == 1
    model = session["models"]["base"]
    assert model["candidate_sides"] == model["marked_sides"] == model["crossed_after_generation_sides"] == 1
    assert model["mean_after_7bp"] == 3 and model["mean_after_10bp"] == 0
    sim = model["protection_sim"]
    assert sim["n"] == 1 and sim["exits"]["time"] == 1
    assert sim["mean_after_7bp"] == 3 and sim["wins_after_10bp"] == 0
    assert snapshot(now-1)["instruments"][LONG]["mature"]["last_asof_ms"] is None
    assert snapshot(now+3_600_000)["instruments"][LONG]["mature"]["first_asof_ms"] == T+FIVE
    assert journal_path(tmp_path, LONG).read_bytes() == before
    data = json.dumps(report)
    assert all(x not in data for x in ("private", '"seconds"', '"quote"', '"observation"'))


def test_mature_unmarked_crossing_has_no_return(tmp_path):
    write(tmp_path, T)
    write(tmp_path, T+FIVE)
    row = r.report(tmp_path, since_ms=T-1, now_ms=T+3*FIVE)["instruments"][LONG]
    session, = row["mature"]["by_tick_and_session"]["0.01"].values()
    model = session["models"]["base"]
    assert model["crossed_after_generation_sides"] == 1 and model["statuses"]["missing_followup"] == 1
    assert model["marked_sides"] == 0 and model["mean_after_7bp"] is None


def test_range_report_isolates_bad_files_and_limits_window(tmp_path):
    write(tmp_path, T)
    path = journal_path(tmp_path, OTHER)
    path.parent.mkdir()
    path.write_text("bad database /private/path")
    (tmp_path / "scheduler_status.json").write_text('{"state": "/private/path"}')
    end = T + 2*86_400_000
    rep = r.report(tmp_path, since_ms=T-1, now_ms=end)
    assert rep["collection_window"]["since_ms_exclusive"] == T+86_400_000
    assert rep["instruments"][LONG]["status"] == "empty_window"
    assert rep["instruments"][OTHER]["status"] == "read_error"
    assert rep["instruments"][OTHER]["collection"] is None
    assert rep["instruments"]["ETH-USDT-SWAP"]["status"] == "no_database"
    assert rep["scheduler"]["state"] == "unknown" and "private" not in json.dumps(rep)


def test_timeout_discloses_skipped_samples(tmp_path, monkeypatch):
    monkeypatch.setattr(r, "BUDGET_SECONDS", 0)
    rep = r.report(tmp_path, since_ms=T-1, now_ms=T)
    assert all(s["status"] == "time_limit" and s["mature"] is None for s in rep["instruments"].values())
