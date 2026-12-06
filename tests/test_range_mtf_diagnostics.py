import json
from research.range_mtf_report import _scheduler
from research.range_mtf_pool import SYMBOLS


def batch():
    return dict(mode="research_only", finished_ms=11, requests=16,
                results={k:dict(status="failed",error="missing_anchor_5m_http_403") for k in SYMBOLS})


def view(tmp_path, log, state="error", finish=12):
    (tmp_path/"scheduler_status.json").write_text(json.dumps(
        dict(state=state, started_ms=10, finished_ms=finish, returncode=1)))
    (tmp_path/"last_run.log").write_text(log if isinstance(log,str) else json.dumps(log))
    return _scheduler(tmp_path, 12)


def test_all_anchors_failed(tmp_path):
    s=view(tmp_path,batch())
    assert s["returncode"]==1
    assert s["batch"]==dict(public_requests=16,symbols={"failed":16},errors={"5m/http_403":16})


def test_only_safe_counts_no_observation_or_raw_text(tmp_path):
    log=batch()
    log["results"][SYMBOLS[0]]=dict(status="failed",error="missing_anchor_5m_private")
    log["results"][SYMBOLS[1]]=dict(status="partial",observation={
        "source_errors":{"private":"secret","1s":"okx_51000","15m":"secret"},"private":"secret"})
    log["results"][SYMBOLS[2]]=dict(status="failed",error="missing_anchor_5m_network_gaierror")
    s=view(tmp_path,log)
    assert s["batch"]["errors"]=={"5m/http_403":13,"5m/other":1,"1s/okx_51000":1,
                                  "15m/other":1,"5m/network_gaierror":1}
    assert not any(text in json.dumps(s) for text in ("private","secret","source_errors"))


def test_stale_incomplete_unknown_oversized_skipped(tmp_path):
    for obj in (dict(batch(), finished_ms=9),dict(batch(),finished_ms=13),"{", "x"*263000,
                dict(batch(), results={"private":{}}),dict(batch(),requests="private"),
                dict(batch(),mode="unknown")):
        assert "batch" not in view(tmp_path,obj)
    assert "batch" not in view(tmp_path,batch(),state="running",finish=None)


def test_public_https_proxy_survives_both_launch_stages(monkeypatch):
    from ops.range_mtf_schedule import research_env
    import os
    from unittest.mock import patch
    with patch.dict(os.environ, {"HTTPS_PROXY":"http://127.0.0.1:8080", "NO_PROXY":"localhost,127.0.0.1",
                                 "OKX_PROFILE":"private", "HOME":"private"}, clear=True):
        clean=research_env()
    with patch.dict(os.environ,clean,clear=True):
        assert research_env() == {"https_proxy":"http://127.0.0.1:8080","no_proxy":"localhost,127.0.0.1"}


def test_auth_and_ambiguous_proxy_are_not_forwarded():
    from ops.range_mtf_schedule import research_env
    import os
    from unittest.mock import patch
    for value in ("http://auth@proxy.test", "http://proxy.test/private", "https://proxy.test?a=1",
                  "https://proxy.test#frag", "https://auth%40proxy", "file:///local"):
        with patch.dict(os.environ,{"https_proxy":value},clear=True):
            assert not research_env()
