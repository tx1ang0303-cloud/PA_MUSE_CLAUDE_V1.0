"""2026-12-01 r3.24.2：export_history 的 --insts（只拉指定标的，供回测动态筛进来的山寨 ZEC/ENA/UNI 等）。"""
from __future__ import annotations

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "export_history", Path(__file__).resolve().parents[1] / "ops" / "export_history.py")
eh = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eh)


def test_export_history_uses_given_insts_not_pool(tmp_path, monkeypatch):
    # 给了 insts 就只拉这些标的、不读静态池；manifest 只含它们
    called = []
    monkeypatch.setattr(eh, "fetch_history", lambda base, inst, bar, days, now_ms, **k: called.append((inst, bar)) or [])
    monkeypatch.setattr(eh, "pool_insts", lambda repo: (_ for _ in ()).throw(AssertionError("不该读静态池")))
    eh.export_history("repo", tmp_path, days=1, bars=("5m", "1H"), insts=["ZEC-USDT-SWAP", "ENA-USDT-SWAP"])
    assert sorted({i for i, _ in called}) == ["ENA-USDT-SWAP", "ZEC-USDT-SWAP"]
    assert sorted({b for _, b in called}) == ["1H", "5m"]


def test_export_history_falls_back_to_pool_when_no_insts(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(eh, "fetch_history", lambda base, inst, bar, days, now_ms, **k: called.append(inst) or [])
    monkeypatch.setattr(eh, "pool_insts", lambda repo: ["BTC-USDT-SWAP", "ETH-USDT-SWAP"])
    eh.export_history("repo", tmp_path, days=1, bars=("5m",), insts=None)   # 不给 insts → 用静态池
    assert sorted(set(called)) == ["BTC-USDT-SWAP", "ETH-USDT-SWAP"]
