"""日线 / 周线的长历史（r3.2）。

用户 2026-11-30：“周线不应该只有这么点，你还可以再去拉一下”“历史数据也要考虑的”“以日线为主要，周线来参考”
“k线都可以包含历史数据，所以都去拉到三年前”。

- 日线、周线各拉三年（HISTORY_YEARS）。股票合约在 OKX 上线晚（2026 年 2–5 月，SOXL 只有 28 根周线、TQQQ 22 根），
  所以股票用正股的历史（Yahoo 公开行情，日线按正股交易日，不含合约周末那几根）；币用 OKX 自己的历史 K 线。
- 只认已收盘的 K 线：股票当天 16:30（美东）之后才算收盘、当周周五 16:30 之后才算一周收完；币按 OKX 的 confirm。
- 每个标的每种周期每 REFRESH_HOURS 小时最多拉一次，缓存在 history/ 下（原子写入，周期和规则进程共用）；
  拉不到用缓存（MAX_STALE_DAYS 天内），再不行退回 OKX 合约自己的 K 线（股票），都没有就返回空，调用方按没有处理。
- 用途：交易时段的股票系统用正股日线 520 定方向（日线为主）；周线 520 和 52 周位置只用来调仓位（周线参考，只减不加）。
  入场周期（5m / 15m / 1H）照旧看最近 100 根（规则就是看最近的结构，拉三年的 5m 不会改变判断）。
"""
from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
HISTORY_DIR = BASE / "history"
HISTORY_YEARS = 3
REFRESH_HOURS = 12
MAX_STALE_DAYS = 7
FRESH_CACHE_HOURS = 36    # 日线缓存超过 36 小时就先用合约自己的日线（定方向不能用好几天前的数据）
FAIL_BACKOFF_MIN = 30     # 拉取失败后 30 分钟内不再重拉（每个周期是新进程，记在 history/*.fail 里）
NET_TIMEOUT_S = 5.0       # 单次请求超时
NET_BUDGET_S = 20.0       # 每个进程联网总时长上限：超过就只用缓存（不能拖住 5 分钟一轮的周期）
STOCK_SYMBOLS = frozenset({"SOXL", "TQQQ", "NVDA", "TSLA", "PLTR", "MSTR", "COIN", "QQQ", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "AMD", "AVGO", "NFLX", "ORCL", "MU", "INTC", "TSM", "ARM", "SMCI", "SPY", "IWM", "HOOD", "CRCL", "MARA", "RIOT", "IREN", "GLXY", "BMNR", "SBET", "BABA", "UBER", "SHOP", "APP", "RDDT", "IONQ", "RKLB", "OKLO", "GME", "CRM", "ADBE", "QCOM", "TXN", "CSCO", "PYPL", "DIS", "BA", "PDD", "MRVL"})   # 核心池 + r3.8/r3.13 候选（测试锁着）
_UA = "Mozilla/5.0"   # 通用客户端标识，不带任何账户信息
_MEM: dict = {}
_NET = {"spent": 0.0}


def _et(ts: float) -> datetime:
    from zoneinfo import ZoneInfo
    return datetime.fromtimestamp(ts, timezone.utc).astimezone(ZoneInfo("America/New_York"))


def _get_json(url: str, timeout: float = NET_TIMEOUT_S):
    if _NET["spent"] >= NET_BUDGET_S:
        raise TimeoutError("本进程联网时长已用完，只用缓存")
    t0 = time.time()
    try:
        req = urllib.request.Request(url, headers={"User-Agent": _UA, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:   # 走环境变量里的代理（VM 的出网代理）
            return json.loads(r.read().decode("utf-8"))
    finally:
        _NET["spent"] += time.time() - t0


# ── 解析 ──────────────────────────────────────────────────────────────────────────────

def parse_yahoo(data: dict, interval: str, now: float | None = None) -> list:
    """Yahoo chart 接口 → 已收盘的 [(ts, open, high, low, close)]，旧到新。日线按美东日期、周线按周一合并
    （Yahoo 末尾会多一行“最新报价”，和当天 / 当周那根重复）；当天 16:30、当周周五 16:30（美东）之前那根不算收盘。"""
    now = time.time() if now is None else now
    r = ((data or {}).get("chart") or {}).get("result") or []
    if not r:
        return []
    r = r[0]
    ts = r.get("timestamp") or []
    q = (((r.get("indicators") or {}).get("quote") or [{}])[0]) or {}
    o, h, lo, c = (q.get(k) or [] for k in ("open", "high", "low", "close"))
    groups: dict = {}
    order = []
    for i, t in enumerate(ts):
        try:
            row = [float(o[i]), float(h[i]), float(lo[i]), float(c[i])]
        except (TypeError, ValueError, IndexError):
            continue
        d = _et(float(t)).date()
        key = d if interval == "1d" else d - timedelta(days=d.weekday())
        if key not in groups:
            groups[key] = [float(t)] + row
            order.append(key)
        else:
            g = groups[key]
            g[2], g[3], g[4] = max(g[2], row[1]), min(g[3], row[2]), row[3]
    now_et = _et(now)
    out = []
    for key in order:
        if interval == "1d":
            done = now_et.date() > key or (now_et.date() == key and (now_et.hour, now_et.minute) >= (16, 30))
        else:
            fri = key + timedelta(days=4)
            done = now_et.date() > fri or (now_et.date() == fri and (now_et.hour, now_et.minute) >= (16, 30))
        if done:
            out.append(tuple(groups[key]))
    return out


def parse_okx(rows: list) -> list:
    """OKX K 线（新到旧，[ts, o, h, l, c, …, confirm]）→ 已收盘的 [(ts秒, o, h, l, c)]，旧到新、去重。"""
    seen, out = set(), []
    for r in rows or []:
        try:
            if str(r[8]) != "1" or r[0] in seen:
                continue
            seen.add(r[0])
            out.append((float(r[0]) / 1000.0, float(r[1]), float(r[2]), float(r[3]), float(r[4])))
        except (TypeError, ValueError, IndexError):
            continue
    return sorted(out)


# ── 拉取 ──────────────────────────────────────────────────────────────────────────────

def fetch_yahoo(symbol: str, interval: str, get=None, now: float | None = None) -> list:
    get = get or _get_json
    yi = {"1d": "1d", "1w": "1wk"}[interval]
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(symbol)}"
           f"?interval={yi}&range={HISTORY_YEARS}y")
    return parse_yahoo(get(url), interval, now)


def fetch_okx(inst_id: str, interval: str, get=None, now: float | None = None, sleep=None) -> list:
    """OKX 历史 K 线翻页拉到三年前（history-candles 每页 100 根）。"""
    get = get or _get_json
    sleep = sleep or time.sleep
    now = time.time() if now is None else now
    bar = {"1d": "1Dutc", "1w": "1Wutc"}[interval]
    start_ms = (now - HISTORY_YEARS * 365.25 * 86400) * 1000
    rows, after = [], ""
    for _ in range(15):   # 日线三年约 11 页
        url = (f"https://www.okx.com/api/v5/market/history-candles?instId={urllib.parse.quote(inst_id)}"
               f"&bar={bar}&limit=100" + (f"&after={after}" if after else ""))
        d = get(url)
        if isinstance(d, dict) and str(d.get("code", "0")) != "0":   # 限频等错误：按拉取失败处理，不把截断的历史当新数据
            raise RuntimeError(f"OKX 返回 {d.get('code')} {d.get('msg', '')}")
        page = (d or {}).get("data") or []
        if not page:
            break
        rows += page
        after = page[-1][0]
        if len(page) < 100 or float(after) <= start_ms:
            break
        sleep(0.15)
    return [x for x in parse_okx(rows) if x[0] * 1000 >= start_ms]


def _cache_path(key: str, interval: str) -> Path:
    return HISTORY_DIR / f"{key.replace('/', '_')}_{interval}.json"


def _read_cache(key: str, interval: str):
    try:
        d = json.loads(_cache_path(key, interval).read_text(encoding="utf-8"))
        return d if isinstance(d.get("rows"), list) else None
    except Exception:
        return None


def _write_cache(key: str, interval: str, rows: list, source: str, now: float | None = None):
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        p = _cache_path(key, interval)
        tmp = p.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps({"fetched": time.time() if now is None else now, "source": source, "rows": rows}),
                       encoding="utf-8")
        os.replace(tmp, p)
    except Exception:
        pass


def _failed_recently(key: str, interval: str, now: float) -> bool:
    try:
        t = float(_cache_path(key, interval).with_suffix(".fail").read_text(encoding="utf-8"))
        return now - t < FAIL_BACKOFF_MIN * 60
    except Exception:
        return False


def _mark_failed(key: str, interval: str, now: float):
    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)
        _cache_path(key, interval).with_suffix(".fail").write_text(str(now), encoding="utf-8")
    except Exception:
        pass


def series(symbol: str, inst_id: str, interval: str, now: float | None = None, get=None) -> dict:
    """某标的的日线 / 周线（三年，已收盘，旧到新）：{"rows": [...], "source": "yahoo|okx|okx-perp|cache", "age_h": …}。
    股票先用正股（Yahoo），币用 OKX；都拉不到用 7 天内的缓存，股票再退回 OKX 合约自己的 K 线；都没有 rows 为空。"""
    now = time.time() if now is None else now
    stock = symbol.upper() in STOCK_SYMBOLS
    key = symbol.upper() if stock else inst_id
    mk = (key, interval)
    hit = _MEM.get(mk)
    if hit and now - hit["fetched"] < REFRESH_HOURS * 3600:
        return hit
    cached = _read_cache(key, interval)
    if cached and now - float(cached.get("fetched") or 0) < REFRESH_HOURS * 3600 and cached["rows"]:
        out = {"rows": [tuple(x) for x in cached["rows"]], "source": cached.get("source", "cache"),
               "fetched": float(cached["fetched"])}
        _MEM[mk] = out
        return out
    rows, source = [], ""
    if not _failed_recently(key, interval, now):   # r3.2 审查修正：刚失败过就不重拉（每次失败最多耗 5 秒 × 几页）
        try:
            rows = fetch_yahoo(symbol.upper(), interval, get, now) if stock else fetch_okx(inst_id, interval, get, now)
            source = "yahoo" if stock else "okx"
        except Exception:
            rows = []
            _mark_failed(key, interval, now)
    if rows:
        _write_cache(key, interval, rows, source, now)
        out = {"rows": rows, "source": source, "fetched": now}
        _MEM[mk] = out
        return out
    age = now - float((cached or {}).get("fetched") or 0)
    old = {"rows": [tuple(x) for x in cached["rows"]], "source": "cache", "fetched": float(cached["fetched"])} \
        if cached and cached.get("rows") and age < MAX_STALE_DAYS * 86400 else None
    if old and (interval != "1d" or age < FRESH_CACHE_HOURS * 3600 or not stock):
        _MEM[mk] = old
        return old
    if stock:   # 正股历史拉不到：退回 OKX 合约自己的 K 线（上线以来，周线可能不够 23 根）；日线缓存太旧时也先用它
        pkey = inst_id
        try:
            rows = [] if _failed_recently(pkey, interval, now) else fetch_okx(inst_id, interval, get, now)
        except Exception:
            rows = []
            _mark_failed(pkey, interval, now)
        if rows:
            out = {"rows": rows, "source": "okx-perp", "fetched": now}
            _write_cache(key, interval, rows, "okx-perp", now - (REFRESH_HOURS - 1) * 3600)   # 1 小时后再试正股历史
            _MEM[mk] = out
            return out
    if old:
        _MEM[mk] = old
        return old
    out = {"rows": [], "source": "none", "fetched": now}
    _MEM[mk] = out
    return out


def closes(symbol: str, inst_id: str, interval: str, now: float | None = None, get=None) -> list:
    """已收盘的收盘价，新到旧（brooks_rules.ma_state 用）。"""
    return [r[4] for r in reversed(series(symbol, inst_id, interval, now, get)["rows"])]


# ── 大周期参考（只调仓位）──────────────────────────────────────────────────────────────
HTF_AGAINST_WEEKLY = 0.5    # 周线 520 和这单方向相反：仓位减半
HTF_EXTREME_PCT = 0.10      # 做空时现价在 52 周区间底部 10% 以内、做多时在顶部 10% 以内
HTF_EXTREME_FACTOR = 0.5    # 顶着一年的高 / 低点做：仓位减半
HTF_MIN_FACTOR = 0.25       # 两条都中也不低于四分之一


def htf_context(symbol: str, inst_id: str, price: float | None = None, now: float | None = None, get=None) -> dict:
    """周线 520、52 周位置（用正股 / 币三年的周线）。拿不到的项为 None。只拉周线（r3.2 审查修正：日线这里用不到，
    币拉三年日线要 11 页；交易时段股票的日线方向在规则进程里另外取）。"""
    import brooks_rules as br
    w = series(symbol, inst_id, "1w", now, get)
    daily = None
    weekly = br.ma_state([r[4] for r in reversed(w["rows"])])
    last52 = w["rows"][-52:]
    px = price or (w["rows"][-1][4] if w["rows"] else None)
    pos52 = hi52 = lo52 = None
    if len(last52) >= 26 and px:   # 至少半年的周线才算 52 周位置
        hi52, lo52 = max(r[2] for r in last52), min(r[3] for r in last52)
        pos52 = (px - lo52) / (hi52 - lo52) if hi52 > lo52 else None
    return {"daily": daily, "weekly": weekly, "pos52": pos52, "hi52": hi52, "lo52": lo52,
            "src_weekly": w["source"], "bars_weekly": len(w["rows"])}


def htf_factor(ctx: dict, is_long: bool) -> tuple[float, str]:
    """周线参考的仓位系数（只减不加）：周线 520 反向 ×0.5；顶着 52 周高 / 低点做 ×0.5；最低 0.25。返回 (系数, 说明)。"""
    f, why = 1.0, []
    wk = (ctx or {}).get("weekly")
    if wk and ((is_long and wk.get("below")) or (not is_long and wk.get("above"))):
        f *= HTF_AGAINST_WEEKLY
        why.append(f"周线 520 {'偏空' if is_long else '偏多'}，和这单方向相反")
    pos = (ctx or {}).get("pos52")
    if pos is not None and ((not is_long and pos <= HTF_EXTREME_PCT) or (is_long and pos >= 1 - HTF_EXTREME_PCT)):
        f *= HTF_EXTREME_FACTOR
        why.append(f"现价在 52 周区间的 {pos:.0%}（{'贴着一年低点做空' if not is_long else '贴着一年高点做多'}）")
    return max(f, HTF_MIN_FACTOR), "；".join(why)
