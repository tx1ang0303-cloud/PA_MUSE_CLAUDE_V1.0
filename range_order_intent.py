"""Durable send fence for range-entry orders. The order snapshot owns lifecycle and reservations."""
import json
import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from uuid import uuid4


def write_snapshot(path, data):
    """Commit a recoverable range snapshot before permission to send can cross processes."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp",
                                     mode="w", encoding="utf-8", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
        if os.name == "posix":
            fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        temporary.unlink(missing_ok=True)


def read_snapshot(path):
    d = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(d, dict) or any(not isinstance(st, dict) for st in d.values()):
        raise ValueError("区间状态格式错误")
    for st in d.values():
        orders, filled = st.get("orders", {}), st.get("filled", {})
        if not isinstance(orders, dict) or not isinstance(filled, dict):
            raise ValueError("区间挂单或持仓格式错误")
        if any(side not in ("long", "short") or not isinstance(rec, dict) for side, rec in filled.items()):
            raise ValueError("区间持仓归属记录格式错误")
        for side, sides in orders.items():
            rows = sides if isinstance(sides, list) else [sides]
            if side not in ("long", "short") or not all(isinstance(o, dict) and (o.get("ord_id") or o.get("client_id")) for o in rows):
                raise ValueError("区间挂单缺少可对账的标识")
    return d


def prepare(path, *, prefix="rg"):
    client_id = prefix + uuid4().hex[:30]  # OKX: up to 32 case-sensitive alphanumeric chars
    with closing(sqlite3.connect(path, timeout=15)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS range_sends (
            client_id TEXT PRIMARY KEY, phase TEXT NOT NULL, ord_id TEXT)""")
        db.execute("INSERT INTO range_sends VALUES (?, 'prepared', NULL)", (client_id,))
    return client_id


def _existing(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=rw", uri=True, timeout=15)


def begin_send(path, client_id):
    """Only one bridge can cross the send boundary for this ID, even after a restart."""
    with closing(_existing(path)) as db, db:
        result = db.execute("UPDATE range_sends SET phase='sending' WHERE client_id=? AND phase='prepared'",
                            (client_id,))
        return result.rowcount == 1


def settle(path, client_id, order_id=None, *, rejected=False):
    if not order_id and not rejected:
        return
    with closing(_existing(path)) as db, db:
        db.execute("""UPDATE range_sends SET phase=?, ord_id=?
                      WHERE client_id=? AND phase='sending'""",
                   ("accepted" if order_id else "rejected", str(order_id) if order_id else None, client_id))


def recover(path, client_id):
    """Fence an orphaned child that has not sent yet. A sending row remains unresolved."""
    with closing(_existing(path)) as db, db:
        db.execute("UPDATE range_sends SET phase='aborted' WHERE client_id=? AND phase='prepared'", (client_id,))
        row = db.execute("SELECT phase,ord_id FROM range_sends WHERE client_id=?", (client_id,)).fetchone()
        return row or ("unknown", None)


def confirmed_order_id(stdout, client_id):
    try:
        value = json.loads(stdout)
        rows = value if isinstance(value, list) else value.get("data", [])
        if not isinstance(value, list) and str(value.get("code", "0")) != "0":
            return None
        for row in rows:
            if row.get("clOrdId") == client_id and str(row.get("sCode", "0")) == "0" and row.get("ordId"):
                return str(row["ordId"])
    except (ValueError, TypeError, AttributeError):
        pass
    return None


def definite_rejection(stdout, client_id):
    """Only a matching order-specific explicit business refusal permits releasing a reservation."""
    try:
        payload = json.loads(stdout)
        rows = payload if isinstance(payload, list) else payload.get("data", [])
        if len(rows) != 1 or not isinstance(rows[0], dict):
            return False
        row = rows[0]
        if row.get("clOrdId") != client_id or row.get("ordId"):
            return False
        # Specific parameter, balance and size errors. Never release for a timeout,
        # duplicate client ID, general exchange error, empty reply or unrecognized status.
        return str(row.get("sCode")) in {"51000", "51008", "51020", "51121"}
    except (ValueError, TypeError, AttributeError, IndexError):
        return False


def reviewed_absence(path, client_id, reference):
    """An operator has verified that the submitted ID has no order and no fill."""
    if not reference or not reference.strip():
        raise ValueError("提供交易所核单记录的引用")
    with closing(_existing(path)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS range_reviews
                      (client_id TEXT PRIMARY KEY, reference TEXT NOT NULL, reviewed_at TEXT NOT NULL)""")
        changed = db.execute("UPDATE range_sends SET phase='rejected' WHERE client_id=? AND phase='sending'", (client_id,))
        if changed.rowcount != 1:
            raise ValueError("仅能人工核销已尝试发送、仍无已知订单号的意图")
        db.execute("INSERT INTO range_reviews VALUES (?, ?, CURRENT_TIMESTAMP)", (client_id, reference.strip()))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="交易所确认无挂单且无成交后，凭留存核单记录解除本地预留")
    parser.add_argument("--db", required=True)
    parser.add_argument("--confirmed-no-order-or-fill", required=True)
    parser.add_argument("--venue-reference", required=True)
    cli = parser.parse_args()
    reviewed_absence(cli.db, cli.confirmed_no_order_or_fill, cli.venue_reference)
