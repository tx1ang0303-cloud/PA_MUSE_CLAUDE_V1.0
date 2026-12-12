"""Control only the isolated research observer. No credentials or trading operations."""

import argparse
import hashlib
import json
import sqlite3
import sys
import uuid
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from structure import Bar, evaluate


def database(folder, create=False):
    path = Path(folder).resolve() / "pa_next_1.sqlite3"
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb"):
            pass
    connection = sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=3)
    try:
        if create:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                connection.execute(
                    "CREATE TABLE control(slot INTEGER PRIMARY KEY CHECK(slot=1), observing INTEGER NOT NULL CHECK(observing IN (0,1)), token TEXT NOT NULL)"
                )
                connection.execute(
                    "INSERT INTO control VALUES(1,0,?)", (uuid.uuid4().hex,)
                )
                connection.execute(
                    "CREATE TABLE events(event_key TEXT PRIMARY KEY, snapshot TEXT NOT NULL)"
                )
                connection.execute(
                    "CREATE TABLE scans(market TEXT, symbol TEXT, bar_end INTEGER, reason TEXT, digest TEXT NOT NULL, PRIMARY KEY(market,symbol,bar_end))"
                )
        if (
            connection.execute("SELECT count(*) FROM control WHERE slot=1").fetchone()[
                0
            ]
            != 1
        ):
            raise ValueError("missing observer state")
        return connection
    except BaseException:
        connection.close()
        raise


def change(connection, operation):
    if operation not in ("observe", "rollback"):
        raise ValueError("unknown observer mode")
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            "UPDATE control SET observing=?, token=? WHERE slot=1",
            (int(operation == "observe"), uuid.uuid4().hex),
        )


def token(connection):
    enabled, value = connection.execute(
        "SELECT observing,token FROM control WHERE slot=1"
    ).fetchone()
    return value if enabled == 1 and type(value) is str and len(value) == 32 else None


def record(connection, expected, market, symbol, end, result, digest):
    event, reason = result
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        if expected is None or token(connection) != expected:
            return "observer_stopped"
        latest = connection.execute(
            "SELECT max(bar_end) FROM scans WHERE market=? AND symbol=?",
            (market, symbol),
        ).fetchone()[0]
        if latest is not None and end <= latest:
            prior = connection.execute(
                "SELECT digest FROM scans WHERE market=? AND symbol=? AND bar_end=?",
                (market, symbol, end),
            ).fetchone()
            if prior and prior[0] != digest:
                connection.execute(
                    "UPDATE control SET observing=0,token=? WHERE slot=1",
                    (uuid.uuid4().hex,),
                )
                return "revision_conflict_stopped"
            return "duplicate_or_old"
        if event is not None:
            if (event.symbol, event.market, event.end) != (symbol, market, end):
                raise ValueError("event identity mismatch")
            cursor = connection.execute(
                "INSERT OR IGNORE INTO events VALUES(?,?)",
                (event.key, json.dumps(asdict(event), allow_nan=False)),
            )
            if not cursor.rowcount:
                reason = "duplicate_wave_attempt"
        connection.execute(
            "INSERT INTO scans VALUES(?,?,?,?,?)", (market, symbol, end, reason, digest)
        )
    return reason


def inspect_packet(db, expected, packet):
    allowed = {"symbol", "market", "bars", "tick", "now", "session", "history"}
    if (
        type(packet) is not dict
        or set(packet) - allowed
        or type(packet.get("bars")) is not list
    ):
        raise ValueError("invalid packet")
    if len(packet["bars"]) != 48:
        raise ValueError("expected 48 closed bars")
    bars = [Bar(**row) for row in packet["bars"]]
    symbol, market = packet["symbol"], packet["market"]
    result = evaluate(
        symbol,
        market,
        bars,
        packet["tick"],
        packet["now"],
        session=packet.get("session"),
        history=packet.get("history"),
    )
    if result[1] in (
        "invalid_input",
        "invalid_history",
        "stale_or_future",
        "unknown_session",
        "incomplete_session",
        "discontinuous",
        "outside_session",
    ):
        return {"reason": result[1], "recorded": False}
    payload = {k: v for k, v in packet.items() if k != "now"}
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    reason = record(db, expected, market, symbol, bars[-1].end, result, digest)
    return {
        "reason": reason,
        "recorded": reason == result[1],
        "paper": asdict(result[0]) if result[0] and reason == "watch_trigger" else None,
    }


def hourly(db):
    return [
        {
            "hour_utc": hour,
            "market": market,
            "scans": scans,
            "plans": plans,
            "real_fills": None,
        }
        for hour, market, scans, plans in db.execute("""
             SELECT bar_end/3600*3600,market,count(*),sum(reason='watch_trigger')
             FROM scans GROUP BY 1,2 ORDER BY 1,2""")
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "operation", choices=("init", "observe", "rollback", "status", "scan", "hourly")
    )
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    op = args.operation
    with closing(database(args.folder, op == "init")) as db:
        if op in ("observe", "rollback"):
            change(db, op)
        lease = token(db)
        if op == "scan":
            if not lease:
                raise ValueError("observer stopped")
            for line in sys.stdin:
                inspected = inspect_packet(db, lease, json.loads(line))
                print(json.dumps(inspected, allow_nan=False), flush=True)
                if inspected["reason"] in (
                    "revision_conflict_stopped",
                    "observer_stopped",
                ):
                    sys.exit(2)
        elif op == "hourly":
            print(json.dumps(hourly(db)))
        else:
            print(
                json.dumps(
                    {
                        "observing": bool(lease),
                        "orders_enabled": False,
                        "plans": db.execute("SELECT count(*) FROM events").fetchone()[
                            0
                        ],
                    }
                )
            )


if __name__ == "__main__":
    try:
        main()
    except (
        ArithmeticError,
        ValueError,
        TypeError,
        KeyError,
        OSError,
        sqlite3.Error,
    ) as exc:
        sys.exit("Observer stopped, check packet/state: " + type(exc).__name__)
