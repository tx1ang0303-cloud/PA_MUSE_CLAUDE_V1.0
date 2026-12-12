"""Retrieve fixed OKX public trades and 400-level snapshots. No account operations."""

import json
import re
import urllib.parse
import urllib.request
from datetime import date

from archive import retrieve, utc
from compare import loadcsv


def indexed(s, d, book):
    name = archive_name(s, d, book)
    params = dict(
        module=4 if book else 1,
        instType="SWAP",
        instFamilyList=s + "-USDT",
        dateAggrType="daily",
        begin=utc(d),
        end=utc(d) + 86400000 - 1,
    )
    url = (
        "https://www.okx.com/api/v5/public/market-data-history?"
        + urllib.parse.urlencode(params)
    )
    data = json.loads(retrieve(url))
    for row in data["data"][0]["details"]:
        for item in row["groupDetails"]:
            if (
                item["filename"] == name
                and item["url"].startswith("https://static.okx.com/cdn/")
                and urllib.parse.urlparse(item["url"]).path.endswith("/" + name)
            ):
                return item["url"]
    raise ValueError("missing index " + name)


def archive_name(s, d, book):
    if not re.fullmatch("[A-Z0-9]+", s) or date.fromisoformat(d).isoformat() != d:
        raise ValueError("instrument or date")
    return (
        s
        + "-USDT-SWAP-"
        + ("L2orderbook-400lv-" + d + ".tar.gz" if book else "trades-" + d + ".zip")
    )


def tasks(sample):
    rows = loadcsv(sample)
    return list(
        dict.fromkeys(
            (r["symbol"], r["book_day" if book else "trades_day"], book)
            for r in rows
            for book in (False, True)
        )
    )
