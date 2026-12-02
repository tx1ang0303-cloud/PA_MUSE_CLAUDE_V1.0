"""Replay the fee-adjusted, range-only research candidate from OHLCV. No account calls."""
import argparse
import csv
import hashlib
import json
import sys
from dataclasses import fields
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent


def instant(value):
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise argparse.ArgumentTypeError("Include the UTC offset in timestamps")
    return int(parsed.timestamp() * 1000)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True, type=Path, help="Repository with handoff patch applied")
    ap.add_argument("--data", type=Path, default=HERE / "consolidated_history")
    ap.add_argument("--meta", type=Path, default=HERE / "instrument_ticks.json")
    ap.add_argument("--out", required=True, type=Path, help="Output directory for tickets, fills and summaries")
    ap.add_argument("--start", type=instant, default=instant("2026-11-23T09:35+08:00"))
    ap.add_argument("--end", type=instant, default=instant("2026-12-02T09:40+08:00"))
    ap.add_argument("--split", type=instant, default=instant("2026-11-27T14:40+08:00"))
    ap.add_argument("--extension-after", type=instant, default=instant("2026-12-01T19:45+08:00"))
    ap.add_argument("--tz-wheel-dir", type=Path, help="Optional offline tzdata wheel directory")
    args = ap.parse_args()
    if not args.start < args.split < args.end:
        ap.error("The split must be inside the replay interval")

    sys.path[:0] = [str(HERE / "portfolio"), str(HERE / "range"), str(HERE.parent / "replay" / "range")]
    import experiment
    import portfolio_replay as portfolio

    replay = experiment.r
    replay.DATA = args.data.resolve()
    replay.META = args.meta.resolve()
    experiment.ARMS = ("net_rr",)
    experiment.BPS = (0, 2, 5)
    args.out.mkdir(exist_ok=True, parents=True)
    rows = []
    symbols = replay.CRYPTO + replay.STOCK
    inputs = {args.meta.name: hashlib.sha256(args.meta.read_bytes()).hexdigest()}
    for symbol in symbols:
        candle_file = args.data / f"{symbol}-USDT-SWAP_5m.jsonl.gz"
        inputs[candle_file.name] = hashlib.sha256(candle_file.read_bytes()).hexdigest()
        candles = replay.load_rows(symbol)
        if len(candles) < 211 or candles[209][0] + replay.MS >= args.start or candles[-1][0] + replay.MS < args.end:
            raise ValueError(f"{symbol}: OHLCV must cover the selected period and indicator warmup")
        _, tickets = experiment.one((symbol, args.start, args.end))
        rows.extend(tickets)

    ticket_path = args.out / "tickets.csv"
    columns = [f.name for f in fields(replay.Ticket)] + ["arm", "bps", "weight"]
    with ticket_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    results = {}
    for bps in experiment.BPS:
        for leverage in (5, 10, 20):
            accepted = portfolio.read_tickets(ticket_path, "range", "structure", 100000, [],
                                              args.start, args.end, "net_rr", bps)
            acct = portfolio.play(accepted, portfolio.Book("range_only_net_rr", leverage))
            stats = acct.stats(args.split, args.extension_after)
            name = f"cost{bps}_lever{leverage}"
            results[name] = stats
            if acct.fills:
                with (args.out / (name + "_fills.csv")).open("w", encoding="utf-8", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(acct.fills[0]))
                    writer.writeheader()
                    writer.writerows(acct.fills)
            print(name, stats["total"])
    (args.out / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    metadata = {"symbols": symbols, "start_ms": args.start, "end_ms": args.end,
                "split_ms": args.split, "extension_after_ms": args.extension_after,
                "additional_round_trip_bps": list(experiment.BPS), "initial_usdt": portfolio.BASE,
                "inputs_sha256": inputs, "exit_model": "full TP1 or structural stop, with stock session exits"}
    (args.out / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
