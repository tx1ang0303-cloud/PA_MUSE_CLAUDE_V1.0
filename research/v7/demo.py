"""A synthetic, disconnected readback demonstration."""

from dataclasses import replace
from protection import ProtectionBook, Snapshot, Stop


def main():
    book = ProtectionBook(":memory:")
    for side, initial, quotes in [("long", "98", (99, 101, 104, 103)), ("short", "102", (101, 99, 96, 97))]:
        snapshot = Snapshot("paper", "DEMO", side, "first", 1, "manual", "1", "100", "100", "0.1", initial,
                            complete=True)
        for sequence, mark in enumerate(quotes, 1):
            snapshot = replace(snapshot, mark=str(mark), sequence=sequence)
            decision = book.observe(snapshot)
            print(side, "mark", mark, "=>", decision.action, decision.price, decision.reason)
            if decision.action.startswith("PLAN_"):
                order = Stop("guard", decision.ref, decision.price, decision.units, verified=True)
                snapshot = replace(snapshot, stops=(order,))
    book.close()


if __name__ == "__main__":
    main()

