"""Run both samples through the original allocation and cash journal."""

from pathlib import Path

from entry_study import simulate

if __name__ == "__main__":
    import sys

    src, bank, alts, out, *shots = map(Path, sys.argv[1:])
    if len(shots) > 1:
        raise ValueError("provide at most one depth slice")
    simulate(src, bank, out, alternatives=alts, depth=shots[0] if shots else None)
