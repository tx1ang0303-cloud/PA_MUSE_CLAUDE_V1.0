"""Independent books and fixed-entry pairs for the level study."""

import sys
from pathlib import Path

from retest77_run import main

if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]), lines=True)
