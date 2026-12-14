"""Post hoc robustness check after reviewing recent tandem results. No re-fit."""

import sys
from pathlib import Path

from tranche90_windows import main

MORE = (("tandem", "one"), ("tandem", "brake"))
if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]), taskspec=MORE)
