"""Only supplementary arms. The control is in the main daily replay."""

import sys
from pathlib import Path

from retest77_line import ARMS, check
from retest77_windows import main

if __name__ == "__main__":
    check()
    main(*map(Path, sys.argv[1:]), arms=ARMS[1:])
