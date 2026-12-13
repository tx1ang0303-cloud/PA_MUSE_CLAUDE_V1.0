"""Fixed comparison profiles for offline batch simulation only."""

from enum import Enum


class PaperSize(Enum):
    CURRENT = (25, 18)
    AMOUNT = (25, 36)
    RISK = (50, 18)
    BOTH = (50, 36)
    STRESS = (100, 36)

    @property
    def single(self):
        return self.value[0] / 10000

    @property
    def nominal(self):
        return self.value[1] / 100


def profile(budget):
    v = getattr(budget, "paper_size", PaperSize.CURRENT)
    if type(v) is not PaperSize:
        raise ValueError("Unknown offline sizing profile")
    return v
