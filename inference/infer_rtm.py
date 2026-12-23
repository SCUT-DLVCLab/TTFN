"""Evaluate TTFN on RTM."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataset.RTM_config import get_args
from main import main


if __name__ == "__main__":
    main(get_args(), "eval")
