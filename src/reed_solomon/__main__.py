"""
@package reed_solomon.__main__
@brief Entry point of `python -m reed_solomon`.
"""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
