"""The command line shared by the `make lint` project-file tools."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path


def parse_root(prog: str, argv: Sequence[str]) -> Path:
    parser = argparse.ArgumentParser(prog=prog)
    parser.add_argument("--root", type=Path, required=True)
    root: Path = parser.parse_args(argv).root
    return root.resolve()


def report(violations: Sequence[str]) -> int:
    for violation in violations:
        print(violation, file=sys.stderr)
    return 1 if violations else 0
