import sys
from collections.abc import Sequence


def main(argv: Sequence[str]) -> int:
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
