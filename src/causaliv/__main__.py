"""python -m causaliv demo — run one use case."""

from __future__ import annotations

import sys

from causaliv.suite.__main__ import main


if __name__ == "__main__":
    # default to finance run if no args
    argv = sys.argv[1:] or ["run", "--usecase", "generic_iv"]
    if argv[0] not in ("run", "info"):
        argv = ["run", "--usecase", argv[0], *argv[1:]]
    raise SystemExit(main(argv))
