"""CLI Р11-CYC (проверки только читают): --inputs-check, --repro-check, --c11c13-check, --reasons-check, --abl-check, --verify-check."""
from __future__ import annotations

import sys

from . import inputs
from .src import CycError, Src


def _inputs(src: Src) -> int:
    bad, line = inputs.check(src)
    print(line)
    for b in bad:
        print("  ", b)
    return 1 if bad else 0


def main(argv: list) -> int:
    from . import checks

    cmds = {"--inputs-check": _inputs, "--repro-check": checks.repro, "--c11c13-check": checks.c11c13,
            "--reasons-check": checks.reasons, "--abl-check": checks.abl, "--verify-check": checks.verify}
    if len(argv) != 1 or argv[0] not in cmds:
        print("использование: python3 -m models_v2.gl3v.t4cyc.run " + " | ".join(cmds))
        return 2
    try:
        return cmds[argv[0]](Src())
    except CycError as e:
        print(f"ОТКАЗ: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
