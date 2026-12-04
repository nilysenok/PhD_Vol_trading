"""CLI: `--write` (пишет DEFEKT/), `--check` (пересборка и сверка, без записи). Иное — отказ."""
from __future__ import annotations

import sys

from . import run


def main(argv: list) -> int:
    if argv == ["--write"]:
        r = run.write()
        print(r["pravilo"].splitlines()[0])
        return 0
    if argv == ["--check"]:
        bad = run.check()
        print("ok" if not bad else "расхождения: " + ", ".join(bad))
        return 1 if bad else 0
    print("Использование: python3 -m models_v2.gl3v.harj_defekt --write | --check", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
