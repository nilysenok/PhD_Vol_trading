"""T3, цикл 9: расчёт одной ступени целиком: `drive <dev|full> <ступень>` (3 зерна + среднее) или `drive control <ступень>` (контроль к2, dev). Регистрация обязана быть."""
from __future__ import annotations

import sys
import time

from models_v2.gl3v.t3c9 import fit


def main(a: list) -> int:
    if len(a) == 2 and a[0] == "control" and a[1] in fit.STEP:
        t = time.time()
        fit.run_control(a[1])
        print(f"{a[1]} control: {time.time() - t:.0f} с", flush=True)
        return 0
    if len(a) != 2 or a[0] not in ("dev", "full") or a[1] not in fit.STEP:
        print(__doc__)
        return 2
    scope, st = a
    for s in fit.SEEDS:
        t = time.time()
        fit.run_series(st, s, scope)
        print(f"{st} s{s} {scope}: {time.time() - t:.0f} с", flush=True)
    fit.geo_avg(st, scope)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
