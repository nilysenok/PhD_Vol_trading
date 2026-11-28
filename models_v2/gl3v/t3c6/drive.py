"""T3, цикл 6: расчёт одной ступени целиком (3 зерна + среднее, если есть): `drive <dev|full> <ступень>`. Регистрация обязана быть."""
from __future__ import annotations

import sys
import time

from models_v2.gl3v.t3c6 import fit


def main(a: list) -> int:
    if len(a) != 2 or a[0] not in ("dev", "full") or a[1] not in fit.STEP:
        print(__doc__)
        return 2
    scope, st = a
    for s in fit.SEEDS:
        t = time.time()
        fit.run_series(st, s, scope)
        print(f"{st} s{s} {scope}: {time.time() - t:.0f} с", flush=True)
    if fit.STEP[st][1]:
        fit.geo_avg(st, scope)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
