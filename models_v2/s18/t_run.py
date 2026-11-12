"""S-T-RUN (Ж-262; `S_T_SPEC.md`, разд. 11.2): запуск `t_walk.run` для рядов N1.6, только при ключах `S.T.C0` (c0 истинно) и `S.T.registered`.
Запуск: `python3 -W ignore -m models_v2.s18.t_run --run rckt|rcktp|rckts|rckt0|rcdt|all`; время каждого ряда печатается; ряд дольше 5 мин — стоп-правило разд. 12.2 (доклад дирижёру)."""
from __future__ import annotations

import torch  # noqa: I001  (класс № 152: torch первым, потоки = 1)
import json
import sys
import time

from models_v2.s18 import t_reg as TR
from models_v2.s18 import t_walk as TW

torch.set_num_threads(1)
STOP_S = 300.0


def gate() -> None:
    cp = json.loads(TR.CKPT.read_text(encoding="utf-8"))
    if not (cp.get(TR.C0KEY) or {}).get("c0") is True:
        raise SystemExit("%s: c0 не истинно — прогон отказан" % TR.C0KEY)
    if not isinstance(cp.get(TR.KEY), dict) or cp[TR.KEY].get("c0") is not True:
        raise SystemExit("нет ключа %s — прогон отказан (реестр до прогноза)" % TR.KEY)
    bad = TR.check()
    if bad:
        raise SystemExit("t_reg --check: " + "; ".join(bad))


def run_all(vs) -> dict:
    gate()
    times = {}
    for v in vs:
        t0 = time.time()
        n = len(TW.run(v))
        times[v] = time.time() - t0
        print("%s: %d строк, %.0f с" % (v, n, times[v]), flush=True)
        if times[v] > STOP_S:
            raise SystemExit("%s: %.0f с > 300 с — стоп-правило разд. 12.2, доклад дирижёру" % (v, times[v]))
    return times


if __name__ == "__main__":
    if "--run" not in sys.argv:
        raise SystemExit("укажите --run rckt|rcktp|rckts|rckt0|rcdt|all")
    a = sys.argv[sys.argv.index("--run") + 1]
    if a != "all" and a not in TR.OUT:
        raise SystemExit("неизвестный ряд %s" % a)
    run_all(TR.OUT if a == "all" else (a,))
