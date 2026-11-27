"""T1 упрощение h = 5 (U5): запуск. python3 -W ignore -m models_v2.gl3v.t1c4.u5_run --reg | --full
--reg — регистрация пары (T1-U5-K6x0, h = 5, full) ДО расчёта (нужна карточка U5_CARD.md); --full — расчёт ряда full. Неизвестный флаг — отказ без записи."""
from __future__ import annotations

import sys
import warnings

from models_v2.gl3v.t1 import engine
from models_v2.gl3v.t1c4 import c4_runner as R, u5_engine as E

warnings.filterwarnings("ignore", message=".*matmul.*")
CARD = engine.ROOT / "docs/otchety/gl3v/T1/C4/U5_CARD.md"
CYC = R.Cycle(E.CYCLE, CARD, E, E.PFX, E.draws)
ITEM = "K6x0"


def main(argv: list) -> int:
    if not argv or any(a not in ("--reg", "--full") for a in argv):
        print("флаги: --reg | --full")
        return 2
    if "--reg" in argv:
        print("зарегистрировано новых пар:", sum(R.register(CYC, ITEM, h, "full", "select") for h in E.HS))
    if "--full" in argv:
        for h in E.HS:
            R.run(CYC, ITEM, h, "full")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
