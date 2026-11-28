"""Р5-SLOZH: измерение времени там, где автор модели его не записал (толкование (88)): переобучение шага 2021 на одной бумаге (SBER) при `threads = 1`.

Сейчас — HAR-J h22 (точная версия `T1-FULL-FINAL`): измеритель `t1s2.s2_tables.time_exact` (как для h1 и h5 в `T1/S2/timing.json`). Вычисление, не выбор: QLIKE не считается.
CLI: `--measure` пишет `STAT/SLOZH2_TIME.json` (медиана 15 повторов, мс). Генератор `slozhnost2` читает файл; `--check` время не измеряет.
"""
from __future__ import annotations

import json
import sys

from .series import STAT

OUT = STAT / "SLOZH2_TIME.json"


def measure() -> dict:
    from models_v2.gl3v.t1s2 import s2_calc as C, s2_tables as TB  # noqa: PLC0415  (тяжёлые импорты — только при измерении)

    r = TB.time_exact(C.panel("dev"), 22)
    return {"threads": TB.THREADS, "reps": TB.REPS, "ticker": TB.TICK, "step": 2021, "rows": {"h22.exact": r},
            "scope": "одно обучение шага 2021 и прогноз его теста; одна бумага SBER; медиана повторов, мс"}


def main(argv: list) -> int:
    if argv != ["--measure"]:
        print("usage: slozhnost2_time --measure", file=sys.stderr)
        return 2
    OUT.write_text(json.dumps(measure(), ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"записано {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
