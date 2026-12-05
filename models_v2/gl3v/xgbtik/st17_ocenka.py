"""dev-оценка ступеней листа Л3 круга 7 (Т20г, Т20м, Т20мс): одиннадцать форм, окно dev (даты прогноза 2017–2021, t⁺ ≤ 31.12.2021; 2019 не выдаётся, файлы якорей ≥ 2022 не открываются).

  python3 -m models_v2.gl3v.xgbtik.st17_ocenka [--stupen T12_20g,T12_20m,...]

Как `st14_ocenka` (регистрация ступеней ПЕРЕД включением одиннадцати форм), но пишет только М17 dev: `docs/plany/xgb/tik/krug_7/OCENKA_dev_L3.csv` (ступень, h, форма, М17 dev).
Горизонт h1 у ступеней листа не считается (в `evaluate` — «ячейки не готовы, пропуск»). Для Т20мс форма Т2в — по остаткам ансамбля (см. `st17_cell`).
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime

from . import st9_ocenka, st14_forms, st17_stages
from .consts import DOC

OUT = DOC / "krug_7" / "OCENKA_dev_L3.csv"


def rows_m17(res: list) -> list:
    """Из строк `evaluate` — только (ступень, h, форма, значение) метрики М17."""
    return [(st, h, form, v) for st, h, form, met, v in res if met == "M17"]


def main(argv=None) -> None:
    st17_stages.register()
    st14_forms.enable()  # после register: он сбрасывает список форм
    ap = argparse.ArgumentParser()
    ap.add_argument("--stupen")
    a = ap.parse_args(argv)
    rows = rows_m17(st9_ocenka.evaluate(a.stupen.split(",") if a.stupen else list(st17_stages.ORDER)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stupen", "h", "forma", "M17_dev"])
        w.writerows((st, h, form, f"{v:.6f}") for st, h, form, v in rows)
    print(f"{datetime.now():%d.%m.%Y %H:%M:%S} окно dev: записано {len(rows)} строк в {OUT}")
    for st, h, form, v in rows:
        print(f"{st:9s} h{h:<2d} {form:6s} {v:.4f}")


if __name__ == "__main__":
    main()
