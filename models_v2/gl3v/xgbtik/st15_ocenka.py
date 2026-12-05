"""dev-оценка листа Л1 (Т19у, Т19о): `python3 -m models_v2.gl3v.xgbtik.st15_ocenka`.

Окно dev: даты прогноза 2017–2021, цель t⁺ ≤ 31.12.2021 (фильтр при чтении, `ocenka.read_stage`); файлы якорей ≥ 2022 не открываются, 2019 не выдаётся; на full ничего не считается.
Одиннадцать форм (`st14_forms`). Пишет `docs/plany/xgb/tik/krug_7/OCENKA_dev_L1.csv` (ступень, h, форма, М17 dev) по пяти ступеням листа; опорные ступени (T12_18gp12, T18gp_0)
считаются тем же кодом и печатаются рядом, в файл не пишутся. Формы Т2в: остатки Т2в — файлы `ostatki/` (у Т19о — от √(1 − w)·остатков, см. `st15_cell`).
"""
from __future__ import annotations

import csv
from datetime import datetime

from . import st9_ocenka, st14_forms, st15_stages as S
from .consts import DOC

OUT = DOC / "krug_7" / "OCENKA_dev_L1.csv"
REFS = (S.SOURCE, S.ZERO)


def m17_rows(stages) -> list:
    """(ступень, h, форма, М17 dev) — строки метрики M17 общей функции оценки."""
    return [(st, h, form, v) for st, h, form, met, v in st9_ocenka.evaluate(list(stages)) if met == "M17"]


def main(argv=None) -> None:
    S.register()
    st14_forms.enable()  # после register: он сбрасывает список форм
    mine, refs = m17_rows(S.ORDER), m17_rows(REFS)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stupen", "h", "forma", "M17_dev"])
        w.writerows([(st, h, form, f"{v:.6f}") for st, h, form, v in mine])
    print(f"{datetime.now():%d.%m.%Y %H:%M:%S} окно dev: записано {len(mine)} строк в {OUT}")
    for st, h, form, v in refs + mine:
        print(f"{st:11s} h{h:<2d} {form:6s} M17_dev {v:.4f}")


if __name__ == "__main__":
    main()
