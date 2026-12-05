"""ЕДИНАЯ команда dev-оценки для ВСЕХ ступеней (st2–st8, круги 3–6), одиннадцать форм (десять прежних + T2c45; обёртка над `st9_ocenka.evaluate`):

  python3 -m models_v2.gl3v.xgbtik.st14_ocenka [--stupen T18g_0,T18gp_0,T17o_0,...]

Регистрирует имена ступеней круга 6 (`st14_stages.register`, внутри — прежние), затем включает одиннадцать форм (`st14_forms`, ПОСЛЕ register: он сбрасывает список) и считает
так же, как `st11_ocenka` (окно dev: даты прогноза 2017–2021, t⁺ ≤ 31.12.2021; 2019 не выдаётся; файлы якорей ≥ 2022 не открываются). Без `--stupen` пишет общий
`OCENKA_dev_11form.csv`; с `--stupen` — `OCENKA_dev_11form_<ступени>.csv`. Прежние `OCENKA_dev*.csv` не меняются.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime

from . import st9_ocenka, st14_forms, st14_stages
from .consts import DOC, STAGES


def out_path(stupeni: str | None):
    name = "OCENKA_dev_11form.csv" if not stupeni else f"OCENKA_dev_11form_{stupeni.replace(',', '+')[:80]}.csv"
    return DOC / name


def main(argv=None) -> None:
    st14_stages.register()
    st14_forms.enable()  # после register: он сбрасывает список форм
    ap = argparse.ArgumentParser()
    ap.add_argument("--stupen")
    a = ap.parse_args(argv)
    res = st9_ocenka.evaluate(a.stupen.split(",") if a.stupen else list(STAGES))
    path = out_path(a.stupen)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stupen", "h", "forma", "metrika", "znachenie"])
        w.writerows(res)
    print(f"{datetime.now():%d.%m.%Y %H:%M:%S} окно dev: записано {len(res)} строк в {path}")
    for st, h, form, met, v in res:
        if met in ("M17", "D1", "M16_bez_IRAO"):
            print(f"{st:8s} h{h:<2d} {form:6s} {met:13s} {v:.4f}")


if __name__ == "__main__":
    main()
