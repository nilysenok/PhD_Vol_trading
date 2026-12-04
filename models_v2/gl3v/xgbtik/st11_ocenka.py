"""ЕДИНАЯ команда dev-оценки для ВСЕХ ступеней (st2–st8, круги 3 и 4 — Т15, Т16), десять форм exp / T2a / T2b / T2p / T2v / T2c15 / T2c20 / T2c30 / T2c35 / T2c40:

  python3 -m models_v2.gl3v.xgbtik.st11_ocenka [--stupen T16q_0,T16s_0,T16r_0,T15_0,...]

Регистрирует имена ступеней круга 4 и включает десять форм (`st11_forms`, ПОСЛЕ register), затем считает так же, как `st9_ocenka` (окно dev: даты прогноза 2017–2021,
t⁺ ≤ 31.12.2021; 2019 не выдаётся; файлы якорей ≥ 2022 не открываются). Без `--stupen` пишет общий `OCENKA_dev_10form.csv`; с `--stupen` — отдельный
`OCENKA_dev_10form_<ступени>.csv`. Прежние `OCENKA_dev*.csv` не меняются.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime

from . import st9_ocenka, st11_forms, st11_stages
from .consts import DOC, STAGES


def out_path(stupeni: str | None):
    name = "OCENKA_dev_10form.csv" if not stupeni else f"OCENKA_dev_10form_{stupeni.replace(',', '+')[:80]}.csv"
    return DOC / name


def main(argv=None) -> None:
    st11_stages.register()
    st11_forms.enable()  # после register: он сбрасывает список форм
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
