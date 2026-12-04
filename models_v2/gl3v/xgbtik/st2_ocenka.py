"""Оценка новых ступеней на dev (t⁺ ≤ 31.12.2021): `python3 -m models_v2.gl3v.xgbtik.st2_ocenka [--stupen T7,T6a,...]`.

Тонкая обёртка над `ocenka.evaluate`: регистрирует имена ступеней в процессе и пишет `OCENKA_dev_st2.csv` (прежний `OCENKA_dev.csv`
не трогается). Окна full и 2019 здесь не открываются — только `otchet_run --otkryt` (обёртка `st2_otchet`) по команде владельца.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime

from . import ocenka, st2_stages as S
from .consts import DOC


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stupen", default=",".join(S.ST2))
    a = ap.parse_args(argv)
    S.register()
    res = ocenka.evaluate(ocenka.DEV, a.stupen.split(","))
    path = DOC / "OCENKA_dev_st2.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stupen", "h", "forma", "metrika", "znachenie"])
        w.writerows(res)
    print(f"{datetime.now():%d.%m.%Y %H:%M:%S} окно dev: записано {len(res)} строк в {path}")
    for st, h, form, met, v in res:
        if met in ("M17", "D1", "M16_bez_IRAO"):
            print(f"{st:6s} h{h:<2d} {form:4s} {met:13s} {v:.4f}")


if __name__ == "__main__":
    main()
