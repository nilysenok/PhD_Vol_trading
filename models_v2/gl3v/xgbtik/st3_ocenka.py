"""ЕДИНАЯ команда dev-оценки для любых ступеней (прежних и новых), четыре формы exp / T2a / T2b / T2p:

  python3 -m models_v2.gl3v.xgbtik.st3_ocenka [--stupen T1,T3a,T4a_2,...]   (по умолчанию — все известные ступени)

Окно dev: даты прогноза 2017–2021 и t⁺ ≤ 31.12.2021 (фильтр при чтении; файлы якорей ≥ 2022 не открываются; 2019 не выдаётся).
Пишет `docs/plany/xgb/tik/OCENKA_dev_4formy.csv` (прежние `OCENKA_dev*.csv` не трогает). Неготовые ступени пропускаются с сообщением.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime

from . import ocenka, st3_forms, st3_stages as S
from .consts import DOC, STAGES


def main(argv=None) -> None:
    S.register()
    st3_forms.enable()
    ap = argparse.ArgumentParser()
    ap.add_argument("--stupen", default=",".join(STAGES))
    a = ap.parse_args(argv)
    res = ocenka.evaluate(ocenka.DEV, a.stupen.split(","))
    path = DOC / "OCENKA_dev_4formy.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stupen", "h", "forma", "metrika", "znachenie"])
        w.writerows(res)
    print(f"{datetime.now():%d.%m.%Y %H:%M:%S} окно dev: записано {len(res)} строк в {path}")
    for st, h, form, met, v in res:
        if met in ("M17", "D1", "M16_bez_IRAO"):
            print(f"{st:8s} h{h:<2d} {form:4s} {met:13s} {v:.4f}")


if __name__ == "__main__":
    main()
