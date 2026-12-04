"""ЕДИНАЯ команда dev-оценки для ВСЕХ ступеней (прежних и листов 2–6), пять форм exp / T2a / T2b / T2p / T2v:

  python3 -m models_v2.gl3v.xgbtik.st6_ocenka [--stupen T12_a,T6_5a,...]

Окно dev: даты прогноза 2017–2021, t⁺ ≤ 31.12.2021 (фильтр при чтении; файлы якорей ≥ 2022 не открываются; 2019 не выдаётся). Без `--stupen` пишет общий
`docs/plany/xgb/tik/OCENKA_dev_5form.csv` (все известные ступени); с `--stupen` — ОТДЕЛЬНЫЙ файл `OCENKA_dev_5form_<ступени>.csv`, общий не трогает.
Прежние `OCENKA_dev*.csv` не меняются. Ступень без готовых ячеек или без остатков Т2в пропускается с сообщением.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime

from . import ocenka, st6_stages as S
from .consts import DOC, STAGES


def out_path(stupeni: str | None):
    """Общий файл (без фильтра) или отдельный файл фильтра: общий csv dev фильтром не обрезается."""
    if not stupeni:
        return DOC / "OCENKA_dev_5form.csv"
    return DOC / f"OCENKA_dev_5form_{stupeni.replace(',', '+')[:80]}.csv"


def main(argv=None) -> None:
    S.register()
    ap = argparse.ArgumentParser()
    ap.add_argument("--stupen")
    a = ap.parse_args(argv)
    res = ocenka.evaluate(ocenka.DEV, a.stupen.split(",") if a.stupen else list(STAGES))
    path = out_path(a.stupen)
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
