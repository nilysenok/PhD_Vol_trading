"""ЕДИНАЯ команда dev-оценки для ВСЕХ ступеней st2–st8, восемь форм exp / T2a / T2b / T2p / T2v / T2c30 / T2c35 / T2c40:

  python3 -m models_v2.gl3v.xgbtik.st9_ocenka [--stupen T12_13_a,T6_13_a,...]

Окно dev: даты прогноза 2017–2021, t⁺ ≤ 31.12.2021 (фильтр при чтении; файлы якорей ≥ 2022 не открываются; 2019 не выдаётся). Без `--stupen` пишет общий
`docs/plany/xgb/tik/OCENKA_dev_8form.csv`; с `--stupen` — отдельный `OCENKA_dev_8form_<ступени>.csv`. Прежние `OCENKA_dev*.csv` не меняются.
Ступень без готовых ячеек пропускается с сообщением; ступень без остатков Т2в считается остальными семью формами (в отличие от st6_ocenka, где она пропускалась целиком).
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime

from . import ocenka, st8_stages, st9_forms
from .consts import CELLS, DOC, HORIZONS, STAGES


def out_path(stupeni: str | None):
    name = "OCENKA_dev_8form.csv" if not stupeni else f"OCENKA_dev_8form_{stupeni.replace(',', '+')[:80]}.csv"
    return DOC / name


def evaluate(stages: list, root=CELLS) -> list:
    """Как `ocenka.evaluate` (окно dev), но ступень без остатков Т2в не пропускается: считаются остальные семь форм, T2v — без строк."""
    res = []
    for st in stages:
        for h in HORIZONS:
            rows = ocenka.read_stage(st, h, ocenka.DEV["years"], ocenka.DEV["tmax"], root, strict=False)
            if rows is None:
                print(f"{st} h{h}: ячейки не готовы, пропуск")
                continue
            full, forms = ocenka.FORMS, [f for f in ocenka.FORMS if f != "T2v" or "s2_v" in rows]
            ocenka.FORMS = tuple(forms)
            try:
                res += [(st, h) + r for r in ocenka.metrics(rows, ocenka.DEV)]
            finally:
                ocenka.FORMS = full
    return res


def main(argv=None) -> None:
    st8_stages.register()
    st9_forms.enable()  # после register: он сбрасывает список форм до пяти
    ap = argparse.ArgumentParser()
    ap.add_argument("--stupen")
    a = ap.parse_args(argv)
    res = evaluate(a.stupen.split(",") if a.stupen else list(STAGES))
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
