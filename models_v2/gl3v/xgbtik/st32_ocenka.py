"""dev-оценка ступеней К10-Л2 (одиннадцать форм `ocenka.FORMS` — штатная `st9_ocenka.evaluate`): окно dev — даты прогноза 2017–2021, цель ≤ 31.12.2021 (файлы якорей ≥ 2022 не открываются).

  python3 -m models_v2.gl3v.xgbtik.st32_ocenka [--stupen A,B]

Пишет `docs/plany/xgb/tik/krug_10/OCENKA_dev_L2.csv` (ступень, h, форма, М17 dev, источник): готовые ступени К10-Л2 (у T27o_0 форма exp — dev опоры без деревьев); рядом — HAR-J K14 (форма exp) и прообразы
на старой опоре (`st27_ocenka.OLD`). Ступень без готовых ячеек пропускается с сообщением. Ничего позже 2021 не считается и не печатается.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime

from . import st9_ocenka, st14_forms, st32_stages as S
from .consts import DOC
from .st27_ocenka import OLD, best, harj_rows, old_rows

OUT = DOC / "krug_10" / "OCENKA_dev_L2.csv"


def stage_rows(stages: list) -> list:
    return [(s, h, form, v, "К10-Л2") for s, h, form, met, v in st9_ocenka.evaluate(stages) if met == "M17"]


def main(argv=None) -> None:
    S.register()
    st14_forms.enable()  # после register: он сбрасывает список форм
    ap = argparse.ArgumentParser()
    ap.add_argument("--stupen")
    a = ap.parse_args(argv)
    rows = stage_rows(a.stupen.split(",") if a.stupen else list(S.ST32)) + harj_rows() + [r for st, p in OLD.items() for r in old_rows(st, p)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stupen", "h", "forma", "M17_dev", "istochnik"])
        w.writerows((st, h, form, f"{v:.6f}", src) for st, h, form, v, *_, src in rows)
    print(f"{datetime.now():%d.%m.%Y %H:%M:%S} окно dev: записано {len(rows)} строк в {OUT}")
    for (st, h), (form, v) in sorted(best(rows).items(), key=lambda kv: (kv[0][1], kv[0][0])):
        print(f"{st:24s} h{h:<2d} {form:6s} {v:.4f}")


if __name__ == "__main__":
    main()
