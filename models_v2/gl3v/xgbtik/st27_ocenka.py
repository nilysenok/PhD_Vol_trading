"""dev-оценка ступеней К8-Л3 (одиннадцать форм `ocenka.FORMS`): окно dev — даты прогноза 2017–2021, цель ≤ 31.12.2021 (штатная `st9_ocenka.evaluate`; файлы якорей ≥ 2022 не открываются).

  python3 -m models_v2.gl3v.xgbtik.st27_ocenka [--stupen A,B]

Пишет `docs/plany/xgb/tik/krug_8/OCENKA_dev_L3.csv` (ступень, h, форма, М17 dev, источник): готовые ступени К8-Л3; рядом — HAR-J K14 (ряд копии HAR-J, форма exp; = T25k_0 в форме без поправок) и прообразы
на старой опоре из прежних файлов оценки (T12_18gp12 · krug_7/OCENKA_dev_L7, T12_20v100 · L6, T19u25 · L1). Ничего позже 2021 не считается и не печатается. Ступень без готовых ячеек пропускается с сообщением.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime

from . import st9_ocenka, st14_forms, st26_metrika as MK, st27_stages as S
from .consts import DOC, HORIZONS
from .st27_sverka import k14_dev

OUT = DOC / "krug_8" / "OCENKA_dev_L3.csv"
OLD = {"T12_18gp12": "krug_7/OCENKA_dev_L7.csv", "T12_20v100": "krug_7/OCENKA_dev_L6.csv", "T19u25": "krug_7/OCENKA_dev_L1.csv"}


def old_rows(stage: str, path: str) -> list:
    """(ступень, h, форма, М17 dev, источник) прообраза из прежнего файла оценки (форматы: stupen,h,forma,M17_dev и stupen,h,forma,metrika,znachenie)."""
    out = []
    with open(DOC / path, newline="") as f:
        for r in csv.DictReader(f):
            if r["stupen"] == stage and r.get("metrika", "M17") == "M17":
                out.append((stage + "_staraya", int(r["h"]), r["forma"], float(r.get("M17_dev") or r["znachenie"]), path))
    return out


def harj_rows() -> list:
    return [("HARJ_K14", h, "exp", k14_dev(h), "ряд K14 HAR-J (чтение)") for h in HORIZONS]


def best(rows: list) -> dict:
    """{(ступень, h): (форма, М17)} — лучшая (наименьшая) форма."""
    out = {}
    for st, h, form, v, *_ in rows:
        if (st, h) not in out or v < out[(st, h)][1]:
            out[(st, h)] = (form, v)
    return out


def main(argv=None) -> None:
    S.register()
    st14_forms.enable()  # после register: он сбрасывает список форм
    ap = argparse.ArgumentParser()
    ap.add_argument("--stupen")
    a = ap.parse_args(argv)
    new = [(st, h, form, v, "К8-Л3") for st, h, form, met, v in st9_ocenka.evaluate(a.stupen.split(",") if a.stupen else list(S.ORDER)) if met == "M17"]
    rows = new + harj_rows() + [r for st, p in OLD.items() for r in old_rows(st, p)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stupen", "h", "forma", "M17_dev", "istochnik"])
        w.writerows((st, h, form, f"{v:.6f}", src) for st, h, form, v, src in rows)
    print(f"{datetime.now():%d.%m.%Y %H:%M:%S} окно dev: записано {len(rows)} строк в {OUT}")
    for (st, h), (form, v) in sorted(best(rows).items(), key=lambda kv: (kv[0][1], kv[0][0])):
        print(f"{st:20s} h{h:<2d} {form:6s} {v:.4f}")


if __name__ == "__main__":
    main()
