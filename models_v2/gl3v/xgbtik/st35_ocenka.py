"""dev-оценка ступеней К11-Л2 (одиннадцать форм `ocenka.FORMS` — штатная `st9_ocenka.evaluate`): окно dev — даты прогноза 2017–2021, цель ≤ 31.12.2021 (файлы якорей ≥ 2022 не открываются).

  python3 -m models_v2.gl3v.xgbtik.st35_ocenka [--stupen A,B]

Пишет `docs/plany/xgb/tik/krug_11/OCENKA_dev_L2.csv` (ступень, h, форма, М17 dev, источник): готовые ступени К11-Л2 (у T28o_0 форма exp — dev опоры без деревьев); рядом — HAR-J K14 (форма exp) и
готовые ступени круга 10 на `st` (`T12_27st12`, `T12_27stv100`, `T27stu25`) из `krug_10/OCENKA_dev_L2.csv`. Печатает сводку (не шире 60 знаков): для каждой опоры и h — dev опоры без деревьев в лучшей по dev форме,
лучшая по dev пара «общие деревья» (T28ov{u}) и пара «деревья своей бумаги» (T28ob{u}): ступень, форма, dev. Лучшая форма и доля выбраны на тех же dev-данных: потолок. Ничего позже 2021 не считается и не печатается.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime

from . import st9_ocenka, st14_forms, st35_opora as OP, st35_stages as S
from .consts import DOC, HORIZONS
from .st27_ocenka import best, harj_rows, old_rows

OUT = DOC / "krug_11" / "OCENKA_dev_L2.csv"
K10 = {"T12_27st12": "krug_10/OCENKA_dev_L2.csv", "T12_27stv100": "krug_10/OCENKA_dev_L2.csv", "T27stu25": "krug_10/OCENKA_dev_L2.csv"}


def stage_rows(stages: list) -> list:
    return [(s, h, form, v, "К11-Л2") for s, h, form, met, v in st9_ocenka.evaluate(stages) if met == "M17"]


def best_of(b: dict, o: str, fam: str, h: int):
    """Лучшая по dev (ступень, форма, М17) среди T28o{fam}{u}; None, если ступени не оценены."""
    c = [(st, *b[(st, h)]) for st in S.family_names(o, fam) if (st, h) in b]
    return min(c, key=lambda r: r[2]) if c else None


def svodka(rows: list) -> list:
    """Строки сводки (ширина ≤ 60): по опоре и h — опора без деревьев, лучшие общие деревья и лучшая своя бумага (ступень, форма, dev)."""
    b, out = best(rows), []
    for o in OP.NAMES:
        for h in HORIZONS:
            z = b.get((f"T28{o}_0", h))
            if z is None:
                continue
            out.append(f"{o} h{h}: опора {z[1]:.4f} ({z[0]})")
            for fam, name in (("v", "общие"), ("b", "своя")):
                r = best_of(b, o, fam, h) if o in OP.TREES else None
                if r:
                    out.append(f"  {name:5s} {r[0][len('T28' + o):]:5s} {r[1]:5s} {r[2]:.4f}")
    return out


def main(argv=None) -> None:
    S.register()
    st14_forms.enable()  # после register: он сбрасывает список форм
    ap = argparse.ArgumentParser()
    ap.add_argument("--stupen")
    a = ap.parse_args(argv)
    stages = a.stupen.split(",") if a.stupen else [s for o in OP.NAMES for s in S.stages_of_opora(o, o in OP.TREES)]
    rows = stage_rows(stages) + harj_rows() + [r for st, p in K10.items() for r in old_rows(st, p)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stupen", "h", "forma", "M17_dev", "istochnik"])
        w.writerows((st, h, form, f"{v:.6f}", src) for st, h, form, v, src in rows)
    print(f"{datetime.now():%d.%m.%Y %H:%M:%S} окно dev: записано {len(rows)} строк в {OUT}")
    print("\n".join(svodka(rows)))


if __name__ == "__main__":
    main()
