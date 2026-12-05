"""dev-оценка ступеней листа Л6 круга 7 (Т20в): одиннадцать форм, окно dev (даты прогноза 2017–2021, t⁺ ≤ 31.12.2021; 2019 не выдаётся, файлы якорей ≥ 2022 не открываются).

  python3 -m models_v2.gl3v.xgbtik.st20_ocenka [--stupen T12_20v100,T12_20v10,...]

Как `st17_ocenka` (регистрация ступеней ПЕРЕД включением одиннадцати форм): пишет только М17 dev в `docs/plany/xgb/tik/krug_7/OCENKA_dev_L6.csv` (ступень, h, форма, М17 dev).
С `--stupen` файл дополняется строками названных ступеней (остальные строки сохраняются); h1 не считается («ячейки не готовы, пропуск»).
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime

from . import st9_ocenka, st14_forms, st20_stages
from .consts import DOC

OUT = DOC / "krug_7" / "OCENKA_dev_L6.csv"


def rows_m17(res: list) -> list:
    """Из строк `evaluate` — только (ступень, h, форма, значение) метрики М17."""
    return [(st, h, form, v) for st, h, form, met, v in res if met == "M17"]


def merged(old: list, new: list) -> list:
    """Строки файла: сначала старые ступени, не названные в new, затем new; порядок ступеней — как в `st20_stages.ORDER`."""
    names = {r[0] for r in new}
    rows = [r for r in old if r[0] not in names] + list(new)
    return sorted(rows, key=lambda r: st20_stages.ORDER.index(r[0]))


def read_old() -> list:
    if not OUT.exists():
        return []
    with open(OUT, newline="") as f:
        return [(r["stupen"], int(r["h"]), r["forma"], float(r["M17_dev"])) for r in csv.DictReader(f)]


def main(argv=None) -> None:
    st20_stages.register()
    st14_forms.enable()  # после register: он сбрасывает список форм
    ap = argparse.ArgumentParser()
    ap.add_argument("--stupen")
    a = ap.parse_args(argv)
    new = rows_m17(st9_ocenka.evaluate(a.stupen.split(",") if a.stupen else list(st20_stages.ORDER)))
    rows = merged(read_old(), new) if a.stupen else new
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stupen", "h", "forma", "M17_dev"])
        w.writerows((st, h, form, f"{v:.6f}") for st, h, form, v in rows)
    print(f"{datetime.now():%d.%m.%Y %H:%M:%S} окно dev: записано {len(rows)} строк в {OUT}")
    for st, h, form, v in new:
        print(f"{st:10s} h{h:<2d} {form:6s} {v:.4f}")


if __name__ == "__main__":
    main()
