"""Лист ИТ-Л1: команды сравнения версии XGBoost по тикерам с HAR-J K14.

  OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.xgbtik.st37_run --write    # считает и пишет файлы `docs/plany/xgb/tik/itog_x026/{SRAVNENIE_K14,VKLAD,PO_GODAM,TIKERY}.{md,csv}`
  OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.xgbtik.st37_run --check    # пересчёт и побитная сверка с файлами (код 1 — расхождение)

Новых пар не открывается (`st37_data.check_opened`), `POPYTKI.csv` не читается на запись. Расчёт детерминирован: во времени файлов нет.
"""
from __future__ import annotations

import argparse
import sys
import warnings

from models_v2.gl3v.xgbtik import st37_calc as CALC, st37_tabl as T
from models_v2.gl3v.xgbtik.consts import DOC

OUT = DOC / "itog_x026"


def build() -> dict:
    """{имя файла: текст}; ширина блоков таблиц в md не больше 60 знаков (иначе ValueError)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # предупреждения численного кода ячеек старой версии (деление на 0 вне строк оценки)
        files = T.render(CALC.compute())
    for name, text in files.items():
        if name.endswith(".md") and T.too_wide(text):
            raise ValueError(f"{name}: строка таблицы шире {T.WIDTH} знаков: {T.too_wide(text)[0]!r}")
    return files


def write(files: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (OUT / name).write_text(text, encoding="utf-8")
        print(f"записано {OUT / name} ({len(text)} знаков)")


def check(files: dict) -> int:
    bad = [n for n, t in files.items() if not (OUT / n).exists() or (OUT / n).read_bytes() != t.encode("utf-8")]
    for n in bad:
        print(f"РАСХОЖДЕНИЕ: {n}")
    print(f"{len(files) - len(bad)} из {len(files)} файлов совпали побитно")
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    files = build()
    if a.write:
        write(files)
        return 0
    return check(files)


if __name__ == "__main__":
    sys.exit(main())
