"""Лист ЗК-Л1: команды закрытия XGBoost по тикерам (блок X-032).

  OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.xgbtik.st42_run --write    # считает и пишет в `docs/plany/xgb/tik/zakrytie/`: TRI_STROKI, STROKI_SRAVNENIYA, VYHODNYE (.md и .csv)
  OMP_NUM_THREADS=1 python3 -m models_v2.gl3v.xgbtik.st42_run --check    # пересчёт и побайтная сверка с файлами (код 1 — расхождение)

Новых пар не открывается (`st37_data.check_opened`), `POPYTKI.csv` не читается на запись, данные после 27.02.2026 не читаются. Расчёт детерминирован: во времени файлов нет.
"""
from __future__ import annotations

import argparse
import sys
import warnings

from models_v2.gl3v.xgbtik import st37_tabl as T42, st42_str_tabl, st42_stroki, st42_tri, st42_vyh_tabl, st42_vyhodnye
from models_v2.gl3v.xgbtik.consts import DOC

OUT = DOC / "zakrytie"


def build() -> dict:
    """{имя файла: текст}: шесть файлов; блок таблицы md шире 60 знаков — ValueError до записи."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        files = {**st42_tri.render(st42_tri.compute()), **st42_str_tabl.render(st42_stroki.compute()), **st42_vyh_tabl.render(st42_vyhodnye.compute())}
    for name, text in files.items():
        if name.endswith(".md") and T42.too_wide(text):
            raise ValueError(f"{name}: строка таблицы шире {T42.WIDTH} знаков: {T42.too_wide(text)[0]!r}")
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
