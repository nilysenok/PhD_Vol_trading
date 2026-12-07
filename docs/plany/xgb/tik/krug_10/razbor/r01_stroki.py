"""Разбор К10, шаг 1: строки ступеней (чтение А, full, цели конца декабря 2025 из панели) -> parquet с f лучшей формы и всеми формами.
Только чтение; в пакет и данные ничего не пишет. Запуск из корня копии:
  OMP_NUM_THREADS=1 PYTHONPATH=. python3 docs/plany/xgb/tik/krug_10/razbor/r01_stroki.py
Результат: SCR/stroki_<ступень>_h<h>.parquet (date, ticker, rv, tdate, yhat, <форма>...), SCR — каталог из переменной RAZBOR_OUT."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

from models_v2.gl3v.xgbtik import st14_forms, st30_reestr as RE, st32_stages

OUT = Path(os.environ.get("RAZBOR_OUT", "/tmp/razbor"))
OUT.mkdir(parents=True, exist_ok=True)

OPORY = ["st", "lpeg", "lp62g", "l062k", "lpek", "l062g", "lp62k"]
JOBS = [(f"T27{o}_0", h) for o in OPORY for h in (1, 5, 22)]
JOBS += [(s, h) for s in ("T12_27stv100", "T12_27st12") for h in (1, 5, 22)]
JOBS += [(s, h) for s in ("T27stu25",) for h in (5, 22)]


def main() -> None:
    st32_stages.register()
    st14_forms.enable()
    RE.load_all(10)
    for stage, h in JOBS:
        path = OUT / f"stroki_{stage}_h{h}.parquet"
        if path.exists():
            continue
        pkg = RE.package_of(stage)
        rows = pkg.rows(stage, h, "full")
        fr = pkg.frames(stage, rows)
        d = rows[["ticker", "date", "tdate", "rv", "yhat"]].reset_index(drop=True).copy()
        for f, x in fr.items():
            d[f"f_{f}"] = x["f"].to_numpy()
        d.to_parquet(path)
        print(stage, h, len(d), flush=True)


if __name__ == "__main__":
    sys.exit(main())
