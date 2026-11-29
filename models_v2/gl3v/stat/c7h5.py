"""Ряд гибрида h = 5 — C7 ANC (толкование (109), выпуск FIX R7): якорь w·ℓ над HAR-C + КЛ1, принят на dev, full посчитан только для принятого.

Источник — `T4C7H5.full_h5_O.pkl` (`t4c7.run_full calc 5`, пара `T4C7H5.F.full` зарегистрирована до счёта). Здесь только перекладка в parquet того же вида, что `T4C4K.full_h1.parquet`:
`date, ticker, rv, f (= exp F), f_B0 (= exp B0, резерв HAR-C + КЛ1, справочно), tp`. Расчёта нет; файл не перезаписывается; `--check` ничего не пишет и сверяет файл с pkl.

  python3 -W ignore -m models_v2.gl3v.stat.c7h5 --write | --check
"""
from __future__ import annotations

import pickle
import sys

import numpy as np
import pandas as pd

from ..common.data import ROOT

PKL = ROOT / "data/regen/gl3v/T4/T4C7H5.full_h5_O.pkl"
OUT = ROOT / "data/regen/gl3v/T4/T4C7H5.ANC.full_h5.parquet"
ID = "T4C7H5.ANC"
LABEL = "C7 ANC (ядро HAR-C + якорь ML), принят на dev"


def build() -> pd.DataFrame:
    """Кадр из pkl: ключ (date, ticker, y, tp), ряды F и B0 в логарифмах; длины и конечность проверяются."""
    with open(PKL, "rb") as f:
        u = pickle.load(f)
    key, ser = u["key"], u["series"]
    if u["h"] != 5 or u["chain"] != ["ANC"] or u["window"] != "full":
        raise SystemExit(f"{PKL.name}: ожидалась цепочка ANC, h = 5, full")
    n = len(key)
    F, B0 = np.asarray(ser["F"], float), np.asarray(ser["B0"], float)
    if len(F) != n or len(B0) != n or not (np.isfinite(F).all() and np.isfinite(B0).all()):
        raise SystemExit(f"{PKL.name}: длина или конечность рядов F, B0 не сошлись с ключом")
    d = pd.DataFrame({"date": pd.to_datetime(key["date"]).to_numpy(), "ticker": key["ticker"].to_numpy(), "rv": key["y"].to_numpy(float),
                      "f": np.exp(F), "f_B0": np.exp(B0), "tp": pd.to_datetime(key["tp"]).to_numpy()})
    return d.sort_values(["date", "ticker"]).reset_index(drop=True)


def write() -> int:
    if OUT.exists():
        print(f"ОТКАЗ: {OUT.name} уже есть, перезапись запрещена")
        return 2
    build().to_parquet(OUT, index=False)
    print("записано", OUT.name)
    return 0


def check() -> int:
    if not OUT.exists():
        print(f"нет {OUT.name}")
        return 1
    a, b = build(), pd.read_parquet(OUT)
    try:
        pd.testing.assert_frame_equal(a, b, check_exact=True)
    except AssertionError as e:
        print("файл не равен перекладке pkl:", str(e)[:200])
        return 1
    print(f"ок: {OUT.name} равен перекладке {PKL.name} ({len(a)} строк)")
    return 0


def main(argv: list) -> int:
    if argv == ["--write"]:
        return write()
    if argv == ["--check"]:
        return check()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
