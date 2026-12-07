"""Сверки К11-Л2 на боевых данных (только якоря 2017–2021; печатаются максимумы абсолютных разностей и число сверенных ячеек, метрик нет).

  python3 -m models_v2.gl3v.xgbtik.st35_sverka --st [--h 5] [--gody 2018,2021] [--bumagi SBER,LKOH]
      Производные `T28stb100` и `T28stv100` БЕЗ запрета на выходных (ban=False) пересчитываются из готовых ячеек круга 10 `T12_27st12`, `T12_27stv100` (деревья переобучаются в точке json источника) и
      сравниваются побитно с ячейкой источника: yhat, s2_tr, s2_val, остатки валидации (`ostatki/`). Ожидание: максимум |Δ| = 0.
  python3 -m models_v2.gl3v.xgbtik.st35_sverka --nol [--opora st,lpc62g]
      `T28o_0` (якоря 2017–2021, все h): ŷ = ряд опоры побитно (строки (бумага, дата) ячеек против ряда).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data

from . import st6_ostatki as OST, st35_derive as D, st35_opora as OP, st35_stages as S, store
from .consts import HORIZONS, MATRIX
from .st27_cell import base_comps


def _max(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return 0.0 if a.shape == b.shape and np.array_equal(a, b, equal_nan=True) else float(np.nanmax(np.abs(a - b))) if a.shape == b.shape else float("inf")


def compare(new: tuple, stage: str, t: str, h: int, y: int) -> dict:
    """Максимумы |Δ| между (строки, мета, остатки) пересчёта и готовой ячейкой `stage` (строки, остатки)."""
    rows, _, ost = new
    old = pd.read_parquet(store.paths(stage, t, h, y)[0])
    old_ost = pd.read_parquet(OST.paths(stage, t, h, y)[0])
    return {"yhat": _max(rows["yhat"], old["yhat"]), "s2_tr": _max(rows["s2_tr"], old["s2_tr"]), "s2_val": _max(rows["s2_val"], old["s2_val"]),
            "ost_yhat": _max(ost["yhat"], old_ost["yhat"]), "ost_y": _max(ost["y"], old_ost["y"])}


def st_check(h: int, years: list, tickers: list, panel: pd.DataFrame) -> tuple:
    """(число сверенных ячеек, максимум |Δ| по каждому столбцу) для опоры `st` на горизонте h."""
    cols, comps = data.feature_cols(), base_comps(panel)
    full = OP.prepare(panel, comps, "st", h)
    worst, n = {k: 0.0 for k in ("yhat", "s2_tr", "s2_val", "ost_yhat", "ost_y")}, 0
    for y in years:
        own = {t: D.own_cells(full, "st", t, h, y, cols, ban=False)["T28stb100"] for t in tickers}
        com = D.common_cells(full, "st", h, y, cols, tickers, ban=False)
        for t in tickers:
            for st, new in ((S.tree_stage("st", "b"), own[t]), (S.tree_stage("st", "v"), com[t]["T28stv100"])):
                for k, v in compare(new, st, t, h, y).items():
                    worst[k] = max(worst[k], v)
                n += 1
    return n, worst


def nol_check(names: list, panel: pd.DataFrame) -> bool:
    """T28o_0 = ряд опоры побитно (якоря 2017–2021)."""
    ok = True
    for o in names:
        for h in HORIZONS:
            op = OP.load_opora(o, h).set_index(["ticker", "date"])["opora"]
            worst, n = 0.0, 0
            for y in range(2017, 2022):
                for t in data.TICKERS:
                    pq = store.paths(f"T28{o}_0", t, h, y)[0]
                    if not pq.exists():
                        continue
                    r = pd.read_parquet(pq)
                    worst = max(worst, _max(r["yhat"], op.reindex(pd.MultiIndex.from_frame(r[["ticker", "date"]])).to_numpy()))
                    n += 1
            ok &= n > 0 and worst == 0.0
            print(f"T28{o}_0 h{h}: ячеек {n}, максимум |ŷ − опора| = {worst}", flush=True)
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--st", action="store_true")
    ap.add_argument("--nol", action="store_true")
    ap.add_argument("--opora", default=",".join(OP.NAMES))
    ap.add_argument("--h", type=int, default=5)
    ap.add_argument("--gody", default="2018,2021")
    ap.add_argument("--bumagi", default="SBER,LKOH")
    a = ap.parse_args(argv)
    S.register()
    panel = pd.read_parquet(MATRIX)
    if a.nol:
        return 0 if nol_check(a.opora.split(","), panel) else 1
    n, worst = st_check(a.h, [int(y) for y in a.gody.split(",")], a.bumagi.split(","), panel)
    print(f"st h{a.h}: сверено ячеек {n}; максимум |Δ| (T28st{{b,v}}100 без запрета на выходных − ячейка круга 10): " + ", ".join(f"{k} = {v}" for k, v in worst.items()))
    return 0 if n and all(v == 0.0 for v in worst.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
