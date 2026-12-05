"""Лист В16-S0b: последствия отступления «P-деление вместо D» (h22): строки обучения шага и М17 по годам, сырой ряд (без слоёв).

Для каждого года Y: обучающих строк при P (t⁺ ≤ 31.12.(Y−2)) до и после снятия 23 пар IRAO и при D (даты до 01.01.(Y−1), как печатный S0); М17 печатного ряда (D, без исключения),
S0-0 seed 42 схемой P с исключением и (если готов справочный прогон) схемой P без исключения. Ряды одного набора признаков (234, матрица диссертации), зерно 42, печатные настройки.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import load
from models_v2.gl3v.lgbm_h22n import ens as E
from models_v2.gl3v.lgbm_s0 import fit, fit5


def m17_year(D: pd.DataFrame, f: np.ndarray, year: int | None = None) -> float:
    """М17 сырого ряда на кадре dev (за год или за весь dev): QLIKE бумаги, среднее по бумагам."""
    m = np.ones(len(D), bool) if year is None else (D["date"].dt.year == year).to_numpy()
    r = D["rv"].to_numpy(float)[m] / np.asarray(f, float)[m]
    return float(pd.Series(r - np.log(r) - 1.0).groupby(D["ticker"].to_numpy()[m]).mean().mean())


def table(root, D: pd.DataFrame) -> pd.DataFrame:
    """Таблица S0_PDELENIE: строка на год и «все годы»."""
    pr = fit.build_matrix(root, "S0-0", 22)[0]
    frames, metas = fit.load(root, "S0-0", 22, "P", seeds=(42,))
    mp = {m["year"]: m for m in metas}
    p42 = E.align(D, frames[42])
    printed = E.align(D, load.read_series(root, load.T3 + "T3.S0.h22.s42.parquet"))
    ne = fit5.load_noexcl(root)
    pn = None if ne is None else E.align(D, ne)
    rows = []
    for Y in list(fit.YEARS) + [None]:
        r = {"год": "все" if Y is None else Y, "M17 печатный (D, без исключения)": m17_year(D, printed, Y), "M17 S0-0 s42, P с исключением": m17_year(D, p42, Y),
             "M17 S0-0 s42, P без исключения": float("nan") if pn is None else m17_year(D, pn, Y)}
        if Y is not None:
            r |= {"строк обучения P до исключения": mp[Y]["n_fit"] + mp[Y]["n_defect_removed"], "снято пар IRAO": mp[Y]["n_defect_removed"], "строк обучения P после": mp[Y]["n_fit"],
                  "строк обучения D": int(len(fit.split_of(pr, Y, 22, "D")[0]))}
        rows.append(r)
    return pd.DataFrame(rows)
