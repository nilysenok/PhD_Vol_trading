"""Лист В15-S0, аудит внешних признаков: (1) усечение входов по d; (2) воспроизведение матрицы сборкой по правилу; (3) сдвиг −2…+1 (Д1).

Усечение: для каждой из N дат d сырьё очищается от недоступного на d (`raw.cut_raw`), признаки строки d пересчитываются построителем проекта;
`chg` — число дат, где значение матрицы на d НЕ равно значению из доступного на d. Матрица диссертации сверяется со сборкой `fresh`, матрица `features_pit_v3` — со сборкой `rule`.
Сборка, не воспроизводящая файл (< 99 % ячеек), даёт вердикт «неясно» (усечение к файлу неприменимо). Файлов не пишет (запись — `table.py`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_s0 import pravila as P, raw as RW

N_DATES, FIRST_ROW, REPRO_MIN = 48, 60, 0.99
TOL = dict(rtol=1e-9, atol=1e-12)


def same(a, b) -> np.ndarray:
    """Поэлементное равенство с допуском; NaN == NaN, бесконечности одного знака равны."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.isclose(a, b, **TOL) | (np.isnan(a) & np.isnan(b)) | (np.isinf(a) & np.isinf(b) & (np.sign(a) == np.sign(b)))


def test_dates(cal: pd.DatetimeIndex, n: int = N_DATES, first: int = FIRST_ROW) -> list:
    """n различных дат календаря: равномерно от строки `first` (прогрев окон 22) до конца dev."""
    idx = np.unique(np.linspace(first, len(cal) - 1, n).astype(int))
    return [cal[i] for i in idx]


def repro(M: pd.DataFrame, V: pd.DataFrame, cols: list) -> pd.Series:
    """Доля совпавших ячеек матрицы M и сборки V по общим датам, по признакам."""
    idx = M.index.intersection(V.index)
    return pd.Series({c: float(same(M.loc[idx, c], V.loc[idx, c]).mean()) for c in cols})


def trunc_values(raw, builder, mode: str, dates: list, cols: list) -> pd.DataFrame:
    """Значения признаков строки d, собранные ТОЛЬКО из сырья, доступного на d (по одной сборке на дату)."""
    rows = {d: RW.features(raw, builder, mode, d).loc[d, cols] for d in dates}
    return pd.DataFrame(rows).T


def chg_counts(M: pd.DataFrame, V_full: pd.DataFrame, V_tr: pd.DataFrame, cols: list) -> pd.DataFrame:
    """По признакам: chg_M — дат, где значение матрицы на d ≠ значению из доступного на d; chg_V — дат, где сама сборка зависит от недоступного (V_full ≠ V_tr)."""
    d = V_tr.index
    return pd.DataFrame({"chg_M": {c: int((~same(M.loc[d, c], V_tr[c])).sum()) for c in cols}, "chg_V": {c: int((~same(V_full.loc[d, c], V_tr[c])).sum()) for c in cols}})


def increments(x: pd.Series, kind: str) -> pd.Series:
    """Приращение признака для Д1: уровень и lag1 — разность логарифма (если все > 0) или разность; ret1 — как есть; оконные — первая разность."""
    x = x.replace([np.inf, -np.inf], np.nan)
    if kind.startswith("level") or kind == "lag1":
        return np.log(x).diff() if (x.dropna() > 0).all() else x.diff()
    return x if kind == "ret1" else x.diff()


def shift_corr(M: pd.DataFrame, target: pd.Series, kinds: dict, shifts=(-2, -1, 0, 1)) -> pd.DataFrame:
    """Д1: корреляция Спирмена приращения признака в строке t+s с приращением целевой RV рынка в день t; s = +1 — строка из будущего. По признакам: столбцы s и пик."""
    out = {}
    for c, k in kinds.items():
        u = increments(M[c], k)
        row = {f"s{s}": float(u.shift(-s).corr(target, method="spearman")) for s in shifts}
        v = pd.Series(row).abs()
        row["peak_s"] = int(v.idxmax()[1:]) if v.notna().any() else np.nan
        row["peak_corr"] = float(pd.Series(row)[v.idxmax()]) if v.notna().any() else np.nan
        row["informative"] = bool(v.notna().sum() == len(shifts) and v.max() >= 0.05 and v.max() - v.drop(v.idxmax()).max() >= 0.01 and (u.fillna(0) != 0).mean() >= 0.2)
        out[c] = row
    return pd.DataFrame(out).T


def market_target(panel: pd.DataFrame) -> pd.Series:
    """Приращение среднего по 17 бумагам ln RV за день t (панель date, ticker, rv; только dev)."""
    m = panel.assign(l=np.log(panel["rv"].where(panel["rv"] > 0))).groupby("date")["l"].mean()
    return m.sort_index().diff()


def verdict(repro_frac: float, chg_M: int, proof: str) -> tuple:
    """(вердикт, причина-код): воспроизведение файла сборкой < 99 % — неясно; зависит от недоступного — заглядывает; дата доступности не доказана данными — неясно; иначе чист."""
    if repro_frac < REPRO_MIN:
        return "неясно", "файл не воспроизведён сборкой"
    if chg_M > 0:
        return "заглядывает", "значение на d меняется при удалении недоступных на d входов"
    if proof == "нет":
        return "неясно", "дата доступности не доказана данными (граница принята проектом)"
    return "чист", "значение на d не зависит от недоступных на d входов"
