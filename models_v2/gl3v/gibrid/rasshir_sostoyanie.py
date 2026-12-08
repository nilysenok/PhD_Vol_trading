"""Z04: признаки состояния на дату прогноза d — только по данным не позже d (окна включают день d, смотрят назад).

История дня — `period2/matrica_234_period2.parquet` (rv, jump, bv, close; побитно равна `matrica_234` на общих строках, плюс январь 2026). Пропуск или rv ≤ 0 в окне даёт NaN: подстановок нет (Д4).
Столбцы: s_ur22/66/252 = ln RV_d − среднее ln RV за N торговых дней бумаги; s_rang252 = доля из последних 252 значений ≤ ln RV_d; s_skachok = jump_d / rv_d (0…1);
s_skachok_flag = доля ≥ 0,5 (порог задан до счёта, не подбирался); s_rynok = среднее ln RV_d по бумагам даты (не менее 12); s_rynok_otkl = s_rynok − среднее за 252 даты;
s_razbros = ст. откл. (ddof = 1) ln f трёх компонент на строке.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import chtenie as C
from .rasshir_ryady import XB, chitat

OKNA = (22, 66, 252)
MIN_BUMAG = 12
POROG_SKACHKA = 0.5
STOLBCY = ["s_ur22", "s_ur66", "s_ur252", "s_rang252", "s_skachok", "s_skachok_flag", "s_rynok", "s_rynok_otkl"]


def istoriya() -> pd.DataFrame:
    d = chitat(XB / "period2/matrica_234_period2.parquet")[["ticker", "date", "rv", "jump", "bv", "close"]]
    if d["date"].max() > C.GRANICA:
        raise ValueError("история позже 27.02.2026")
    return d.sort_values(["ticker", "date"]).reset_index(drop=True)


def _rang(w: np.ndarray) -> float:
    return float(np.mean(w <= w[-1]))


def priznaki(h: pd.DataFrame) -> pd.DataFrame:
    """Признаки состояния по истории `h` (ticker, date, rv, jump): строка (ticker, date) использует строки ≤ date своей бумаги и даты."""
    h = h.sort_values(["ticker", "date"]).reset_index(drop=True)
    rv = h["rv"].to_numpy(float)
    h["ln"] = np.where(np.isfinite(rv) & (rv > 0), np.log(np.where(rv > 0, rv, 1.0)), np.nan)
    g = h.groupby("ticker")["ln"]
    for n in OKNA:
        h[f"s_ur{n}"] = h["ln"] - g.transform(lambda s: s.rolling(n, min_periods=n).mean())
    h["s_rang252"] = g.transform(lambda s: s.rolling(252, min_periods=252).apply(_rang, raw=True))
    sh = (h["jump"] / h["rv"]).where(h["rv"] > 0).clip(0, 1)
    h["s_skachok"] = sh
    h["s_skachok_flag"] = (sh >= POROG_SKACHKA).astype(float).where(sh.notna())
    m = h.groupby("date")["ln"].agg(["mean", "count"])
    r = m["mean"].where(m["count"] >= MIN_BUMAG)
    otkl = r - r.rolling(252, min_periods=252).mean()
    h["s_rynok"], h["s_rynok_otkl"] = h["date"].map(r), h["date"].map(otkl)
    return h[["ticker", "date"] + STOLBCY]


def razbros(p: pd.DataFrame) -> pd.Series:
    """Разброс прогнозов трёх компонент: ст. откл. ln f; нужен конечный положительный f у всех трёх."""
    if not {"f_harj", "f_lgbm", "f_xgb"} <= set(p.columns):  # до 2017 года у LightGBM и деревьев XGBoost прогнозов нет
        return pd.Series(np.nan, index=p.index, name="s_razbros")
    f = p[["f_harj", "f_lgbm", "f_xgb"]].to_numpy(float)
    ok = np.isfinite(f).all(axis=1) & (f > 0).all(axis=1)
    ln = np.log(np.where(ok[:, None], f, 1.0))
    return pd.Series(np.where(ok, ln.std(axis=1, ddof=1), np.nan), index=p.index, name="s_razbros")
