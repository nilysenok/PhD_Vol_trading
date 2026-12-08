"""Пакет Z11: метрики и разбиения — одно определение на метрику (Д7).

QLIKE и М17 — `gibrid.metr` (М17 = среднее по 17 бумагам среднего QLIKE бумаги; год — по ДАТЕ прогноза). RMSE и MAE — функции `tab3.metr` без изменений: уровни RV, пул строк
(и зёрен), ×10⁴ (`tab3.spec.SCALE`); по √RV и в процентах годовых здесь не считаются. Попарный тест — `znach.dm` по ряду d_t (`metr.d_t`), плюс — гибрид лучше.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metr, paket_dannye as PD, znach as Z
from ..tab3 import metr as TM

N_BUMAG = 17


def rmse(rv, F) -> float:
    """RMSE ×10⁴ по определению `tab3` (уровни RV, пул строк и зёрен)."""
    return TM.rmse(np.asarray(rv, float), np.asarray(F, float).reshape(len(rv), -1))


def mae(rv, F) -> float:
    return TM.mae(np.asarray(rv, float), np.asarray(F, float).reshape(len(rv), -1))


def _stroki(P: pd.DataFrame, col, god):
    L = metr.poteri(P, col)
    return L, metr.okno(P, god) & L.notna()


def m17_goda(P: pd.DataFrame, col, god) -> float:
    return metr.m17(P, col, god)


def po_godam(P: pd.DataFrame, col, god=(2017, 2025)) -> pd.DataFrame:
    """По годам даты прогноза: М17 года (внутри года), вклад года в М17 окна (Σ по годам = М17 окна) и доля вклада (Σ = 1)."""
    L, m = _stroki(P, col, god)
    X = pd.DataFrame(dict(t=P.loc[m, "ticker"].to_numpy(), y=P.loc[m, "date"].dt.year.to_numpy(), q=L[m].to_numpy()))
    if X["t"].nunique() != N_BUMAG:
        raise ValueError(f"бумаг {X['t'].nunique()} из {N_BUMAG}")
    X["w"] = X["q"] / X.groupby("t")["q"].transform("size") / N_BUMAG
    vk = X.groupby("y")["w"].sum()
    out = pd.DataFrame(dict(god=vk.index, vklad=vk.to_numpy(), n=X.groupby("y").size().to_numpy()))
    out["dolya"] = out["vklad"] / vk.sum()
    out["m17_goda"] = [metr.m17(P, col, (y, y)) for y in out["god"]]
    out["m17_okna"] = float(vk.sum())
    return out


def po_bumagam(P: pd.DataFrame, col, god=(2017, 2025)) -> pd.Series:
    """Средний QLIKE каждой бумаги на строках окна; среднее по бумагам = М17 (проверяется)."""
    L, m = _stroki(P, col, god)
    q = L[m].groupby(P.loc[m, "ticker"]).mean()
    if len(q) != N_BUMAG or abs(q.mean() - metr.m17(P, col, god)) > 1e-12:
        raise ValueError("среднее по бумагам не равно М17")
    return q


def metriki(P: pd.DataFrame, col, god=(2017, 2025)) -> dict:
    """QLIKE (М17), RMSE и MAE ×10⁴ модели на строках окна; None, если ряда нет на всех строках."""
    if not PD.est(P, col):
        return dict(qlike=None, rmse=None, mae=None, n=0)
    m = metr.okno(P, god)
    F = P.loc[m, PD.stolbcy(col)].to_numpy(float)
    rv = P.loc[m, "rv"].to_numpy(float)
    return dict(qlike=metr.m17(P, col, god), rmse=rmse(rv, F), mae=mae(rv, F), n=int(m.sum()))


def d_gibrid(P: pd.DataFrame, col, god) -> np.ndarray:
    """Ряд d_t: плюс — гибрид лучше ряда `col` (сумма = М17(col) − М17(гибрид)); знак — как в `metr.d_t`."""
    return metr.d_t(P, "f_gib", col, god).to_numpy()


def poparno(P: pd.DataFrame, h: int, per: str, protiv: dict) -> list:
    """Строки попарных тестов гибрида с рядами `protiv` (имя → столбцы) на срезе `per` (full | full_bez2022 | T2019): разность М17 (ряд − гибрид), DM, HLN."""
    god = PD.okno_perioda(per)
    Q = P[P["date"].dt.year != 2022] if per == "full_bez2022" else P
    rows = []
    for imya, col in protiv.items():
        if not PD.est(Q, col) or not PD.est(Q, "f_gib"):
            rows.append(dict(period=per, h=h, protiv=imya, pometka="ряда нет на всех строках" if PD.est(Q, "f_gib") else "ждёт круга 7"))
            continue
        d = d_gibrid(Q, col, god)
        mg, mo = metr.m17(Q, "f_gib", god), metr.m17(Q, col, god)
        rows.append(dict(period=per, h=h, protiv=imya, m17_gibrid=mg, m17_protiv=mo, raznost=mo - mg, **Z.dm(d, h), pometka=""))
    return rows


def holm_vnutri(df: pd.DataFrame, kolonki=("p2", "p1", "p2_hln", "p1_hln"), zakrytye=("HAR-J", "XGBoost", "LightGBM")) -> pd.DataFrame:
    """Холм внутри (период, горизонт): `<p>_holm` — по всем парам среза, `<p>_holm3` — по трём закрытым компонентам."""
    df = df.copy()
    for k in kolonki:
        df[f"{k}_holm"], df[f"{k}_holm3"] = np.nan, np.nan
        for _, g in df.groupby(["period", "h"]):
            g = g[g[k].notna()]
            if len(g):
                df.loc[g.index, f"{k}_holm"] = Z.holm(g[k].to_numpy())
            z = g[g["protiv"].isin(zakrytye)]
            if len(z):
                df.loc[z.index, f"{k}_holm3"] = Z.holm(z[k].to_numpy())
    return df
