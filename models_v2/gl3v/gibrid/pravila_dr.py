"""Z29, К19 (часть А): слой Др — рекомендация совета директоров (кандидат Р, У-21; в основную цепочку не входит независимо от результата).

Для события набора с подтверждённой рекомендацией (`div_fakty`: `rek_podtv = 1`, дата публикации, размер на акцию, предложенная дата реестра) и пока решение собрания не известно (по Дс или по прежнему правилу):
к прогнозу строки, чей целевой день — день гэпа по предложенной дате реестра (`t4c5.events.gap_date`: T+2 / T+1), добавляется p̂·c·g²; g = ln(1 − Σрек_dps/P_d) (формула D1 с рекомендованным размером; две выплаты с одним днём гэпа суммируются, каждая — со своей даты публикации),
c — коэффициент слоя ДК горизонта h5 на месяц даты d, p̂ = (a + 1)/(n + 2): n — число рекомендаций с исходом, известным к d (дата решения ≤ d), a — из них утверждённых (размер, допуск 1e-3, и дата реестра свода совпали с рекомендованными).
Рекомендация без предложенной даты реестра не используется. Контроль К19 — то же слагаемое на строках, чей tp — следующая сессия после дня гэпа.
Мутации — функции-крючки: `razmer_i_reestr` ((б) — размер и реестр свода вместо рекомендованных), `iskhody_izvestny` ((в) — в p̂ входят и ещё не известные исходы), `aktivno` ((г) — слагаемое остаётся и после известности решения: двойной счёт с D1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c5 import events as EV

STOLBCY_E = ["ticker", "record_date", "gap", "R", "X", "dps", "utv"]


def razmer_i_reestr(r) -> tuple:
    """(размер в единицах цен, дата реестра) рекомендации (мутация (б) — размер и реестр свода, `r.dps`, `r.record_date`)."""
    return r.rek_dps, r.rek_reestr


def iskhody_izvestny(X, d) -> np.ndarray:
    """Исход (решение собрания) известен на d: дата решения X ≤ d (мутация (в) — все исходы)."""
    return np.asarray(X <= d)


def aktivno(R, X, d) -> np.ndarray:
    """Др действует на d: рекомендация известна (R ≤ d) и решение собрания ещё нет (d < X); мутация (г) — только R ≤ d."""
    return (R <= d) & (d < X)


def sobytiya_dr(S: pd.DataFrame, X_raw, cal) -> pd.DataFrame:
    """События Др (`STOLBCY_E`): `R` — рекомендация известна с, `X` — решение известно с (`X_raw` — по строкам набора; Дс или прежнее правило), `gap` — день гэпа по рекомендованной дате реестра, `dps` — рекомендованный размер, `utv` — утверждена.
    Событие вне набора, без подтверждения или без реестра не входит."""
    rows = []
    for r in S[S["rek_ok"]].itertuples():
        dps, reestr = razmer_i_reestr(r)
        g = EV.gap_date(pd.Timestamp(reestr), cal)
        if pd.notna(g):
            rows.append(dict(ticker=r.ticker, record_date=r.record_date, gap=g, R=r.rek_izv, X=pd.Timestamp(X_raw[r.raw_i]), dps=float(dps), utv=bool(r.rek_utv)))
    return pd.DataFrame(rows, columns=STOLBCY_E)


def phat(e: pd.DataFrame, d) -> tuple:
    """p̂, n, a на даты `d`: n — рекомендации с известным исходом, a — из них утверждённые; p̂ = (a + 1)/(n + 2)."""
    d = np.asarray(d, "datetime64[ns]")
    n, a = np.zeros(len(d)), np.zeros(len(d))
    for x, u in zip(e["X"].to_numpy("datetime64[ns]"), e["utv"]):
        m = iskhody_izvestny(x, d)
        n, a = n + m, a + (m & bool(u))
    return (a + 1.0) / (n + 2.0), n, a


def sdvinut(e: pd.DataFrame, cal) -> pd.DataFrame:
    """Контроль: день гэпа событий — следующая сессия календаря `cal`."""
    j = np.minimum(np.searchsorted(cal, e["gap"].to_numpy("datetime64[ns]")) + 1, len(cal) - 1)
    return e.assign(gap=pd.to_datetime(cal[j]) if len(e) else e["gap"])


def c_po_mesyacam(date, dk_c) -> pd.Series:
    """Коэффициент ДК по месяцам (год, месяц) из ряда `dk_c` горизонта h5: внутри месяца постоянен (иначе `ValueError`)."""
    d = pd.DataFrame(dict(y=pd.DatetimeIndex(date).year, m=pd.DatetimeIndex(date).month, c=np.asarray(dk_c, float)))
    g = d.groupby(["y", "m"])["c"]
    if (g.nunique() > 1).any():
        raise ValueError("коэффициент ДК меняется внутри месяца")
    return g.first()


def c_stroki(date, tab: pd.Series) -> np.ndarray:
    """Коэффициент c по строкам: значение месяца даты строки; месяца нет в таблице h5 — 1 (как у ДК до накопления строк)."""
    d = pd.DatetimeIndex(date)
    return np.array([tab.get((y, m), 1.0) for y, m in zip(d.year, d.month)], float)


def slagaemoe(df: pd.DataFrame, e: pd.DataFrame, close: pd.DataFrame, c_row) -> dict:
    """Слагаемое Др по строкам `df` (ticker, date, tp): `term` = p̂·c·g², `g2`, `phat`, `n_ev` — число действующих рекомендаций; нули там, где Др не действует. `c_row` — c по строкам."""
    n, c_row = len(df), np.asarray(c_row, float)
    out = dict(term=np.zeros(n), g2=np.zeros(n), phat=np.zeros(n), n_ev=np.zeros(n, int))
    if not len(e):
        return out
    f = df[["ticker", "date", "tp"]].reset_index(drop=True).assign(i=np.arange(n))
    m = f.merge(e, on="ticker")
    m = m[(m["gap"] == m["tp"]) & aktivno(m["R"], m["X"], m["date"]).to_numpy()]
    if m.empty:
        return out
    s = m.groupby("i").agg(dps=("dps", "sum"), n_ev=("dps", "size"), date=("date", "first"), ticker=("ticker", "first")).reset_index()
    s = s.merge(close.rename(columns={"close": "pd"}), on=["ticker", "date"], how="left")
    x = s["dps"].to_numpy(float) / s["pd"].to_numpy(float)
    ok = np.isfinite(x) & (x > 0) & (x < 1)
    g2 = np.where(ok, np.log1p(-np.where(ok, x, 0.0)) ** 2, 0.0)
    i, p = s["i"].to_numpy(int), phat(e, s["date"].to_numpy("datetime64[ns]"))[0]
    out["g2"][i], out["phat"][i], out["n_ev"][i] = g2, p, s["n_ev"].to_numpy(int)
    out["term"][i] = p * c_row[i] * g2
    return out
