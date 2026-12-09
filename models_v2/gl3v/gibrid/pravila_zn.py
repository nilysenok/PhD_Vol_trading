"""Слой Зн (Z37, карточка К21, часть В): эффект рычага — после дня с отрицательной доходностью волатильность выше, чем предсказывают компоненты (h1, h5, h22).

Цена закрытия основной сессии — `close` последнего бара [10:00; 18:40) 10-минутных свечей проекта (`PhD_Vol_trading_gl3v/data/iss_check/bars_10m`, как объём в `obem`; читаются бары 2015-01-01…2026-02-03). r_d = ln(закрытие d / закрытие предыдущего торгового дня бумаги);
в день дивидендного гэпа, известного по правилу цепочки (событие набора Г17д с гэпом d и датой известности ≤ d), r_d = 0. rv_d — хранимая дневная `rv` панели (бумага, d). z_d = min(r_d, 0)/√rv_d (rv_d ≤ 0 — z_d = 0: доходности и RV дня нет).
Множитель exp(β̂·(z − z̄)), z̄ — расширяющееся среднее z по строкам всех бумаг с датой ≤ d; β̂ — сетка −0,5…0 шаг 0,05, оценка, место, контроль (z сдвинут на 250 строк внутри бумаги) и «до 252 известных дат» — как у слоя Нк (`pravila_nk.sloj_u`).
Мутации — функции-крючки: `doxodnost` ((в): доходность дня d + 1), `obnulit_gap` ((г): день гэпа не обнулён), `z_proshloe` ((б): z̄ по всей выборке); (а) — `pravila_nk.chislo_izvestnyh`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import obem as OB, pravila_ds as DS, pravila_kr as PK, pravila_nk as PN, puti

BETA = np.round(np.arange(-0.5, 1e-9, 0.05), 2)
SDVIG = (-2, -1, 0, 1)


def zakrytiya() -> pd.DataFrame:
    """ticker, date, close (последний бар основной сессии дня), n_barov, minuta (begin последнего бара); по бумаге и дате; бары 2015-01-01…2026-02-03 (фильтр при чтении)."""
    out = []
    for t in OB.TICKERS:
        d = OB._fajl(t, kolonki=("begin", "close"))
        d = d[(d["minuta"] >= OB.SESSIYA[0]) & (d["minuta"] < OB.SESSIYA[1])].sort_values("begin")
        out.append(d.groupby("date").agg(close=("close", "last"), n_barov=("close", "size"), minuta=("minuta", "last")).reset_index().assign(ticker=t))
    Z = pd.concat(out, ignore_index=True)[["ticker", "date", "close", "n_barov", "minuta"]]
    if not (np.isfinite(Z["close"]) & (Z["close"] > 0)).all():
        raise ValueError("цена закрытия не число или ≤ 0")
    return Z.sort_values(["ticker", "date"]).reset_index(drop=True)


def zagruzit() -> pd.DataFrame:
    """ticker, date, close, rvd (хранимая дневная rv), n_barov, minuta: дни свечей и дни панели обязаны совпасть (подстановок нет)."""
    R = OB._stolbec_matricy(["ticker", "date", "rv"]).rename(columns={"rv": "rvd"})
    m = zakrytiya().merge(R, on=["ticker", "date"], how="outer", indicator=True)
    if (m["_merge"] != "both").any():
        raise ValueError(f"дни свечей и панели не совпадают: {m['_merge'].value_counts().to_dict()}")
    return m.drop(columns="_merge").sort_values(["ticker", "date"]).reset_index(drop=True)


def doxodnost(c: pd.Series) -> pd.Series:
    """ln(закрытие d / закрытие предыдущего торгового дня) по ряду бумаги (мутация (в) — доходность дня d + 1: ln(закрытие d + 1 / закрытие d))."""
    return np.log(c / c.shift(1))


def obnulit_gap(r, gap) -> np.ndarray:
    """r_d = 0 в день известного дивидендного гэпа (мутация (г) — не обнулять)."""
    return np.where(np.asarray(gap, bool), 0.0, np.asarray(r, float))


def z_proshloe(x, dj, T) -> np.ndarray:
    """z̄ на дату строки: расширяющееся среднее по строкам с датой ≤ d (мутация (б) — по всей выборке)."""
    return PK.nakopitelnoe_srednee(x, dj, T)


def z_znachenie(r, rvd) -> np.ndarray:
    """z = min(r, 0)/√rv_d; rv_d ≤ 0 — 0; r не число (первый день ряда бумаги) — не число."""
    r, rvd = np.asarray(r, float), np.asarray(rvd, float)
    ok = rvd > 0
    return np.where(ok, np.minimum(r, 0.0) / np.sqrt(np.where(ok, rvd, 1.0)), 0.0)


def dni_gap(ktx: dict) -> pd.DataFrame:
    """(ticker, date) дней гэпа событий набора Г17д (даты известности Дс), известных не позже самого дня гэпа."""
    ev = DS.sobytiya_ds(ktx["raw"], ktx["cal"], ktx["S"])
    ev = ev[ev["announce_pit"] <= ev["gap"]]
    return ev[["ticker", "gap"]].drop_duplicates().rename(columns={"gap": "date"}).assign(gap_izv=True)


def z_ryad(ktx: dict) -> pd.DataFrame:
    """Ряд по бумагам и датам (`ktx['zn']`): ticker, date, close, rvd, r (с обнулением дня гэпа), z, gap_izv."""
    Z = ktx["zn"].sort_values(["ticker", "date"]).reset_index(drop=True)
    Z = Z.merge(dni_gap(ktx), on=["ticker", "date"], how="left", validate="one_to_one")
    Z["gap_izv"] = Z["gap_izv"].eq(True)
    r = Z.groupby("ticker")["close"].transform(doxodnost).to_numpy(float)
    r = obnulit_gap(r, Z["gap_izv"])
    return Z.assign(r=r, z=z_znachenie(r, Z["rvd"].to_numpy(float)))


def z_stroki(df: pd.DataFrame, ktx: dict) -> np.ndarray:
    """z по строкам ленты `df` (бумага, дата строки); нет значения — отказ."""
    m = df[["ticker", "date"]].merge(z_ryad(ktx)[["ticker", "date", "z"]], on=["ticker", "date"], how="left", validate="many_to_one")
    z = m["z"].to_numpy(float)
    if not np.isfinite(z).all():
        raise ValueError("z не определён на строках ленты")
    return z


def sloj_zn(date, tp, rv, tid, E, E0, z, sdvig: int = 0, beta=None) -> dict:
    """Слой Зн на строках (по бумаге и дате): Э*, Э⁰*, множитель m, β по датам и по строкам (`beta_row`), u = z − z̄, таблица месяцев. `sdvig` > 0 — контроль; `beta` — готовая β."""
    return PN.sloj_u(date, tp, rv, tid, E, E0, z, BETA, z_proshloe, sdvig, beta)


def uslovie() -> pd.DataFrame:
    """Условие карточки по бумагам: охват цен закрытия основной сессии и строк панели (`matrica_234_period2`, 2015…03.02.2026), короткие дни (< 40 баров), последний бар не в 18:30, дни с rv ≤ 0, sha256 файла свечей."""
    M, Z = OB._stolbec_matricy(["ticker", "date", "rv"]), zakrytiya()
    x = M.merge(Z, on=["ticker", "date"], how="left")
    rows = []
    for t in OB.TICKERS:
        a, b = x[x["ticker"] == t], Z[Z["ticker"] == t]
        rows.append(dict(ticker=t, data_s=str(b["date"].min().date()), data_po=str(b["date"].max().date()), dnej=len(b), strok_paneli=len(a), strok_s_zakrytiem=int(a["close"].notna().sum()),
                         dnej_menee_40_barov=int((b["n_barov"] < 40).sum()), dnej_posl_bar_ne_1830=int((b["minuta"] != OB.SESSIYA[1] - 10).sum()), dnej_rv_nol=int((a["rv"] <= 0).sum()), sha256=puti.sha256(OB.BARY / f"{t}.parquet")))
    return pd.DataFrame(rows)


def sdvig_korrelyacii(ktx: dict) -> pd.DataFrame:
    """Д1: корреляция ln max(|r_d|, 1e-4) (доходность дня d до обнуления гэпа) с ln RV дня d + s бумаги (ряд бумаги по торговым дням), s = −2…+1; максимум должен быть при s = 0."""
    Z = ktx["zn"].sort_values(["ticker", "date"]).reset_index(drop=True)
    a = np.log(np.maximum(np.abs(Z.groupby("ticker")["close"].transform(doxodnost).to_numpy(float)), 1e-4))
    Z = Z.assign(a=a, ln=np.log(Z["rvd"].where(Z["rvd"] > 0)))
    rows = []
    for s in SDVIG:
        y = Z.groupby("ticker")["ln"].shift(-s)
        ok = Z["a"].notna() & y.notna()
        rows.append(dict(sdvig=s, n=int(ok.sum()), korrelyaciya=float(np.corrcoef(Z["a"][ok], y[ok])[0, 1])))
    r = pd.DataFrame(rows)
    return r.assign(maksimum=r["korrelyaciya"].abs() == r["korrelyaciya"].abs().max())
