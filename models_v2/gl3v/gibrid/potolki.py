"""Разбор потолков (Z03, карточка К01): не кандидаты, числа — «потолок, просмотр full». Всё считается задним числом на full 2017–2025.

1. вклад в М17 по годам и месяцам (`vklad`); 2. статическая смесь (веса задним числом); 3. выбор (по строке, по бумаге-году);
4. множитель уровня поверх A2 (по бумаге, бумаге-году, бумаге-месяцу): QLIKE-оптимальный множитель группы c = mean(rv/f);
5. корреляции ошибок ln(rv/f) между компонентами (`korr`). Оценка идёт по `metr.m17` (одно определение М17).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metr
from .smes import KOMP, minimum_simpleksa

SHAG_POTOLKA = 0.0005
GOD = (2017, 2025)


def _stroki(P: pd.DataFrame, cols) -> pd.DataFrame:
    """Строки окна full, rv > 0, все прогнозы `cols` есть."""
    return P[metr.okno(P, GOD) & P[list(cols)].notna().all(axis=1)].reset_index(drop=True)


def m17_poteri(L, ticker) -> float:
    """М17 по ряду потерь строк: среднее по бумагам среднего по бумаге (независимо от `metr.m17`, для сверки потолков выбора)."""
    return float(pd.Series(np.asarray(L, dtype=float)).groupby(np.asarray(ticker)).mean().mean())


def vklad(P: pd.DataFrame, cols) -> pd.DataFrame:
    """Вклад в М17 по годам и месяцам (месяц 0 — год целиком): Σ потерь строк группы / (17·n бумаги); сумма по годам = М17; доля — к М17."""
    rows = []
    for c in cols:
        L = metr.poteri(P, c)
        m = metr.okno(P, GOD) & L.notna()
        d = P.loc[m, ["ticker", "date"]].assign(L=L[m])
        n = d.groupby("ticker")["L"].transform("size")
        d["v"] = d["L"] / (d["ticker"].nunique() * n)
        d["w"] = 1.0 / (d["ticker"].nunique() * n)
        d["god"], d["mes"] = d["date"].dt.year, d["date"].dt.month
        tot = d["v"].sum()
        for (g, mm), x in d.groupby(["god", "mes"]):
            rows.append(dict(ryad=c, god=int(g), mes=int(mm), vklad=x["v"].sum(), dolya=x["v"].sum() / tot, dolya_strok=x["w"].sum()))
        for g, x in d.groupby("god"):
            rows.append(dict(ryad=c, god=int(g), mes=0, vklad=x["v"].sum(), dolya=x["v"].sum() / tot, dolya_strok=x["w"].sum()))
    return pd.DataFrame(rows)


def _smes(f_log: bool, F: np.ndarray, rv, om):
    X = np.log(F) if f_log else F
    return minimum_simpleksa(X, rv, om, f_log, SHAG_POTOLKA)


def _f_smesi(F, w, log):
    return np.exp((np.log(F) * w).sum(axis=-1)) if log else (F * w).sum(axis=-1)


def staticheskie(P: pd.DataFrame) -> list:
    """Лучшие веса задним числом: общие и свои по бумагам, в уровнях и в логарифмах."""
    d = _stroki(P, [f"f_{c}" for c in KOMP])
    F, rv = d[[f"f_{c}" for c in KOMP]].to_numpy(float), d["rv"].to_numpy(float)
    nt = d["ticker"].nunique()
    n = d.groupby("ticker")["ticker"].transform("size").to_numpy(float)
    out = []
    for log in (False, True):
        wc = _smes(log, F, rv, 1.0 / (nt * n))
        W = np.tile(wc, (len(d), 1))
        e = d.assign(f_p=_f_smesi(F, W, log))
        out.append(dict(potolok="stat_obshchie", variant="log" if log else "ur", m17=metr.m17(e, "f_p", GOD), w=wc))
        W = np.empty((len(d), 3))
        ws = {}
        for t, ix in d.groupby("ticker").indices.items():
            ws[t] = _smes(log, F[ix], rv[ix], np.full(len(ix), 1.0 / len(ix)))
            W[ix] = ws[t]
        e = d.assign(f_p=_f_smesi(F, W, log))
        out.append(dict(potolok="stat_svoi", variant="log" if log else "ur", m17=metr.m17(e, "f_p", GOD), w=np.mean(list(ws.values()), axis=0)))
    return out


def vybor(P: pd.DataFrame) -> list:
    """Потолок выбора: лучшая компонента в каждой строке; лучшая по бумаге-году (задним числом)."""
    d = _stroki(P, [f"f_{c}" for c in KOMP])
    L = np.stack([metr.poteri(d, f"f_{c}").to_numpy() for c in KOMP], axis=1)
    out = [dict(potolok="vybor_stroka", variant="min_po_stroke", m17=m17_poteri(L.min(axis=1), d["ticker"]), w=None)]
    g = pd.DataFrame(L, columns=list(KOMP)).assign(t=d["ticker"].to_numpy(), y=d["date"].dt.year.to_numpy())
    srednee = g.groupby(["t", "y"])[list(KOMP)].transform("mean")
    vyb = srednee.to_numpy().argmin(axis=1)
    out.append(dict(potolok="vybor_bumaga_god", variant="min_srednej", m17=m17_poteri(L[np.arange(len(L)), vyb], d["ticker"]), w=None))
    return out


def kalibrovka(P: pd.DataFrame, col: str = "f_A2", imya: str = "kalibrovka") -> list:
    """Множитель уровня задним числом поверх `col`: c = mean(rv/f) по группе (минимум QLIKE по c), группы — бумага; бумага-год; бумага-месяц."""
    d = _stroki(P, [col])
    r = d["rv"] / d[col]
    t, y, mo = d["ticker"], d["date"].dt.year, d["date"].dt.month
    out = []
    for name, keys in (("bumaga", [t]), ("bumaga_god", [t, y]), ("bumaga_mes", [t, y, mo])):
        c = r.groupby(keys).transform("mean")
        out.append(dict(potolok=imya, variant=name, m17=metr.m17(d.assign(f_p=d[col] * c), "f_p", GOD), w=None))
    return out


def kontrol_konstanta(P: pd.DataFrame) -> list:
    """Контроль без модели (otbor_statistika п. 2а): те же множители поверх константы f = 1 — сколько даёт сама подгонка уровня по группе."""
    return kalibrovka(P.assign(f_const=1.0), "f_const", "kontrol_konstanta")


def korr(P: pd.DataFrame) -> pd.DataFrame:
    """Корреляции ошибок e = ln(rv/f) между компонентами: по всем строкам и среднее по бумагам; все годы и по годам."""
    d = _stroki(P, [f"f_{c}" for c in KOMP])
    e = pd.DataFrame({c: np.log(d["rv"] / d[f"f_{c}"]) for c in KOMP})
    e["t"], e["god"] = d["ticker"], d["date"].dt.year
    rows = []
    for a, b in (("harj", "lgbm"), ("harj", "xgb"), ("lgbm", "xgb")):
        for god, x in [("all", e)] + [(int(g), x) for g, x in e.groupby("god")]:
            pb = x.groupby("t")[[a, b]].apply(lambda z: z[a].corr(z[b]))
            rows.append(dict(para=f"{a}_{b}", god=god, korr_obshch=float(x[a].corr(x[b])), korr_po_bumagam=float(pb.mean()), n=len(x)))
    return pd.DataFrame(rows)
