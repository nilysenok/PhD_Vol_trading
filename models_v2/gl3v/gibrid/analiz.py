"""Диагностика панелей гибрида для SVERKA.md: покрытие дат, расхождения ключей / rv / tp, пересчёт QLIKE из f (Z01)."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from . import chtenie as C, metr, panel as P, puti

PARY = list(itertools.combinations(P.KOMP, 2))
ZERNA = ["f_lgbm_z42", "f_lgbm_z43", "f_lgbm_z44"]


def pokrytie(p: pd.DataFrame, period: str, h: int) -> list:
    """Строка на компоненту: строк, бумаг, первая / последняя дата прогноза и цели, годы, строк до 2017 года, rv ≤ 0."""
    out = []
    for c in P.KOMP:
        s = p[p[f"in_{c}"]]
        if s.empty:
            out.append(dict(period=period, h=h, komp=c, stroki=0))
            continue
        out.append(dict(period=period, h=h, komp=c, stroki=len(s), bumag=s["ticker"].nunique(), data_min=s["date"].min().date(),
                        data_max=s["date"].max().date(), tp_min=s[f"tp_{c}"].min().date(), tp_max=s[f"tp_{c}"].max().date(),
                        gody=f"{s['god'].min()}–{s['god'].max()}", do_2017=int((s["date"] < "2017-01-01").sum()),
                        rv_le0=int((s[f"rv_{c}"] <= 0).sum())))
    return out


def klyuchi(p: pd.DataFrame, period: str, h: int) -> tuple[dict, pd.DataFrame]:
    """Сводка расхождений: строк только у части компонент, расхождения tp и rv на общих ключах; список ключей вне общего ядра."""
    s = dict(period=period, h=h, vsego=len(p))
    comps = [c for c in P.KOMP if p[f"in_{c}"].any()]
    nabor = p[[f"in_{c}" for c in comps]].apply(lambda r: "+".join(c for c in comps if r[f"in_{c}"]), axis=1)
    s["nabory"] = "; ".join(f"{k}: {n}" for k, n in nabor.value_counts().items())  # у каких компонент есть строка
    for a, b in PARY:
        both = p[f"in_{a}"] & p[f"in_{b}"]
        s[f"tp_ne_{a}_{b}"] = int((both & (p[f"tp_{a}"] != p[f"tp_{b}"])).sum())
        rel = (p.loc[both, f"rv_{a}"] - p.loc[both, f"rv_{b}"]).abs() / p.loc[both, f"rv_{b}"].abs().where(lambda x: x > 0, 1.0)
        s[f"rv_max_otn_{a}_{b}"] = float(rel.max()) if both.any() else float("nan")
        s[f"rv_ne_{a}_{b}"] = int((rel > 1e-12).sum())
    vse = p[[f"in_{c}" for c in comps]].all(axis=1)
    s["vse_komponenty_perioda"] = int(vse.sum())
    spisok = p.loc[~vse, ["ticker", "date", "tp", "rv", *[f"in_{c}" for c in P.KOMP]]].copy()
    spisok.insert(0, "h", h)
    spisok.insert(0, "period", period)
    return s, spisok


def m17_loss(p: pd.DataFrame, c: str, period: str, mask=None) -> float:
    """М17 по столбцу `loss_<c>` панели (потери из файла) на строках окна периода с rv > 0 (и маске `mask`)."""
    m = metr.okno(p, P.OKNO[period]) & p[f"loss_{c}"].notna() & p[f"in_{c}"]
    m = m if mask is None else m & mask
    return float(p[m].groupby("ticker")[f"loss_{c}"].mean().mean())


def qlike_proverka(p: pd.DataFrame, period: str, h: int) -> list:
    """Пересчёт QLIKE из f и rv против `loss` файла: макс. |Δ| по строкам и М17 обоими способами; LightGBM h5 — также по зёрнам."""
    out = []
    for c in P.KOMP:
        if not p[f"in_{c}"].any():
            continue
        s = p[p[f"in_{c}"] & (p[f"rv_{c}"] > 0)]
        mine = metr.qlike(s[f"f_{c}"], s[f"rv_{c}"])
        r = dict(period=period, h=h, komp=c, maks_dloss=float(np.nanmax(np.abs(mine - s[f"loss_{c}"]))),
                 m17_po_loss=m17_loss(p, c, period), m17_po_f=metr.m17(p[p[f"in_{c}"]], f"f_{c}", P.OKNO[period]))
        if c == "lgbm" and h == 5:
            r["m17_po_zernam"] = metr.m17(p[p["in_lgbm"]], ZERNA, P.OKNO[period])
            ls = pd.concat([pd.Series(metr.qlike(s[z], s["rv_lgbm"]), index=s.index) for z in ZERNA], axis=1)
            r["maks_dloss_zerna"] = float(np.nanmax(np.abs(ls.mean(axis=1) - s["loss_lgbm"])))
            gm = np.exp(np.log(s[ZERNA]).mean(axis=1))
            ident = s["rv_lgbm"] * ((1.0 / s[ZERNA]).mean(axis=1) - 1.0 / gm)  # loss зёрен − QLIKE(геом. f) = rv·(mean(1/f_s) − 1/f_geo) ≥ 0
            r["maks_ident"] = float(np.nanmax(np.abs((s["loss_lgbm"] - mine) - ident)))
            r["maks_f_ne_geom"] = float(np.nanmax(np.abs(np.log(s["f_lgbm"]) - np.log(gm))))
        out.append(r)
    return out


def m17_obshchie(p: pd.DataFrame, period: str) -> dict:
    """М17 каждой компоненты на общем ядре (`v_m17` панели): базовые числа гибрида на одних строках."""
    v = p["v_m17"]
    r = {c: m17_loss(p, c, period, v) for c in P.KOMP if p[f"in_{c}"].any()}
    r["stroki"] = int(v.sum())
    return r


def ryad_vs_poteri() -> list:
    """Для каждой пары (компонента, период, h): число строк, где файл ряда и файл потерь расходятся по ключам, f или rv."""
    out = []
    for comp in P.KOMP:
        for period in P.OKNO:
            for h in puti.HORIZONTY:
                ry, po = C.zagruzit(comp, period, h)
                if ry is None:
                    continue
                out.append(dict(komp=comp, period=period, h=h, stroki_ryad=len(ry), stroki_poteri=len(po),
                                rashozhdenij=C.sovpadenie_ryada(ry, po)))
    return out
