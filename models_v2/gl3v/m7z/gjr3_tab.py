"""Таблицы отчёта Р3-GJR: строки «печать / исправленные» (п. 2), сопоставимость выборок (п. 3), DM и Холм (п. 5). Только чтение сохранённых рядов.

Единица владельцу — QLIKE и проценты разности. Общие ключи — `gjr3_data.common_L` (одна `align`, строки с RV ≤ 0 исключены у всех).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17, stats

from . import gjr3_data as GD
from ..m7 import spec

ROWS2019 = ("printed", "print", "noirao", "gjrz", "gjrd", "sym", "final")
ROWS_ROLL = ("print", "noirao", "gjr_m7", "gjrz", "gjrd", "sym", "final")
CMP = ("gjrz", "gjrd", "sym", "final", "xgb", "lgb")
FAMILY = ("gjrz", "gjrd", "sym")


def m17_of(L, names, years) -> pd.Series:
    return m17.m17(m17.per_ticker(L, list(names), years))


def rows_table() -> pd.DataFrame:
    """window, h, series, n_keys, m17, d1, m17_ex_irao (среднее по 16 бумагам без IRAO — для объяснения печати)."""
    out = []
    for win, (scope, years) in GD.WINDOWS.items():
        names = ROWS2019 if win == "тест 2019" else ROWS_ROLL
        for h in spec.HORIZONS:
            L, _, n = GD.common_L(names, scope, h, years)
            T = m17.per_ticker(L, list(names), years)
            q, d1, q16 = m17.m17(T), evalq.d1(L, list(names), years), T.drop(index="IRAO").mean()
            out += [{"window": win, "h": h, "series": s, "n_keys": n, "m17": q[s], "d1": float(d1[s]), "m17_ex_irao": q16[s]} for s in names]
    return pd.DataFrame(out)


def keys_table() -> pd.DataFrame:
    """Число ключей (дата, бумага) каждого ряда по бумагам и окнам (до общего набора) и число ключей общего набора."""
    out = []
    for win, (scope, years) in GD.WINDOWS.items():
        if win == "тест 2019":
            continue
        for h in spec.HORIZONS:
            _, _, ncom = GD.common_L(CMP, scope, h, years)
            for s in CMP:
                d = GD.load(s, scope, h)[0]
                d = d[d["date"].dt.year.isin(years) & (d["rv"] > 0)]
                c = d.groupby("ticker").size()
                out += [{"window": win, "h": h, "series": s, "ticker": t, "n_keys": int(v), "n_common_all": ncom} for t, v in c.items()]
    return pd.DataFrame(out)


def common_table() -> pd.DataFrame:
    """М17 и D1 на общем наборе ключей шести рядов (GJRZ, GJRD, GARCH, FINAL, XGBoost, LightGBM) и на своих ключах каждого ряда."""
    out = []
    for win, (scope, years) in GD.WINDOWS.items():
        if win == "тест 2019":
            continue
        for h in spec.HORIZONS:
            L, cnt, ncom = GD.common_L(CMP, scope, h, years)
            q, d1 = m17_of(L, CMP, years), evalq.d1(L, list(CMP), years)
            for s in CMP:
                Ls, _, nown = GD.common_L((s,), scope, h, years)
                out.append({"window": win, "h": h, "series": s, "n_own": nown, "n_common": ncom, "m17_common": q[s], "d1_common": float(d1[s]),
                            "m17_own": float(m17_of(Ls, (s,), years)[s])})
    return pd.DataFrame(out)


def stats_table(n_own: int) -> pd.DataFrame:
    """DM каждой строки семейства против HAR-J FINAL (положительное t — строка лучше FINAL), Холм по m = 9 в окне и по N программы (свой ключ)."""
    out = []
    for win, (scope, years) in GD.WINDOWS.items():
        if win == "тест 2019":
            continue
        rows = []
        for h in spec.HORIZONS:
            L, _, n = GD.common_L(FAMILY + ("final",), scope, h, years)
            for s in FAMILY:
                d = stats.dm(L, "final", s, h)
                qf = float(L["final"].mean())
                rows.append({"window": win, "h": h, "series": s, "n": d["n"], "T": d["T"], "mean_diff": d["mean_diff"],
                             "pct_of_final": 100.0 * d["mean_diff"] / qf, "t_nw": d["nw"]["t"], "lag": d["nw"]["lag"], "p1": d["nw"]["p1"]})
        p = np.array([r["p1"] for r in rows])
        for r, a, b in zip(rows, stats.holm(p), stats.holm(p, n_own)):
            out.append({**r, "p_holm_m9": float(a), "p_holm_N": float(b), "N": n_own})
    return pd.DataFrame(out)


def steps_table() -> pd.DataFrame:
    """Статусы шагов подгонки (бумага × год): ok / fallback / none — GJRZ и GARCH(1,1); сбои подгонки по бумагам."""
    out = []
    for key, pre in (("gjrz", "M7-GJRZ"), ("sym", "M7-GJR3-SYM")):
        for scope in ("dev", "full"):
            s = pd.read_csv(spec.OUT / f"{pre}-{scope}_steps.csv")
            for st, g in s.groupby("status"):
                out.append({"series": key, "scope": scope, "status": st, "cells": len(g), "tickers": ",".join(sorted(g["ticker"].unique()))})
    return pd.DataFrame(out)


def k2_table() -> pd.DataFrame:
    """Контроль к2: реальная М17, сдвинутые (среднее, минимум, максимум), p по распределению; из `M7-GJR3-K2.csv`."""
    k = pd.read_csv(spec.OUT / "M7-GJR3-K2.csv")
    out = []
    for (scope, h), g in k.groupby(["scope", "h"], sort=False):
        real, sh = g[g["draw"] == 0].iloc[0], g[g["draw"] > 0]["m17"]
        out.append({"window": "dev 2017–2021" if scope == "dev" else "full 2017–2025", "h": h, "m17_real": real["m17"], "shift_mean": sh.mean(),
                    "shift_min": sh.min(), "shift_max": sh.max(), "p": real["p"], "n_draw": len(sh)})
    return pd.DataFrame(out)
