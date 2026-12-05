"""Самопроверка входов сравнения: ряды HAR-J воспроизводят числа их README / ITOG.md, XGBoost — числа VYBOR.csv, общая модель — S2_ITOG.csv / S2_2019.csv.

HAR-J М17 считается функциями проекта (`common.evalq.align`, `common.m17`) в окне, описанном в README ряда: годы ДАТЫ ПРОГНОЗА 2017–2025, строки с целью в 2026 остаются,
rv ≤ 0 исключаются `align`. Тест 2019 «по определению диссертации» (отдельный прогон, ряды `K11.Jl15.T2019_h*.parquet`) — файлов нет ни в ветке gl3-v-harj, ни в этой копии:
эти три числа НЕ воспроизводятся (строка со статусом «не воспроизведено»); воспроизводится 2019 из общего ряда full (ITOG.md, разд. 4, столбец «строки общего ряда»).
"""
from __future__ import annotations

import csv

import pandas as pd

from models_v2.gl3v.common import evalq, m17 as pm17

from . import sravn_core as C
from . import sravn_data as D
from .consts import ROOT

HARJ_FULL = {1: 0.488425, 5: 0.725221, 22: 0.882000}  # README ряда, «Самопроверка»
HARJ_2019_OBSHCHIJ = {1: 0.300424, 5: 0.406239, 22: 0.460999}  # ITOG2/ITOG.md, разд. 4, «М17_2019_строки_общего_ряда»
HARJ_2019_OTDELNYJ = {1: 0.300500, 5: 0.406838, 22: 0.464379}  # отдельный прогон: файлов нет
S2_ITOG, S2_2019 = ROOT / "docs/plany/xgb/spec/S2_ITOG.csv", ROOT / "docs/plany/xgb/spec/S2_2019.csv"
SPEC_ID = {1: "UPR8.XG1.I120", 5: "LAD.XG5.XL6.К1", 22: "UPR8.XG22.L6"}


def m17_project(df: pd.DataFrame, years) -> float:
    """М17 ряда (date, ticker, rv, f) функциями проекта по годам даты прогноза `years`."""
    d = df[pd.to_datetime(df["date"]).dt.year.isin(list(years))][["date", "ticker", "rv", "f"]]
    L = evalq.align({"a": d})
    return float(pm17.m17(pm17.per_ticker(L, ["a"], list(years)))["a"])


def _row(name: str, got, expected, tol: float, note: str = "") -> dict:
    ok = got is not None and abs(got - expected) <= tol
    return {"proverka": name, "poluchili": got, "ozhidali": expected, "dopusk": tol, "status": "совпало" if ok else "РАСХОЖДЕНИЕ", "primechanie": note}


def _s2(path, h: int, key: str) -> float:
    with open(path, newline="", encoding="utf-8") as f:
        r = [r for r in csv.DictReader(f) if r["spec"] == "cur" and r["spec_id"] == SPEC_ID[h] and int(r["h"]) == h]
    return float(r[0][key])


def vybor_numbers(h: int) -> dict:
    with open(D.VYBOR, newline="", encoding="utf-8") as f:
        r = [r for r in csv.DictReader(f, delimiter=";") if r["kartina"] == D.KARTINA and int(r["h"]) == h][0]
    return {k: float(r[k].replace(",", ".")) for k in ("M17_dev", "M17_full", "M17_2019")}


def harj_rows(h: int, hj: pd.DataFrame) -> list:
    out = [_row(f"HAR-J sha256 h{h}", float(D.sha_file(D.HARJ_DIR / f'HARJ_K11.Jl15_h{h}.parquet') == D.HARJ_SHA[h]), 1.0, 0.0, "README ряда")]
    out.append(_row(f"HAR-J М17 full h{h}", m17_project(hj, C.YEARS), HARJ_FULL[h], 5e-7, "окно README: годы даты 2017–2025, цели 2026 внутри"))
    out.append(_row(f"HAR-J М17 2019 (строки общего ряда) h{h}", m17_project(hj, (2019,)), HARJ_2019_OBSHCHIJ[h], 5e-7, "ITOG2/ITOG.md, разд. 4"))
    out.append({"proverka": f"HAR-J тест 2019 отдельным прогоном h{h}", "poluchili": None, "ozhidali": HARJ_2019_OTDELNYJ[h], "dopusk": None,
                "status": "не воспроизведено", "primechanie": "файлов отдельного прогона (K11.Jl15.T2019_h*.parquet) нет ни в gl3-v-harj, ни в копии"})
    return out


def xgb_rows(h: int, x: pd.DataFrame, M: pd.DataFrame) -> list:
    """XGBoost против VYBOR.csv (4 знака) и совпадение числа на общих строках с числом по собственному ряду."""
    v = vybor_numbers(h)
    dev = x[(x["date"].dt.year <= 2021) & (x["tp"] <= C.CUT_DEV)]
    own = {"M17_dev": m17_project(dev, range(2017, 2022)), "M17_full": m17_project(x, C.YEARS), "M17_2019": m17_project(x, (2019,))}
    pair = {"M17_dev": C.evaluate_window(M, "dev", h)["m17_x"], "M17_full": C.evaluate_window(M, "full", h)["m17_x"], "M17_2019": C.evaluate_window(M, "2019", h)["m17_x"]}
    out = [_row(f"XGBoost {k} h{h} против VYBOR.csv", own[k], v[k], 5.1e-5, "4 знака в VYBOR.csv") for k in own]
    out += [_row(f"XGBoost {k} h{h}: общие строки = собственный ряд", pair[k], own[k], 1e-12, "строки с целью 2026 у XGBoost нет в ячейках") for k in own]
    return out


def obshchaya_rows(h: int, xo: pd.DataFrame) -> list:
    """Общая модель: М17 full и 2019 по потерям среднего зёрен (потери — столбец loss) против S2_ITOG.csv / S2_2019.csv."""
    d = xo.assign(year=xo["date"].dt.year)
    q = lambda ys: float(d[d["year"].isin(ys)].groupby("ticker")["loss"].mean().mean())  # noqa: E731
    return [_row(f"общая модель М17 full h{h} против S2_ITOG.csv", q(C.YEARS), _s2(S2_ITOG, h, "M17"), 1e-9),
            _row(f"общая модель М17 2019 h{h} против S2_2019.csv", q((2019,)), _s2(S2_2019, h, "M17_2019"), 1e-9)]
