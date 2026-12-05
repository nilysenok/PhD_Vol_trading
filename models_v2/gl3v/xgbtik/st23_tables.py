"""Лист Л10: чистые расчёты материалов главы 3 по кадрам (без чтения файлов).

Кадр XGBoost — как `sravn_data.load_xgb`: ticker, date (дата прогноза), tp (дата цели), rv, f, loss. Окна — `sravn_core.mask`: год ДАТЫ прогноза, цель не позже 31.12.2025, rv > 0.
Ряд для гибрида: окно full — дата прогноза 2017–2025 и цель ≤ 31.12.2025; test2019 — строки full с годом даты прогноза 2019. QLIKE строки считается только при rv > 0 и f > 0
(строки с rv ≤ 0 остаются в ряду как есть: решение о них — у потребителя; число таких строк — в RYADY.md).
"""
from __future__ import annotations

import pandas as pd

from . import sravn_core as C, sravn_md as T

RYAD_COLS = ["ticker", "date", "tdate", "h", "rv", "f"]
M17 = "М17"  # кириллическая «М», как в сводках


def ryad(x: pd.DataFrame, h: int, year: int | None = None) -> pd.DataFrame:
    """Ряд версии: строгое окно full (год даты 2017–2025, цель ≤ 31.12.2025), при `year` — только этот год даты прогноза."""
    y = x["date"].dt.year
    keep = y.between(C.YEARS[0], C.YEARS[-1]) & (x["tp"] <= C.CUT_FULL)
    if year is not None:
        keep &= y == year
    out = x.loc[keep, ["ticker", "date", "tp", "rv", "f"]].rename(columns={"tp": "tdate"})
    out.insert(3, "h", h)
    return out.sort_values(["ticker", "date"]).reset_index(drop=True)[RYAD_COLS]


def m17_file(df: pd.DataFrame) -> float:
    """М17 ряда из файла: QLIKE строк с rv > 0 и f > 0, среднее по бумаге, затем по 17 бумагам (не 17 — отказ)."""
    ok = df[(df["rv"] > 0) & (df["f"] > 0)]
    q = pd.Series(C.qlike(ok["rv"], ok["f"]), index=ok.index).groupby(ok["ticker"]).mean()
    return C.m17(q)


def year_rows(res: dict) -> list:
    """Строки PO_GODAM: по h — девять лет и итог 2017–2025 (окно full); М17 года считается только при 17 бумагах."""
    out = []
    for h in sorted(res):
        for _, r in res[h]["by_year"].iterrows():
            out.append([h, int(r["god"]), int(r["n_rows"]), int(r["n_tickers"]), r["m17_x"], r["m17_h"]])
        w = res[h]["windows"]["full"]
        out.append([h, "2017–2025", w["n_rows"], w["n_tickers"], w["m17_x"], w["m17_h"]])
    return out


def year_table(res: dict, md: bool) -> str:
    head = ["h", "год даты прогноза", "строк", "бумаг", "XGBoost", "HAR-J", "разность", "отношение, %", "лучше"]
    rows = []
    for h, g, n, nt, mx, mh in year_rows(res):
        rows.append([h, g, n, nt, T.f(mx, 4 if md else 6), T.f(mh, 4 if md else 6), T.f(mx - mh, 4 if md else 6), T.f(100.0 * mx / mh, 1 if md else 2), "XGBoost" if mx < mh else "HAR-J"])
    return T.md_table(head, rows) if md else T.csv_text(["h", "god_daty_prognoza", "strok", "bumag", "M17_XGBoost", "M17_HARJ", "raznost", "otnoshenie_pct", "luchshe"], rows)


def ticker_rows(M_by_h: dict) -> list:
    """Строки TIKERY: по h — 17 бумаг (QLIKE XGBoost full, 2019, dev; HAR-J full) и итог М17; M_by_h = {h: общий кадр `sravn_core.merge_pair`}."""
    out = []
    for h in sorted(M_by_h):
        M = M_by_h[h]
        full = C.per_ticker(M[C.mask(M, "full")])
        y19 = C.per_ticker(M[C.mask(M, "2019")])
        dev = C.per_ticker(M[C.mask(M, "dev")])
        for k in full.index:
            out.append([h, k, full.loc[k, "lx"], y19.loc[k, "lx"], dev.loc[k, "lx"], full.loc[k, "lh"]])
        out.append([h, M17, C.m17(full["lx"]), C.m17(y19["lx"]), C.m17(dev["lx"]), C.m17(full["lh"])])
    return out


def ticker_table(rows: list, md: bool) -> str:
    nd = 4 if md else 6
    body = [[h, k, T.f(a, nd), T.f(b, nd), T.f(c, nd), T.f(d, nd)] for h, k, a, b, c, d in rows]
    if md:
        return T.md_table(["h", "тикер", "XGBoost full", "XGBoost 2019", "XGBoost dev", "HAR-J full"], body)
    return T.csv_text(["h", "tiker", "XGBoost_full", "XGBoost_2019", "XGBoost_dev", "HARJ_full"], body)
