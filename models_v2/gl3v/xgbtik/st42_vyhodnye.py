"""Лист ЗК-Л1: запрет поправки деревьев по дню недели (блок X-032, п. 2) — какие даты он задел. Правило — `krug_11/KARTOCHKA_K11.md` п. 3, код — `st35_derive.weekend_mask`/`assemble`.

Правило: у строки с ДАТОЙ ПРОГНОЗА в субботу или воскресенье (weekday ≥ 5) ŷ (ln прогноза) = ŷ опоры `lxc62g` без деревьев, при любой доле (и при u = 100); день недели — по дате прогноза, не по дате цели.
Условия не зависят от горизонта: код `st35_derive` без `if h`, в ячейках версии каждого из h 1, 5, 22 одно и то же число строк (`n_test_weekend`). «Задел» = прогноз версии на этой строке — опора; в форме версии
(`f` ряда) он отличается от `f` опоры только на сдвиг s² (у версии и опоры свои остатки валидации).
Источники: даты и строки — панель проекта (`matrica_234.parquet`, 2017–2025, по бумагам), пометки — календарь торгов MOEX `data/calendar/torgovye_dni_moex.csv` (кончается 30.12.2024: дата выходного дня в нём —
«рабочая суббота (перенос)», иначе — «торги выходного дня»); сверка — `repl` рядов `ryady_x026` и сумма `n_test_weekend` по ячейкам версии. Расхождение любой сверки — `Refusal`.
"""
from __future__ import annotations

import json

import pandas as pd

from models_v2.gl3v.xgbtik import st37_data as DT, st37_dm as D, st37_tabl as T
from models_v2.gl3v.xgbtik.consts import CELLS, DIR, MATRIX, ROOT

CALENDAR = ROOT / "data/calendar/torgovye_dni_moex.csv"
RYADY = DIR / "ryady_x026"
KEY_COL = "date"  # день недели — по дате ПРОГНОЗА (мутант: по дате цели)
YEARS = tuple(range(2017, 2026))
DOW = {5: "суббота", 6: "воскресенье"}
WORK_SAT, WEEKEND_TRADE = "рабочая суббота (перенос)", "торги выходного дня"


def panel_rows() -> pd.DataFrame:
    """Строки панели: (date, ticker) с датой прогноза 2017–2025 — те же, что у рядов `ryady_x026` (39492 на горизонт)."""
    m = pd.read_parquet(MATRIX, columns=["date", "ticker"])
    return m[(m["date"] >= f"{YEARS[0]}-01-01") & (m["date"] <= f"{YEARS[-1]}-12-31")].reset_index(drop=True)


def calendar_days() -> set:
    """Торговые дни календаря MOEX (строки позже 31.12.2025 не читаются)."""
    d = pd.read_csv(CALENDAR, parse_dates=["date"])
    return set(d.loc[d["date"] <= f"{YEARS[-1]}-12-31", "date"])


def weekend_table(df: pd.DataFrame, cal: set, col: str = None) -> pd.DataFrame:
    """Даты-выходные по столбцу `col` (по умолчанию `KEY_COL`): дата, день недели, число бумаг со строкой, год, пометка."""
    col = col or KEY_COL
    w = df[pd.DatetimeIndex(df[col]).weekday >= 5]
    g = w.groupby(col)["ticker"].nunique().sort_index()
    return pd.DataFrame({"data": g.index, "den": [DOW[x.weekday()] for x in g.index], "bumag": g.to_numpy(), "god": [x.year for x in g.index],
                         "pometka": [WORK_SAT if x in cal else WEEKEND_TRADE for x in g.index]}).reset_index(drop=True)


def by_year(table: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """По годам 2017–2025: строк года на горизонт, дат-выходных, строк, доля %, суббот, воскресений, рабочих суббот (дат)."""
    rows = []
    for y in YEARS:
        t, n = table[table["god"] == y], int((df["date"].dt.year == y).sum())
        k = int(t["bumag"].sum())
        rows.append({"god": y, "strok_goda": n, "dat": len(t), "strok": k, "dolya_pct": 100.0 * k / n if n else float("nan"), "sb": int((t["den"] == "суббота").sum()), "vs": int((t["den"] == "воскресенье").sum()),
                     "rab_sb": int((t["pometka"] == WORK_SAT).sum())})
    return pd.DataFrame(rows)


def lone_saturdays(table: pd.DataFrame, cal: set) -> list:
    """Субботы после конца календаря без воскресной сессии на следующий день: признак для сверки с производственным календарём (не вывод)."""
    end, days = max(cal), set(table["data"])
    return [x for x, d in zip(table["data"], table["den"]) if d == "суббота" and x > end and x + pd.Timedelta(days=1) not in days]


def ryady(h: int) -> pd.DataFrame:
    return pd.read_parquet(RYADY / f"XGB_X026_h{h}.parquet", columns=["ticker", "date", "tp", "f", "opora", "repl"])


def cells_weekend(stage: str, h: int) -> int:
    """Сумма `n_test_weekend` по ячейкам ступени (17 бумаг × якоря 2017–2025) на горизонте h; правило записано в мете каждой ячейки."""
    s = 0
    for p in sorted((CELLS / stage).glob(f"*_h{h}_*.json")):
        m = json.loads(p.read_text())
        if "weekend_rule" not in m:
            raise D.Refusal(f"{p.name}: в мете нет weekend_rule")
        s += int(m["n_test_weekend"])
    return s


def per_h_check(h: int, stage: str, table: pd.DataFrame) -> dict:
    """Сверка горизонта h: `repl` ряда = строки панели по датам и бумагам; сумма по ячейкам; сдвиг `f` против `opora` на задетых строках (|f / opora − 1|: медиана, максимум)."""
    r = ryady(h)
    rp, cw = r[r["repl"]], cells_weekend(stage, h)
    by_date = rp.groupby("date")["ticker"].nunique().sort_index()
    if len(rp) != int(table["bumag"].sum()) or list(by_date.index) != list(table["data"]) or list(by_date.to_numpy()) != list(table["bumag"]) or cw != len(rp):
        raise D.Refusal(f"h{h}: repl ({len(rp)}), ячейки ({cw}) и панель ({int(table['bumag'].sum())}) не совпали")
    d = (rp["f"] / rp["opora"] - 1.0).abs()
    return {"h": h, "stage": stage, "repl": len(rp), "cells": cw, "dates": len(by_date), "med_shift": float(d.median()), "max_shift": float(d.max()), "n_rows": len(r)}


def compute() -> dict:
    df, cal = panel_rows(), calendar_days()
    table = weekend_table(df, cal)
    vyb = DT.vybor()
    pre = table[table["god"] < YEARS[-1]]
    cal_wk = sorted(x for x in cal if x.weekday() >= 5 and x.year >= YEARS[0])  # выходные даты календаря с 2017 года (календарь кончается 2024-12-30)
    return {"table": table, "years": by_year(table, df), "checks": [per_h_check(h, vyb[h]["stupen"], table) for h in DT.HS], "lone": lone_saturdays(table, cal), "cal_end": max(cal),
            "cal_match": cal_wk == list(pre["data"]), "cal_wk": cal_wk,
            "shas": {"data/calendar/torgovye_dni_moex.csv": DT.sha_of(CALENDAR), "matrica_234.parquet": DT.sha_of(MATRIX), **{f"ryady_x026/XGB_X026_h{h}.parquet": DT.sha_of(RYADY / f"XGB_X026_h{h}.parquet") for h in DT.HS}},
            "version": vyb}


def years_rows(res: dict) -> list:
    rows = [f"{'год':5s}{'всего':>6s}{'дат':>5s}{'задето':>7s}{'доля,%':>8s}{'сб':>4s}{'вс':>4s}{'раб.сб':>7s}"]
    for _, r in res["years"].iterrows():
        rows.append(f"{int(r['god']):<5d}{int(r['strok_goda']):>6d}{int(r['dat']):>5d}{int(r['strok']):>7d}{T.fc(r['dolya_pct'], 1):>8s}{int(r['sb']):>4d}{int(r['vs']):>4d}{int(r['rab_sb']):>7d}")
    y = res["years"]
    rows.append(f"{'всего':5s}{int(y['strok_goda'].sum()):>6d}{int(y['dat'].sum()):>5d}{int(y['strok'].sum()):>7d}{T.fc(100.0 * y['strok'].sum() / y['strok_goda'].sum(), 1):>8s}"
                 f"{int(y['sb'].sum()):>4d}{int(y['vs'].sum()):>4d}{int(y['rab_sb'].sum()):>7d}")
    return rows


def dates_rows(res: dict, years) -> list:
    t = res["table"]
    return [f"{x['data'].date()} {x['den']:12s}{int(x['bumag']):>3d}  {x['pometka']}" for _, x in t[t["god"].isin(years)].iterrows()]


def check_rows(res: dict) -> list:
    rows = [f"{'h':>3s} {'ступень версии':15s}{'repl':>6s}{'ячейки':>8s}{'дат':>5s}"]
    rows += [f"{c['h']:>3d} {c['stage']:15s}{c['repl']:>6d}{c['cells']:>8d}{c['dates']:>5d}" for c in res["checks"]]
    rows += ["", f"{'h':>3s}  |f/опора − 1| на задетых: медиана, макс"] + [f"{c['h']:>3d}  {T.fc(100 * c['med_shift'], 3)} %  {T.fc(100 * c['max_shift'], 3)} %" for c in res["checks"]]
    return rows
