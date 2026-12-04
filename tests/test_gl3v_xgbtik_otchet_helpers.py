"""Общие средства тестов отчёта круга xgbtik: синтетические ячейки с известной потерей и брутфорс-ответ.

Ячейка (ступень, бумага k, h, год y): 4 строки — j0 (01.03, t⁺ 08.03), j1 (01.06, t⁺ 08.06), j2 (30.12, t⁺ 05.01 следующего года),
j3 (01.09, цель неизвестна: rv и tdate пусты). rv = 1, ŷ = −ln r, поэтому r = rv / f известно заранее: r = sc · (1 + 0,1k + 0,05 (y − 2017)),
у j2 — в 5 раз больше; поправка формы T2a/T2b сдвигает r на exp(−s²/2).
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import store
from models_v2.gl3v.xgbtik.consts import STAGES

TICKERS = list(data.TICKERS)
S2TR, S2VAL = 0.4, 0.2
YEARS = range(2017, 2026)
SHIFT = {"exp": 0.0, "T2a": S2TR / 2, "T2b": S2VAL / 2}


def ql(r: float) -> float:
    return r - math.log(r) - 1.0


def ratio(k: int, y: int, j: int, sc: float) -> float:
    return sc * (1.0 + 0.1 * k + 0.05 * (y - 2017)) * (1.0 if j < 2 else 5.0)


def cell_rows(t: str, k: int, y: int, sc: float) -> pd.DataFrame:
    d = [f"{y}-03-01", f"{y}-06-01", f"{y}-12-30", f"{y}-09-01"]
    tp = [f"{y}-03-08", f"{y}-06-08", f"{y + 1}-01-05", None]
    return pd.DataFrame({"ticker": t, "date": pd.to_datetime(d), "tdate": pd.to_datetime(tp), "rv": [1.0, 1.0, 1.0, np.nan],
                         "y": 0.0, "yhat": [-math.log(ratio(k, y, j, sc)) for j in range(4)], "s2_tr": S2TR, "s2_val": S2VAL})


def make_stage(root, stage: str, sc=lambda h: 1.0, hs=(1, 5, 22), years=YEARS, skip=None) -> None:
    """Записывает ячейки ступени; `skip` — (бумага, h, год) одной ячейки, которую не писать (неполная ступень)."""
    for h in hs:
        for y in years:
            if STAGES[stage][1]:
                rows = pd.concat([cell_rows(t, k, y, sc(h)) for k, t in enumerate(TICKERS)], ignore_index=True)
                store.save(rows, {"stage": stage, "ticker": "ALL", "h": h, "year": y}, "k", root)
                continue
            for k, t in enumerate(TICKERS):
                if skip != (t, h, y):
                    store.save(cell_rows(t, k, y, sc(h)), {"stage": stage, "ticker": t, "h": h, "year": y}, "k", root)


def brute(sc: float, form: str, win: str) -> dict:
    """Независимый расчёт: бумага -> средняя потеря строк окна. full — t⁺ ≤ 2025; dev — год даты ≤ 2021 и t⁺ ≤ 2021; 2019 — год даты 2019."""
    out = {}
    for k, t in enumerate(TICKERS):
        v = []
        for y in YEARS:
            for j in range(3):
                ty = y + 1 if j == 2 else y
                ok = {"full": ty <= 2025, "dev": y <= 2021 and ty <= 2021, "2019": y == 2019}[win]
                if ok:
                    v.append(ql(ratio(k, y, j, sc) * math.exp(-SHIFT[form])))
        out[t] = sum(v) / len(v)
    return out


def m17(per: dict) -> float:
    return sum(per.values()) / len(per)


def make_ctx(P, root, targets: dict | None = None):
    """Контекст путей во временном каталоге; время идёт на минуту за вызов; sha — заглушки."""
    root.mkdir(parents=True, exist_ok=True)
    doc = root / "doc"
    doc.mkdir(exist_ok=True)
    t = targets or {("full", 1): 0.5, ("full", 5): 0.5, ("full", 22): 0.5, ("test2019", 1): 0.5, ("test2019", 5): 0.5, ("test2019", 22): 0.5}
    (root / "TSELI.csv").write_text("id,h,value,source\n" + "".join(f"{w},{h},{v},x\n" for (w, h), v in t.items()))
    (root / "S2_ITOG.csv").write_text("spec,spec_id,h,n_rows,D1,M17\n" + "".join(
        f"{s},{i}{h},{h},1,{0.4 + h / 100},{0.5 + h / 100}\n" for s, i in (("orig", "orig_h"), ("cur", "cur_h")) for h in (1, 5, 22)))
    tick = iter(range(10 ** 6))
    return P.Ctx(cells=root / "cells", doc=doc, tseli=root / "TSELI.csv", s2itog=root / "S2_ITOG.csv",
                 now=lambda: datetime(2026, 12, 5, 10, 0, 0) + timedelta(minutes=next(tick)), shas=lambda: ("shavh", "shakod"))
