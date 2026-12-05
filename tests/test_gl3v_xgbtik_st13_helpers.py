"""Общие средства тестов st13 (сверка X-017): синтетика st12 (опора «o») с «аномальными» целями на исключаемых строках и независимый пересчёт с исключением.

Список пар синтетики (бумага BBB, если не сказано иное): h5 — 8 дней февраля 2015 (обучение у всех якорей), по 5 дней в 2017 и 2018 (для якоря 2018 это валидационный и прогнозный год:
в обучении они не участвуют, исключение их не касается); h1 — 6 дней июня 2015; h22 — 6 дней сентября 2015; AAA h5 — 6 дней мая 2015. На строках обучения списка цель h умножена на 1000
(строка заметно искажает опору и деревья, пока она в обучении). Независимый пересчёт `oracle_x` — копия `T.oracle` (явные циклы numpy + МНК + xgboost напрямую) с маской исключения.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import test_gl3v_xgbtik_st12_helpers as T
import xgboost as xgb

from models_v2.gl3v.xgbtik import consts

EPS = consts.EPS
HEAD = ["бумага", "дата_t", "дата_цели", "горизонт", "причина", "дефектный_день", "k"]


def days(start: str, n: int) -> list:
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range(start, periods=n)]


SPEC = {("BBB", 5): days("2015-02-02", 8) + days("2017-03-01", 5) + days("2018-03-01", 5), ("BBB", 1): days("2015-06-01", 6), ("BBB", 22): days("2015-09-01", 6),
        ("AAA", 5): days("2015-05-04", 6)}


def pairs(spec=SPEC) -> list:
    return sorted((t, d, h) for (t, h), ds in spec.items() for d in ds)


def write_list(path: Path, spec=SPEC, dup: bool = False, tp_by_h=None) -> Path:
    """CSV списка в формате harj; дата цели — +1 торговый день (в тестах списка не сверяется с панелью, кроме `check_targets`); dup — пара с двумя причинами (две строки)."""
    rows = [[t, d, (pd.Timestamp(d) + pd.offsets.BDay(h)).strftime("%Y-%m-%d"), h, "причина", d, 0] for t, d, h in pairs(spec)]
    if dup and rows:
        rows.append(rows[0][:4] + ["вторая причина", rows[0][5], 3])
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEAD)
        w.writerows(rows)
    return path


def anomalous(df: pd.DataFrame, spec=SPEC) -> pd.DataFrame:
    """Цель h строк обучения списка (даты ≤ 2016) умножена на 1000."""
    df = df.copy()
    for (t, h), ds in spec.items():
        ix = df.index[(df["ticker"] == t) & df["date"].isin(pd.to_datetime([d for d in ds if d < "2017"]))]
        df.loc[ix, f"y{h}"] = df.loc[ix, f"y{h}"] * 1000.0
    return df


def panel(spec=SPEC) -> pd.DataFrame:
    return anomalous(T.spanel("o"), spec)


def excl_dates(spec, ticker: str, h: int) -> pd.DatetimeIndex:
    return pd.to_datetime(spec.get((ticker, h), []))


def oracle_x(df, ticker, h, gran, cols, p, n, excl) -> tuple:
    """Как `T.oracle` (var = o), но строки обучения с датой t из `excl` исключены из МНК опоры, среднего fb, деревьев и s² обучающей части.

    Возвращает (прогноз строк по дате, строки, коэффициенты, fb, s²-обуч, число исключённых строк обучения)."""
    full = df[df["ticker"] == ticker].sort_values("date").reset_index(drop=True)
    for k, v in T.comps12(full["rv"], full["rsv_neg"], full["volume"]).items():
        full[k] = v
    d = full[full[f"y{h}"].notna()].reset_index(drop=True)
    y = np.log(d[f"y{h}"].to_numpy() + EPS)
    ex = d["date"].isin(excl).to_numpy()
    tr = (d[f"tp{h}"] < T.jan(gran)).to_numpy() & ~ex
    x = d[["d0", "w0", "m0"]].to_numpy(float)
    with np.errstate(all="ignore"):
        lx = np.log(np.where(x > 0, x, np.nan))
    X = np.column_stack([np.ones(len(d)), lx[:, 0], lx[:, 1], lx[:, 2], d["sn0"].to_numpy(), d["v0"].to_numpy()])
    ok = np.isfinite(X).all(axis=1)
    coef = np.linalg.lstsq(X[tr & ok], y[tr & ok], rcond=None)[0]
    fb = float(y[tr].mean())
    with np.errstate(all="ignore"):
        base = np.where(ok, np.nan_to_num(X) @ coef, fb)
    prm = {**consts.FIXED, **p, "max_depth": int(p["max_depth"]), "base_score": 0.0, "nthread": 1}
    bst = xgb.train(prm, xgb.DMatrix(d.loc[tr, cols].to_numpy(np.float32), label=y[tr], base_margin=base[tr], missing=np.nan), n)
    pred = bst.predict(xgb.DMatrix(d[cols].to_numpy(np.float32), base_margin=base, missing=np.nan))
    r = (d[f"y{h}"].to_numpy() > 0) & tr
    s2 = float(np.var((y - pred)[r], ddof=1))
    n_ex = int((ex & (d[f"tp{h}"] < T.jan(gran)).to_numpy()).sum())
    return pd.Series(pred, index=d["date"]), d, coef, fb, s2, n_ex
