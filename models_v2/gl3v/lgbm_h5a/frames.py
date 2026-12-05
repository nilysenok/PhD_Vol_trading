"""Кадры по зёрнам: панель RV, ряд GF175 (f), КЛ1 PIT (F = f·c), якорь m252 и t⁺.

dev — панель ≤ 2021-12-31, ряды `_dev_` с датой ≤ последней даты, у которой t⁺ ≤ 2021-12-31. full (только `--gate`) — панель и ряды `_dev_` + `_add_` с датой < 2026-03-02;
КЛ1 — `kal.pit.factor` на кадре, отсортированном по (date, ticker), как у `lgbm_itog` (`t2019.calc.calibrate_raw`) и у диагностики.
t⁺ = дата 5-й следующей строки бумаги в панели (как `common.data._add_targets`); факт ряда обязан совпасть с RV панели в t⁺.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

from models_v2.gl3v.common.data import TICKERS
from models_v2.gl3v.kal import pit
from models_v2.gl3v.lgbm_h5a import layer, read, spec
from models_v2.gl3v.lgbm_t19 import calib

COLS = ["date", "ticker", "rv", "f"]
T19_TP_LAST = pd.Timestamp("2020-02-10")  # последняя дата цели строк 2019 года (lgbm_t19.cut.TARGET_LAST)


class World(NamedTuple):
    panel: pd.DataFrame  # date, ticker, rv, tp, y
    anchors: pd.DataFrame  # date, ticker, m252
    frames: list  # по зёрнам: date, ticker, rv, f, tp, F, m252


def panel(paths: spec.Paths, bound: pd.Timestamp, strict: bool, log: list) -> pd.DataFrame:
    """date, ticker, rv, tp, y (RV дня t⁺) 17 бумаг; предикат даты при чтении."""
    d = read.read(paths.panel(), ["date", "ticker", "rv"], bound, strict, log)
    P = d[d["ticker"].isin(TICKERS)]
    if set(P["ticker"]) != set(TICKERS):
        raise read.Refusal("в панели не все 17 бумаг")
    P = P.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = P.groupby("ticker")
    P["tp"], P["y"] = g["date"].shift(-spec.H), g["rv"].shift(-spec.H)
    return P


def seed_frame(d: pd.DataFrame, P: pd.DataFrame) -> pd.DataFrame:
    """Ряд зерна + t⁺ панели; F = f·КЛ1 PIT. Нет t⁺ или факт ≠ RV панели в t⁺ — отказ."""
    m = d.merge(P[["date", "ticker", "tp", "y"]], on=["date", "ticker"], how="left", validate="one_to_one")
    if m["tp"].isna().any() or not np.allclose(m["rv"], m["y"], rtol=spec.FACT_RTOL):
        raise read.Refusal("у строки ряда нет t⁺ в панели или факт ряда ≠ RV панели в t⁺")
    m = m.drop(columns="y").sort_values(["date", "ticker"]).reset_index(drop=True)
    m["F"] = m["f"].to_numpy(float) * pit.factor(m[["date", "ticker", "rv", "f", "tp"]], "KL1")
    return m


def dev_frames(paths: spec.Paths, log: list) -> World:
    P = panel(paths, spec.CUT_DEV, False, log)
    last = P[P["tp"].notna()].groupby("ticker")["date"].max()
    if last.nunique() != 1:
        raise read.Refusal("конец dev различается по бумагам")
    A, out = layer.anchor_m252(P), []
    for s in spec.SEEDS:
        d = read.read(paths.series("dev", s), COLS, last.iloc[0], False, log)
        out.append(layer.attach(read.guard_frame(seed_frame(d, P), spec.CUT_DEV, False, f"dev зерно {s}"), A))
    return World(P, A, out)


def full_frames(paths: spec.Paths, log: list) -> World:
    """Только `--gate`: ряды `_dev_` + `_add_` (окно после 2021) с датой < 2026-03-02; границу читает `read.forbidden_from()`."""
    lim = read.forbidden_from()
    P = panel(paths, lim, True, log)
    A, out = layer.anchor_m252(P), []
    for s in spec.SEEDS:
        d = pd.concat([read.read(paths.series(part, s), COLS, lim, True, log) for part in ("dev", "add")], ignore_index=True)
        out.append(layer.attach(read.guard_frame(seed_frame(d, P), lim, True, f"full зерно {s}"), A))
    return World(P, A, out)


def t19_frames(paths: spec.Paths, P: pd.DataFrame, A: pd.DataFrame, log: list) -> list:
    """Кадры замороженного протокола теста 2019 по зёрнам: пул (2017–2018, КЛ1 PIT по датам ≤ D_STAR) + строки 2019 года (КЛ1 заморожен на D_STAR), по (date, ticker)."""
    out = []
    for s in spec.SEEDS:
        p = paths.t19(s)
        d = pd.read_parquet(p)
        log.append({"file": str(p), "bound": f"t⁺ ≤ {T19_TP_LAST.date()}", "rows": int(len(d))})
        d["date"], d["tp"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tp"])
        if d["tp"].max() > T19_TP_LAST:
            raise read.Refusal(f"ряд теста 2019: t⁺ {d['tp'].max().date()} позже {T19_TP_LAST.date()}")
        hist = d[d["year"] < 2019].sort_values(["date", "ticker"]).reset_index(drop=True)
        c = calib.frozen_factor(hist)
        t = d[d["year"] == 2019].reset_index(drop=True)
        y = t.merge(P[["date", "ticker", "y"]], on=["date", "ticker"], how="left", validate="one_to_one")["y"]
        if not np.allclose(t["rv"], y, rtol=spec.FACT_RTOL):
            raise read.Refusal("факт теста 2019 ≠ RV панели в t⁺")
        cols = ["date", "ticker", "rv", "f", "tp"]
        h = hist[hist["date"] <= spec.D_STAR].reset_index(drop=True)
        past = h.assign(F=h["f"].to_numpy(float) * pit.factor(h[cols], "KL1"))[cols + ["F"]]
        test = t.assign(F=t["f"].to_numpy(float) * c)[cols + ["F"]]
        z = pd.concat([past.assign(part="pul"), test.assign(part="test")], ignore_index=True)
        out.append(layer.attach(z.sort_values(["date", "ticker"], kind="stable").reset_index(drop=True), A))
    return out
