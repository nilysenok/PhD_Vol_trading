"""Режимы σ и скачков с порогами только из прошлого (PIT): порог месяца M — квантили значений строк с датой < 1-го числа M.

σ-режим — терцили ln(rv_m) (среднее RV за 22 дня, как в диссертации лаг 1); скачки — доля скачка в RV вчера, jump_lag1/rv_d, выше PIT-квантиля 0,75.
Панель — `data.load('full')`, столбцы строк только с датой ≤ 2025-12-31; прогрев порогов — 2016 год и ≥ MIN_N прошлых строк (иначе режим «средний»).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..common import data

MIN_N = 500
SIG_Q, JMP_Q = (1 / 3, 2 / 3), (0.75,)


def pit_thresholds(date, x, qs, min_n: int = MIN_N, future: bool = False) -> np.ndarray:
    """Порог для строки: квантили x по строкам с датой < начала месяца её даты (NaN, если прошлых строк < min_n). future=True — МУТАНТ: вся выборка."""
    d = pd.to_datetime(pd.Series(np.asarray(date))).reset_index(drop=True)
    x = np.asarray(x, float)
    ms = d.dt.to_period("M").dt.to_timestamp()
    out = np.full((len(x), len(qs)), np.nan)
    ok = np.isfinite(x)
    for m in ms.unique():
        rows = (ms == m).to_numpy()
        past = ok if future else (ok & (d < m).to_numpy())
        if past.sum() >= min_n:
            out[rows] = np.quantile(x[past], qs)
    return out


def label(x, thr) -> np.ndarray:
    """Номер интервала x относительно порогов (0 … len(qs)); без порога — середина."""
    x = np.asarray(x, float)
    k = thr.shape[1]
    lab = (x[:, None] > thr).sum(axis=1)
    lab = np.where(np.isnan(thr[:, 0]), k // 2 if k > 1 else 0, lab)
    return np.where(np.isfinite(x), lab, k // 2 if k > 1 else 0).astype(int)


def panel_vars() -> pd.DataFrame:
    """date, ticker, ln_sig (= ln rv_m), jshare (= jump_lag1 / rv_d) из панели full, строки date ≤ 2025-12-31."""
    P = data.load("full")
    P = P[P["date"] <= pd.Timestamp("2025-12-31")]
    rvd = P["rv_d"].to_numpy(float)
    js = np.where(rvd > 0, np.clip(P["jump_lag1"].to_numpy(float), 0, None) / np.where(rvd > 0, rvd, 1.0), np.nan)
    return pd.DataFrame({"date": P["date"].to_numpy(), "ticker": P["ticker"].to_numpy(),
                         "ln_sig": np.log(np.where(P["rv_m"] > 0, P["rv_m"], np.nan)), "jshare": js})


def add_regimes(T: pd.DataFrame, V: pd.DataFrame, future: bool = False) -> pd.DataFrame:
    """К таблице компонентов — столбцы sig (0–2), jmp (0/1), reg = 2·sig + jmp; пороги считаются по ВСЕЙ панели V (прошлое каждой даты)."""
    V = V.sort_values(["ticker", "date"]).reset_index(drop=True)
    V["sig"] = label(V["ln_sig"], pit_thresholds(V["date"], V["ln_sig"], SIG_Q, future=future))
    V["jmp"] = label(V["jshare"], pit_thresholds(V["date"], V["jshare"], JMP_Q, future=future))
    out = T.merge(V[["date", "ticker", "sig", "jmp"]], on=["date", "ticker"], how="left")
    out[["sig", "jmp"]] = out[["sig", "jmp"]].fillna({"sig": 1, "jmp": 0}).astype(int)
    out["reg"] = 2 * out["sig"] + out["jmp"]
    return out
