"""Таблица 2.6: формулы 23 собственных признаков акции (код: `moex_volatility/src/data/intraday_features.py`, polars-ветка) и сверка с features_all.

Формулы — по тексту кода (строки указаны); сверка на данных — для признаков, которые считаются из других столбцов features_all (скользящие, лаги, jump,
годовая шкала). Признаки из 10-минутных баров (rv, bv, rsv, rv_morning…, rskew, rkurt, volume, close) на данных не пересчитываются: бары этим листом не читались.
Данные ≥ 2026-01-01 не читаются (фильтр в pyarrow при чтении)."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

F = "intraday_features.py"
BARS = "из 10-минутных баров: {}"
OWN = {
    "rv": (BARS.format("Σ r², r = ln(close_i / close_{i−1}) по барам дня"), f"{F}:105-139"),
    "rsv_pos": (BARS.format("Σ r² при r > 0"), f"{F}:149"), "rsv_neg": (BARS.format("Σ r² при r < 0"), f"{F}:150"),
    "rv_morning": (BARS.format("Σ r² по барам begin 10:00–11:59"), f"{F}:129,153"), "rv_midday": (BARS.format("Σ r² по барам begin 12:00–15:59"), f"{F}:130,154"),
    "rv_evening": (BARS.format("Σ r² по барам begin 16:00–18:50 (бары позже 18:50 в сумму не входят)"), f"{F}:131,155"),
    "volume": (BARS.format("сумма объёма баров дня"), f"{F}:161"), "close": (BARS.format("close последнего бара дня"), f"{F}:164"),
    "bv": (BARS.format("(π/2) · Σ |r_i| · |r_{i−1}| (пары внутри дня)"), f"{F}:142,170"),
    "jump": ("max(RV − BV, 0)", f"{F}:173"),
    "rskew": ("Σr³ / (RV^1,5 + 1e-10)", f"{F}:176"), "rkurt": ("Σr⁴ / (RV² + 1e-10)", f"{F}:179"),
    "rv_annualized": ("√RV · √252", f"{F}:192"), "bv_annualized": ("√BV · √252", f"{F}:193"), "jump_annualized": ("√jump · √252", f"{F}:194"),
    "rv_d": ("RV дня t−1 (сдвиг на строку бумаги)", f"{F}:359,378"),
    "rv_w": ("среднее RV за 5 строк, кончая t−1 (min_periods = 1)", f"{F}:354,363-371"),
    "rv_2w": ("среднее RV за 10 строк, кончая t−1 (min_periods = 1)", f"{F}:354,363-371"),
    "rv_m": ("среднее RV за 22 строки, кончая t−1 (min_periods = 1)", f"{F}:354,363-371"),
    "rv_q": ("среднее RV за 66 строк, кончая t−1 (min_periods = 1)", f"{F}:354,363-371"),
    "jump_lag1": ("jump дня t−1", f"{F}:410,456"), "jump_lag5": ("jump за 5 строк до t", f"{F}:410,456"), "jump_lag22": ("jump за 22 строки до t", f"{F}:410,456"),
}
NO_BARS = "нет источника: бары M10 этим листом не читались, побитная сверка с features_all не выполнялась"
START, END = dt.date(2014, 1, 1), dt.date(2025, 12, 31)
LAGS = {"rv_w": 5, "rv_2w": 10, "rv_m": 22, "rv_q": 66}
SH = {"jump_lag1": 1, "jump_lag5": 5, "jump_lag22": 22}
ANN = {"rv_annualized": "rv", "bv_annualized": "bv", "jump_annualized": "jump"}
TOL = 1e-12


def load_own(path) -> pd.DataFrame:
    cols = ["date", "ticker", "rv", "bv", "jump", "rv_d", *LAGS, *ANN, *SH, "rsv_pos", "rsv_neg"]
    d = pd.read_parquet(path, columns=list(dict.fromkeys(cols)), filters=[("date", ">=", START), ("date", "<=", END)])
    if len(d) and max(d["date"]) > END:
        raise ValueError("данные позже 2025-12-31 попали в сверку собственных признаков")
    return d.sort_values(["ticker", "date"]).reset_index(drop=True)


def _rel(x, y) -> tuple:
    x, y = np.asarray(x, float), np.asarray(y, float)
    both = np.isfinite(x) & np.isfinite(y)
    bad = int((np.isfinite(x) != np.isfinite(y)).sum())
    dev = float((np.abs(x[both] - y[both]) / (np.abs(y[both]) + 1e-300)).max()) if both.any() else 0.0
    return int(both.sum()), dev, bad


def _expected(d: pd.DataFrame) -> dict:
    g = d.groupby("ticker")
    exp = {"rv_d": g["rv"].shift(1), "jump": np.maximum(d["rv"] - d["bv"], 0)}
    exp |= {n: g["rv"].transform(lambda x, w=w: x.rolling(w, min_periods=1).mean().shift(1)) for n, w in LAGS.items()}
    exp |= {n: np.sqrt(d[c]) * np.sqrt(252) for n, c in ANN.items()}
    exp |= {n: g["jump"].shift(k) for n, k in SH.items()}
    return exp


def verify(d: pd.DataFrame) -> dict:
    """{признак: текст сверки}: «совпало с features_all (n ячеек, макс. отн. откл.)» или «РАСХОЖДЕНИЕ …»; прочие — NO_BARS."""
    out = {n: NO_BARS for n in OWN}
    for n, e in _expected(d).items():
        k, dev, bad = _rel(d[n], e)
        out[n] = (f"совпало с features_all: {k} ячеек, макс. отн. откл. {dev:.3g}" if dev < TOL and bad == 0
                  else f"РАСХОЖДЕНИЕ с формулой: макс. отн. откл. {dev:.3g}, не совпала конечность в {bad} ячейках")
    k, dev, bad = _rel(d["rsv_pos"] + d["rsv_neg"], d["rv"])
    for n in ("rsv_pos", "rsv_neg"):
        out[n] = (f"сумма rsv_pos + rsv_neg = rv в features_all ({k} ячеек, макс. отн. откл. {dev:.3g}); сами части из баров — {NO_BARS}"
                  if dev < TOL and bad == 0 else f"РАСХОЖДЕНИЕ: rsv_pos + rsv_neg ≠ rv, макс. отн. откл. {dev:.3g}")
    return out
