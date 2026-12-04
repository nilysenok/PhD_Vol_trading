"""Общие средства тестов st8 (круг 2, Т14): синтетика с известным ответом и независимый пересчёт (МНК numpy + xgboost напрямую, без кода пакета).

Цель ln RV_{t+h} = a + b_y·ln rv_d + c·ln rv_w + d·ln rv_m + e·j_t (+ шум), где j_t = jump_t / rv_d_t, а a и b_y меняются по году дня t:
окно регрессии опоры, валидационный/прогнозный год, α и набор входов видны в прогнозе. Пакет-мутант получается через `H.mutant` (копия пакета).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import test_gl3v_xgbtik_helpers as H
import xgboost as xgb

from models_v2.gl3v.xgbtik import consts

EPS = consts.EPS
OWN4 = ["rv_d", "rv_w", "rv_m", "jump"]
OWN7 = OWN4 + ["rv", "volume", "rv_2w"]  # собственные имена: у Т14 деревья видят их все, у p4 — только OWN4
MKT = ["rv_IMOEX", "close_RGBI"]  # рыночные (IDX_RE): видны деревьям только у p122
COLS = OWN7 + MKT
COEF = {"AAA": (0.5, 0.6, 0.2, 0.1, 3.0), "BBB": (-0.3, 0.2, 0.5, 0.3, 2.0)}
TICKERS = tuple(COEF)


def jan(y: int) -> pd.Timestamp:
    return pd.Timestamp(y, 1, 1)


def spanel(tickers=TICKERS, start="2014-06-09", end="2020-12-31", seed=5, noise=0.05, drift=1.0, post=None) -> pd.DataFrame:
    """date, ticker, признаки COLS, y{h} = RV дня t+h (exp цели), tp{h} — дата цели. post — правка признаков ПОСЛЕ цели (грязные строки)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    parts = []
    for t in tickers:
        n = len(dates)
        rv_d = np.exp(rng.normal(0, 0.5, n))
        parts.append(pd.DataFrame({"date": dates, "ticker": t, "rv_d": rv_d, "rv_w": np.exp(rng.normal(0, 0.5, n)), "rv_m": np.exp(rng.normal(0, 0.5, n)),
                                   "jump": rv_d * rng.uniform(0.02, 0.6, n), "rv": np.exp(rng.normal(size=n)), "volume": np.exp(rng.normal(size=n)),
                                   "rv_2w": np.exp(rng.normal(size=n)), "rv_IMOEX": rng.normal(size=n), "close_RGBI": rng.normal(size=n)}))
    df = pd.concat(parts, ignore_index=True)
    k = (df["date"].dt.year - 2014).to_numpy()
    a, b, c, d, e = (df["ticker"].map(lambda t, i=i: COEF[t][i]).to_numpy() for i in range(5))
    k = drift * k
    tgt = (a + 0.3 * k) + (b + 0.1 * k) * np.log(df["rv_d"]) + c * np.log(df["rv_w"]) + d * np.log(df["rv_m"]) + e * df["jump"] / df["rv_d"]
    tgt = tgt + (rng.normal(0, noise, len(df)) if noise else 0.0)
    by = df.groupby("ticker", sort=False)
    for h in (1, 5, 22):
        tp = by["date"].shift(-h)
        df[f"tp{h}"], df[f"y{h}"] = tp, np.exp(tgt).where(tp.notna())
    return df if post is None else post(df)


def oracle(df, ticker, h, gran, cols, p, n, *, jump=False, W=None, alpha=None) -> tuple:
    """Независимый расчёт модели с годом-границей `gran` (итог: gran = Y; настройка: gran = Y−1): (прогноз всех строк, строки, коэффициенты, fb).

    Обучение деревьев — все строки с t⁺ < 1.01.gran; регрессия опоры — они же, при W — с датой не раньше 1.01.(gran − W); МНК по строкам с x > 0.
    """
    d = df[(df["ticker"] == ticker) & df[f"y{h}"].notna()].reset_index(drop=True)
    y = np.log(d[f"y{h}"].to_numpy() + EPS)
    tr = (d[f"tp{h}"] < jan(gran)).to_numpy()
    fm = tr & (d["date"] >= jan(gran - W)).to_numpy() if W else tr
    with np.errstate(all="ignore"):
        jj = (d["jump"] / d["rv_d"]).to_numpy()
        j = np.where((d["rv_d"] > 0).to_numpy() & np.isfinite(jj), jj, 0.0)  # по условию: rv_d ≤ 0, пропуск, нечисловое — j = 0
        X = np.column_stack([np.ones(len(d)), np.log(d["rv_d"]), np.log(d["rv_w"]), np.log(d["rv_m"])] + ([j] if jump else []))
    ok = np.isfinite(X).all(axis=1) & (d[["rv_d", "rv_w", "rv_m"]].to_numpy() > 0).all(axis=1)
    coef = np.linalg.lstsq(X[fm & ok], y[fm & ok], rcond=None)[0]
    fb = float(y[tr].mean())
    base = np.where(ok, np.nan_to_num(X) @ coef, fb)
    bm = base if alpha is None else alpha * base + (1.0 - alpha) * fb
    prm = {**consts.FIXED, **p, "max_depth": int(p["max_depth"]), "base_score": 0.0, "nthread": 1}
    bst = xgb.train(prm, xgb.DMatrix(d.loc[tr, cols].to_numpy(np.float32), label=y[tr], base_margin=bm[tr], missing=np.nan), n)
    pred = bst.predict(xgb.DMatrix(d[cols].to_numpy(np.float32), base_margin=bm, missing=np.nan))
    return pd.Series(pred, index=d["date"]), d, coef, fb


def pick(series: pd.Series, dates) -> np.ndarray:
    return series.loc[pd.DatetimeIndex(dates)].to_numpy()


def final(cm, stage, df, ticker="BBB", h=5, year=2018, cols=COLS, pt=0, n=4):
    return cm.final_cell(df, stage, ticker, h, year, cols, H.GRID, pt, n, 1, True)


def tune(cm, stage, df, ticker="BBB", h=5, year=2018, cols=COLS):
    return cm.tune_cell(df, stage, ticker, h, year, cols, H.GRID, 1, H.TEST_NS)
