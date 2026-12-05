"""Общие средства тестов st12 (круг 5, Т17): синтетика с известным ответом и независимый пересчёт (циклы numpy + МНК + xgboost напрямую, без кода пакета).

Цель ln RV_{t+h} = a + b_y·ln d0 + c·ln w0 + d·ln m0 + e·sn0 + добавка варианта, где d0 = rv_t, w0 / m0 — средние rv за 5 / 22 дня, sn0 = rsv_neg_t / rv_t, добавка:
l — f1·ln d1 + f2·ln d2 (rv дней t−1, t−2), o — g·v0 (v0 = ln volume_t − ln среднего volume дней t−21…t), p — без добавки, но d0, w0, m0 берутся ограниченными снизу
полом `floor` (явные циклы). a и b_y меняются по году дня t. Панель — «по дате, затем по бумаге» (бумаги вперемешку).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from test_gl3v_xgbtik_st9_forms import eight  # noqa: F401  (фикстура: формы и обёртки ocenka возвращаются как были)

from models_v2.gl3v.xgbtik import consts

EPS = consts.EPS
OWN7 = ["rv_d", "rv_w", "rv_m", "jump", "rv", "volume", "rv_2w"]  # собственные имена панели; деревья видят их + w0, m0
MKT = ["rv_IMOEX", "close_RGBI"]
COLS = OWN7 + MKT
TREE = OWN7 + ["w0", "m0"]  # 25 входов в миниатюре: у всех трёх ступеней одни
COEF = {"AAA": (0.5, 0.6, 0.2, 0.1), "BBB": (-0.3, 0.2, 0.5, 0.3)}
E_SN, F1, F2, G_V = 1.5, 0.15, 0.1, 0.4
TICKERS = tuple(COEF)
STAGE = {"l": ("T17l_0", "T17l_5", "T12_17l"), "p": ("T17p_0", "T17p_5", "T12_17p"), "o": ("T17o_0", "T17o_5", "T12_17o")}
VARS = ("l", "p", "o")


@pytest.fixture
def registered(eight):
    """Ступени круга 5 зарегистрированы на время теста; словари ступеней, число входов и формы (фикстура `eight`) возвращаются как были."""
    from models_v2.gl3v.xgbtik import otchet_vybor, st2_stages, st12_stages
    dicts = (consts.STAGES, otchet_vybor.N_BY_KIND, st2_stages.ST2)
    snaps = [dict(d) for d in dicts]
    st12_stages.register()
    yield
    for d, s in zip(dicts, snaps):
        d.clear()
        d.update(s)


def jan(y: int) -> pd.Timestamp:
    return pd.Timestamp(y, 1, 1)


def _win(a, k):
    """Среднее по окну из k дней t−k+1…t (конечные значения; при короткой истории — по имеющимся), явным циклом."""
    out = []
    for i in range(len(a)):
        w = a[max(0, i - k + 1):i + 1]
        w = w[np.isfinite(w)]
        out.append(w.mean() if len(w) else np.nan)
    return np.array(out)


def comps12(rv, rsvn, vol) -> dict:
    """Компоненты дня t явными циклами по ряду ОДНОЙ бумаги в порядке дат."""
    rv, rsvn, vol = (np.asarray(x, float) for x in (rv, rsvn, vol))
    n = len(rv)
    sn = np.array([rsvn[i] / rv[i] if np.isfinite(rv[i]) and rv[i] > 0 and np.isfinite(rsvn[i]) else 0.5 for i in range(n)])
    d1 = np.array([rv[i - 1] if i >= 1 else np.nan for i in range(n)])
    d2 = np.array([rv[i - 2] if i >= 2 else np.nan for i in range(n)])
    vm = _win(vol, 22)
    v0 = np.array([np.log(vol[i]) - np.log(vm[i]) if np.isfinite(vol[i]) and vol[i] > 0 and np.isfinite(vm[i]) and vm[i] > 0 else 0.0 for i in range(n)])
    return {"d0": rv.copy(), "w0": _win(rv, 5), "m0": _win(rv, 22), "sn0": sn, "d1": d1, "d2": d2, "v0": v0}


def spanel(var="l", tickers=TICKERS, start="2014-06-09", end="2020-12-31", seed=5, noise=0.05, drift=1.0, post=None, floor=None) -> pd.DataFrame:
    """date, ticker, rv (RV дня t), rsv_neg, volume (>0), COLS, y{h}, tp{h}. floor — пол d0, w0, m0 в формуле цели (только var = p)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)
    parts = []
    for t in tickers:
        z = np.zeros(n)
        for i in range(1, n):
            z[i] = 0.7 * z[i - 1] + rng.normal(0, 0.5)
        rv = np.exp(z)
        s = pd.Series(rv)
        parts.append(pd.DataFrame({"date": dates, "ticker": t, "rv": rv, "rsv_neg": rv * rng.uniform(0.1, 0.9, n), "rv_d": s.shift(1),
                                   "rv_w": s.shift(1).rolling(5, min_periods=1).mean(), "rv_m": s.shift(1).rolling(22, min_periods=1).mean(),
                                   "jump": rv * rng.uniform(0.02, 0.6, n), "volume": np.exp(rng.normal(size=n)), "rv_2w": np.exp(rng.normal(size=n)),
                                   "rv_IMOEX": np.exp(rng.normal(size=n)), "close_RGBI": rng.normal(size=n)}))
    df = pd.concat(parts, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    tgt = np.zeros(len(df))
    for t in tickers:
        ix = df.index[df["ticker"] == t]
        c = comps12(df.loc[ix, "rv"], df.loc[ix, "rsv_neg"], df.loc[ix, "volume"])
        k = drift * (df.loc[ix, "date"].dt.year.to_numpy() - 2014)
        a, b, cc, d = COEF[t]
        lv = {q: (np.maximum(c[q], floor) if floor is not None else c[q]) for q in ("d0", "w0", "m0")}
        with np.errstate(all="ignore"):
            tgt[ix] = (a + 0.3 * k) + (b + 0.1 * k) * np.log(lv["d0"]) + cc * np.log(lv["w0"]) + d * np.log(lv["m0"]) + E_SN * c["sn0"]
            if var == "l":
                tgt[ix] += F1 * np.log(c["d1"]) + F2 * np.log(c["d2"])
            if var == "o":
                tgt[ix] += G_V * c["v0"]
    tgt = tgt + (rng.normal(0, noise, len(df)) if noise else 0.0)
    by = df.groupby("ticker", sort=False)
    for h in (1, 5, 22):
        tp = by["date"].shift(-h)
        df[f"tp{h}"], df[f"y{h}"] = tp, pd.Series(np.exp(tgt), index=df.index).where(tp.notna())
    if post is not None:
        df = post(df)
    return df.sort_values(["date", "ticker"], kind="stable").reset_index(drop=True)


def dirty(d: pd.DataFrame) -> pd.DataFrame:
    """Грязные строки (`post` для spanel): rv = 0, пропуск и отрицательный rv, пропуск rsv_neg, объём 0, отрицательный и пропуск."""
    d.loc[d.index[::7], "rv"] = 0.0
    d.loc[d.index[3::11], "rv"] = np.nan
    d.loc[d.index[2::17], "rv"] = -1.0
    d.loc[d.index[1::9], "rsv_neg"] = np.nan
    d.loc[d.index[4::13], "volume"] = 0.0
    d.loc[d.index[5::19], "volume"] = -2.0
    d.loc[d.index[6::23], "volume"] = np.nan
    return d


def floor_rule(d0_train) -> float:
    """Пол — 1-й процентиль конечных d0 обучающих строк (независимо от кода пакета)."""
    x = np.asarray(d0_train, float)
    return float(np.percentile(np.sort(x[np.isfinite(x)]), 1.0))


def oracle(df, ticker, h, gran, cols, p, n, var) -> tuple:
    """Независимый расчёт модели с годом-границей `gran` (итог: Y; настройка: Y−1): (прогноз строк, строки, коэффициенты, пол, fb, опора строк).

    Компоненты — по ВСЕМУ ряду бумаги до отбора строк; обучение деревьев и МНК опоры — строки с t⁺ < 1.01.gran; МНК — по строкам с конечными регрессорами > 0
    (у p — после пола); у p пол — 1-й процентиль d0 обучающих строк, цель оценки опоры ограничена ln(пол + EPS) снизу, деревья — на исходной ln(RV + EPS).
    """
    full = df[df["ticker"] == ticker].sort_values("date").reset_index(drop=True)
    for k, v in comps12(full["rv"], full["rsv_neg"], full["volume"]).items():
        full[k] = v
    d = full[full[f"y{h}"].notna()].reset_index(drop=True)
    y = np.log(d[f"y{h}"].to_numpy() + EPS)
    tr = (d[f"tp{h}"] < jan(gran)).to_numpy()
    names = {"l": ["d0", "w0", "m0", "d1", "d2"], "p": ["d0", "w0", "m0"], "o": ["d0", "w0", "m0"]}[var]
    x = d[names].to_numpy(float)
    floor = floor_rule(d["d0"].to_numpy()[tr]) if var == "p" else None
    if floor is not None:
        x = np.where(np.isfinite(x), np.maximum(x, floor), x)
    with np.errstate(all="ignore"):
        lx = np.log(np.where(x > 0, x, np.nan))
    sn = d["sn0"].to_numpy()
    X = np.column_stack([np.ones(len(d)), lx[:, 0], lx[:, 1], lx[:, 2], sn] + ([lx[:, 3], lx[:, 4]] if var == "l" else []) + ([d["v0"].to_numpy()] if var == "o" else []))
    ok = np.isfinite(X).all(axis=1)
    yt = y.copy()
    if floor is not None:
        yt = np.maximum(y, np.log(floor + EPS) if floor + EPS > 0 else -np.inf)
    coef = np.linalg.lstsq(X[tr & ok], yt[tr & ok], rcond=None)[0]
    fb = float(y[tr].mean())
    base = np.where(ok, np.nan_to_num(X) @ coef, fb)
    prm = {**consts.FIXED, **p, "max_depth": int(p["max_depth"]), "base_score": 0.0, "nthread": 1}
    bst = xgb.train(prm, xgb.DMatrix(d.loc[tr, cols].to_numpy(np.float32), label=y[tr], base_margin=base[tr], missing=np.nan), n)
    pred = bst.predict(xgb.DMatrix(d[cols].to_numpy(np.float32), base_margin=base, missing=np.nan))
    return pd.Series(pred, index=d["date"]), d, coef, floor, fb, base


def pick(series: pd.Series, dates) -> np.ndarray:
    return series.loc[pd.DatetimeIndex(dates)].to_numpy()
