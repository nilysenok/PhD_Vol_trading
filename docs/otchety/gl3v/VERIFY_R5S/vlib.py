"""Р5-VERS: собственная библиотека проверяющего (без импорта модулей расчёта авторов).

Факт и t⁺ — из features_all (столбцы date, ticker, rv; строки только ≤ 2026-02-27). Калибровка КЛ1–КЛ6b — своя реализация по
`KAL/PROTOKOL_KAL.md` и `PROTOKOL_KAL2.md`. М17 — среднее по 17 бумагам среднего дневного QLIKE бумаги (`PROTOKOL.md`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ROOT = "/Users/nilysenok/Desktop/Старое/PhD_Vol_trading/"
RG = ROOT + "data/regen/gl3v/"
TICKERS = ("AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER",
           "TATN", "VTBR")
FULL_END = pd.Timestamp("2026-02-27")
DEV_END = pd.Timestamp("2021-12-31")
MINP, HL = 60, 126
_TRUTH: dict = {}


def truth(h: int) -> pd.DataFrame:
    """date, ticker, y (RV дня t+h), tp (дата t+h) по строкам бумаги в порядке её дат."""
    if "p" not in _TRUTH:
        p = pd.read_parquet(ROOT + "moex_volatility/data/features/features_all.parquet", columns=["date", "ticker", "rv"],
                            filters=[("date", "<=", FULL_END)])
        p["date"] = pd.to_datetime(p["date"])
        p = p[p["ticker"].isin(TICKERS) & (p["date"] <= FULL_END)].sort_values(["ticker", "date"]).reset_index(drop=True)
        _TRUTH["p"] = p
    p = _TRUTH["p"]
    g = p.groupby("ticker", sort=False)
    return pd.DataFrame({"date": p["date"], "ticker": p["ticker"], "y": g["rv"].shift(-h), "tp": g["date"].shift(-h)})


def strict_keys(h: int) -> pd.MultiIndex:
    """Ключи строгого dev: y > 0, дата ≥ 2017, t⁺ ≤ 31.12.2021."""
    t = truth(h)
    t = t[(t["y"] > 0) & (t["date"].dt.year >= 2017) & (t["tp"] <= DEV_END)]
    return pd.MultiIndex.from_frame(t[["date", "ticker"]])


def frame(df: pd.DataFrame, h: int, rv: str = "rv", f: str = "f") -> pd.DataFrame:
    """Нормализация ряда: date, ticker, rv, f, tp; факт обязан совпасть с y панели; строки до 2017 отброшены."""
    d = df[["date", "ticker", rv, f]].rename(columns={rv: "rv", f: "f"}).copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d[d["date"].dt.year >= 2017]
    m = d.merge(truth(h), on=["date", "ticker"], how="left")
    if m["tp"].isna().any() or not np.allclose(m["rv"], m["y"], rtol=1e-9):
        raise ValueError("t⁺ не найдено или факт не совпал с панелью")
    return m[["date", "ticker", "rv", "f", "tp"]].reset_index(drop=True)


def _good(df):
    y, f = df["rv"].to_numpy(float), df["f"].to_numpy(float)
    return (y > 0) & (f > 0) & np.isfinite(y) & np.isfinite(f)


def _cum_factor(df, x, tick=None):
    """Суммы x по закрытым парам (t⁺ ≤ d): число пар n и суммы s для каждой строки df."""
    g = _good(df)
    tp = df["tp"].to_numpy("datetime64[ns]")
    o = np.argsort(tp[g], kind="stable")
    cs = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x[g][o], axis=0)])
    n = np.searchsorted(tp[g][o], df["date"].to_numpy("datetime64[ns]"), side="right")
    return n, cs[n]


def factor(df: pd.DataFrame, variant: str) -> np.ndarray:
    """Множитель калибровки для каждой строки (КЛ1, КЛ2, КЛ3, КЛ4, КЛ6, КЛ6b; КЛ0 = 1). Меньше 60 закрытых пар — 1."""
    if variant == "KL0":
        return np.ones(len(df))
    y, f = df["rv"].to_numpy(float), df["f"].to_numpy(float)
    with np.errstate(all="ignore"):
        e = np.log(y / f)
    if variant in ("KL6", "KL6b"):
        return _ewma(df, e, y / f, variant == "KL6b")
    if variant == "KL4":
        c = np.ones(len(df))
        for _, ix in df.groupby("ticker").indices.items():
            c[ix] = factor(df.iloc[ix].reset_index(drop=True), "KL3")
        return c
    ee = np.where(_good(df), e, 0.0)
    rr = np.where(_good(df), y / f, 0.0)
    x = np.column_stack([ee, ee * ee]) if variant == "KL1" else rr[:, None]
    n, s = _cum_factor(df, x)
    nn = np.maximum(n, 2).astype(float)
    if variant == "KL1":
        c = np.exp(np.maximum((s[:, 1] - s[:, 0] ** 2 / nn) / (nn - 1.0), 0.0) / 2.0)
    elif variant in ("KL2", "KL3"):
        c = s[:, 0] / nn
    else:
        raise ValueError(variant)
    return np.where(n >= MINP, c, 1.0)


def _ewma(df, e, r, ratio):
    """КЛ6 / КЛ6b: веса 0,5^((k(d) − k(t⁺))/126), k — номер сессии в объединении дат ряда и целей. Через сумму x·λ^(−k(t⁺))."""
    g = _good(df)
    d, tp = df["date"].to_numpy("datetime64[ns]"), df["tp"].to_numpy("datetime64[ns]")
    grid = np.unique(np.concatenate([d, tp]))
    kt, kd = np.searchsorted(grid, tp[g]), np.searchsorted(grid, d)
    w = 2.0 ** (kt / HL)  # λ^(−kt), λ = 0,5^(1/126)
    xv = (r if ratio else e)[g]
    num = np.cumsum(np.bincount(kt, weights=xv * w, minlength=len(grid)))
    den = np.cumsum(np.bincount(kt, weights=w, minlength=len(grid)))
    cnt = np.cumsum(np.bincount(kt, minlength=len(grid)))
    with np.errstate(all="ignore"):
        m = num / den if ratio else np.exp(num / den)
    return np.where(cnt[kd] >= MINP, m[kd], 1.0)


def calibrated(df: pd.DataFrame, variant: str) -> pd.DataFrame:
    return df.assign(f=df["f"].to_numpy(float) * factor(df, variant))


def qlike(y, f):
    r = np.asarray(y, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def pair(fa: list, fb: list, h: int, window: str) -> pd.DataFrame:
    """Таблица потерь пары на общих ключах (rv > 0, годы 2017–2025, окно): a = среднее по зёрнам потерь fa, b — fb."""
    fr = [d[(d["rv"] > 0) & d["date"].dt.year.between(2017, 2025)] for d in fa + fb]
    com = None
    for d in fr:
        k = pd.MultiIndex.from_frame(d[["date", "ticker"]])
        com = k if com is None else com.intersection(k)
    out = None
    cols = []
    for i, d in enumerate(fr):
        d = d.set_index(["date", "ticker"]).loc[com].sort_index()
        if out is None:
            out = d[["rv"]].copy()
        elif not np.allclose(d["rv"].to_numpy(), out["rv"].to_numpy(), rtol=1e-9):
            raise ValueError("факт рядов не совпал")
        if not (np.isfinite(d["f"]).all() and (d["f"] > 0).all()):
            raise ValueError("прогноз не конечен или ≤ 0")
        out[f"l{i}"] = qlike(d["rv"].to_numpy(), d["f"].to_numpy())
        cols.append(f"l{i}")
    na = len(fa)
    L = out.reset_index()
    L["a"] = L[cols[:na]].mean(axis=1)
    L["b"] = L[cols[na:]].mean(axis=1)
    L["year"] = L["date"].dt.year
    if window == "dev":
        L = L[pd.MultiIndex.from_frame(L[["date", "ticker"]]).isin(strict_keys(h))]
        L = L[L["year"].between(2017, 2021)]
    return L[["date", "ticker", "rv", "year", "a", "b"]].reset_index(drop=True)


def m17(L: pd.DataFrame, col: str = "a", years=None, drop=()) -> float:
    s = L if years is None else L[L["year"].isin(list(years))]
    q = s.groupby("ticker")[col].mean()
    if len(drop) == 0 and len(q) != 17:
        raise ValueError(f"бумаг {len(q)}")
    return float(q.drop(list(drop)).mean())
