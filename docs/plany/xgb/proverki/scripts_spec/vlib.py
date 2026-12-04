"""Независимая библиотека проверяющего листа С (XGBoost: исходная против текущей).

Не импортирует `models_v2.gl3v.*` (в том числе xgbfix): QLIKE, окна, М17, D1, сбор ряда по зёрнам (среднее ПОТЕРЬ),
калибровка КЛ1 и DM с Ньюи — Уэстом написаны заново по определениям. Строки с датой прогноза > 31.12.2025
не материализуются: фильтр pyarrow при чтении.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

ROOT = Path(__file__).resolve().parents[5]
LAST = pd.Timestamp("2025-12-31")
FLT = [("date", "<=", LAST)]
YEARS = tuple(range(2017, 2026))
PANEL = ROOT / "moex_volatility/data/features/features_all.parquet"
PRINT = ROOT / "moex_volatility/results/final/data/predictions_walkforward"
RG = ROOT / "data/regen/gl3v"


def rd(path, columns=None) -> pd.DataFrame:
    d = pd.read_parquet(path, filters=FLT, columns=columns)
    d["date"] = pd.to_datetime(d["date"])
    assert d["date"].max() <= LAST
    return d


def frame(path, f_col: str, rv_col: str) -> pd.DataFrame:
    d = rd(path)
    out = d.rename(columns={rv_col: "rv", f_col: "f"})[["date", "ticker", "rv", "f"]].copy()
    out["f"] = out["f"].astype(float)
    out["rv"] = out["rv"].astype(float)
    return out[out["date"].dt.year.between(2017, 2025)].reset_index(drop=True)


def tp_panel(h: int, tickers) -> pd.DataFrame:
    """t⁺ = дата h-й следующей строки бумаги в панели диссертации (до 2025 включительно); дальше — NaT (= позже 2025)."""
    P = rd(PANEL, ["date", "ticker", "rv"])
    P = P[P["ticker"].isin(tickers)].sort_values(["ticker", "date"]).reset_index(drop=True)
    g = P.groupby("ticker", sort=False)
    P["tp"] = g["date"].shift(-h)
    P["y"] = g["rv"].shift(-h)
    return P[["date", "ticker", "tp", "y"]]


def qlike(rv, f):
    r = np.asarray(rv, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def kl1(fr: pd.DataFrame, tp: pd.DataFrame, min_pairs: int = 60) -> pd.DataFrame:
    """КЛ1: f·exp(s²/2), s² — выборочная дисперсия ln(y/f) по ВСЕМ закрытым парам (t⁺ ≤ d) кадра (все бумаги), n ≥ 60 иначе 1."""
    m = fr.merge(tp[["date", "ticker", "tp"]], on=["date", "ticker"], how="left", validate="one_to_one")
    ok = (m["rv"] > 0) & (m["f"] > 0) & m["tp"].notna()
    e = np.log(m.loc[ok, "rv"].to_numpy() / m.loc[ok, "f"].to_numpy())
    t = m.loc[ok, "tp"].to_numpy("datetime64[ns]")
    o = np.argsort(t, kind="stable")
    c1 = np.concatenate([[0.0], np.cumsum(e[o])])
    c2 = np.concatenate([[0.0], np.cumsum(e[o] ** 2)])
    n = np.searchsorted(t[o], m["date"].to_numpy("datetime64[ns]"), side="right")
    nn = np.maximum(n, 2).astype(float)
    var = np.maximum((c2[n] - c1[n] ** 2 / nn) / (nn - 1.0), 0.0)
    c = np.where(n >= min_pairs, np.exp(var / 2.0), 1.0)
    out = fr.copy()
    out["f"] = fr["f"].to_numpy() * c
    return out


def kl1_brute(fr: pd.DataFrame, tp: pd.DataFrame, dates) -> dict:
    """Прямой перебор (без cumsum) множителя КЛ1 на выбранных датах — для сверки kl1()."""
    m = fr.merge(tp[["date", "ticker", "tp"]], on=["date", "ticker"], how="left")
    m = m[(m["rv"] > 0) & (m["f"] > 0) & m["tp"].notna()]
    e_all = np.log(m["rv"] / m["f"])
    res = {}
    for d in dates:
        e = e_all[m["tp"] <= d].to_numpy()
        res[d] = float(np.exp(np.var(e, ddof=1) / 2.0)) if len(e) >= 60 else 1.0
    return res


def make_L(frames: dict, tp: pd.DataFrame) -> pd.DataFrame:
    """frames: имя -> список кадров (зёрна). Общие ключи (rv > 0) по ВСЕМ кадрам; потеря ряда = среднее потерь зёрен."""
    idx = None
    for fl in frames.values():
        for d in fl:
            k = pd.MultiIndex.from_frame(d.loc[d["rv"] > 0, ["date", "ticker"]])
            assert not k.duplicated().any(), "дубли ключей"
            idx = k if idx is None else idx.intersection(k)
    base = None
    cols = {}
    for name, fl in frames.items():
        ls = []
        for d in fl:
            x = d.set_index(["date", "ticker"]).loc[idx].sort_index()
            assert np.isfinite(x["f"]).all() and (x["f"] > 0).all()
            if base is None:
                base = x[["rv"]].copy()
            else:
                assert np.allclose(x["rv"].to_numpy(), base["rv"].to_numpy(), rtol=1e-9, atol=0), "факт rv разный"
            ls.append(qlike(x["rv"].to_numpy(), x["f"].to_numpy()))
        cols[name] = np.mean(np.vstack(ls), axis=0)  # среднее ПОТЕРЬ зёрен
    L = base.reset_index()
    L["year"] = L["date"].dt.year
    for k, v in cols.items():
        L[k] = v
    L = L.merge(tp[["date", "ticker", "tp"]], on=["date", "ticker"], how="left")
    return L


def strict(L: pd.DataFrame) -> pd.DataFrame:
    return L[L["tp"].notna() & (L["tp"] <= LAST)]


def m17(L: pd.DataFrame, name: str, years=YEARS) -> float:
    s = L[L["year"].isin(list(years))]
    q = s.groupby("ticker")[name].mean()
    assert len(q) == 17
    return float(q.mean())


def per_ticker(L, name, years=YEARS):
    return L[L["year"].isin(list(years))].groupby("ticker")[name].mean()


def pool_year(L, name) -> pd.Series:
    return L.groupby("year")[name].mean()


def m17_year(L, name) -> pd.Series:
    return L.groupby(["year", "ticker"])[name].mean().groupby(level=0).mean()


def d1(L, name, years=YEARS) -> float:
    py = pool_year(L, name)
    return float(py.loc[[y for y in years if y in py.index]].mean())


def lag_of(T: int, h: int) -> int:
    return h - 1 + math.ceil(4.0 * (T / 100.0) ** (2.0 / 9.0))


def dm(L: pd.DataFrame, a: str, b: str, h: int) -> dict:
    """DM: D_t = Σ_i (L_b − L_a)/(17 n_i), Ньюи — Уэст (Бартлетт), HLN, t(T−1). Положительное — a лучше."""
    n = L.groupby("ticker")[a].transform("size").to_numpy(float)
    z = (L[b].to_numpy() - L[a].to_numpy()) / (17.0 * n)
    D = pd.Series(z, index=L["date"].to_numpy()).groupby(level=0).sum().sort_index().to_numpy()
    T = len(D)
    lag = lag_of(T, h)
    xc = D - D.mean()
    v = float(xc @ xc) / T
    for k in range(1, lag + 1):
        v += 2.0 * (1.0 - k / (lag + 1.0)) * float(xc[k:] @ xc[:-k]) / T
    stat = D.mean() / math.sqrt(v / T)
    hln = math.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    s = stat * hln
    p1 = float(sps.t.sf(s, T - 1))
    pr = float(sps.t.cdf(s, T - 1))
    return {"T": T, "lag": lag, "dm": s, "p1": p1, "p_rev": pr, "p2": 2 * min(p1, pr), "sum_d": float(D.sum()),
            "m17_a": m17(L, a), "m17_b": m17(L, b), "rel": 100.0 * (m17(L, a) / m17(L, b) - 1.0)}


def holm(ps: list) -> list:
    m = len(ps)
    o = sorted(range(m), key=lambda i: ps[i])
    out = [0.0] * m
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * ps[i]))
        out[i] = run
    return out
