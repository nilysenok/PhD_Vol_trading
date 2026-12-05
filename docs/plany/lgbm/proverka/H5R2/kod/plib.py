"""Проверка H5-7 «срез»: своё чтение, КЛ1, якоря, слой, PIT, метрики. Без импорта r2lib / r2score / lgbm_h22a. Только t⁺ ≤ 2021-12-31."""
from __future__ import annotations

from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm")
FEATURES = ROOT / "moex_volatility/data/features/features_all.parquet"
DEV = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v/data/regen/gl3v/UPR8/UPR8.LG5.GF175_dev_s{s}.parquet"
T19 = str(ROOT / "data/regen/gl3v_lgbm/t19/UPR8.LG5.GF175.t19.s{s}.parquet")
CUT = pd.Timestamp("2021-12-31")
DSTAR = pd.Timestamp("2018-12-31")
SEEDS = (42, 43, 44)
H = 5
GW = (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)
MINP, MINB = 60, 12
TICKERS = ("AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR")
READS: list = []


class Leak(Exception):
    pass


def guard(df: pd.DataFrame, lim: pd.Timestamp = CUT) -> None:
    """Отказ, если дата или t⁺ строки позже lim."""
    if len(df) and (pd.to_datetime(df["tp"]).max() > lim or pd.to_datetime(df["date"]).max() > lim):
        raise Leak(f"t⁺/дата позже {lim.date()}")


def _read(path: str, **kw) -> pd.DataFrame:
    READS.append(str(path))
    d = pd.read_parquet(path, **kw)
    d["date"] = pd.to_datetime(d["date"])
    return d


def panel() -> pd.DataFrame:
    """date, ticker, rv, tp (дата 5-й следующей строки СВОЕЙ бумаги), y (RV в t⁺). Только date ≤ 2021-12-31."""
    P = _read(FEATURES, columns=["date", "ticker", "rv"], filters=[("date", "<=", CUT)])
    assert P["date"].max() <= CUT
    P = P[P["ticker"].isin(TICKERS)].sort_values(["ticker", "date"]).reset_index(drop=True)
    g = P.groupby("ticker", sort=False)
    P["tp"], P["y"] = g["date"].shift(-H), g["rv"].shift(-H)
    return P


def dev_frames(P: pd.DataFrame) -> list:
    """Кадры зёрен: date, ticker, tp, f, y (y — RV панели в t⁺; сверка с rv файла). Строки с t⁺ ≤ 2021-12-31 (чтение по предикату даты)."""
    last = P.loc[P["tp"].notna(), "date"].max()
    out = []
    for s in SEEDS:
        d = _read(DEV.format(s=s), columns=["date", "ticker", "rv", "f"], filters=[("date", "<=", last)])
        m = d.merge(P[["date", "ticker", "tp", "y"]], on=["date", "ticker"], how="left", validate="one_to_one")
        assert m["tp"].notna().all() and np.allclose(m["rv"], m["y"], rtol=1e-12), "rv файла != RV панели в t⁺"
        m = m.drop(columns="rv").sort_values(["date", "ticker"]).reset_index(drop=True)
        guard(m)
        out.append(m)
    return out


# ---- якоря ---------------------------------------------------------------------------------------------------------------------------
def win_mean(x: np.ndarray, win: int, minp: int = 126, lead: int = 0) -> np.ndarray:
    """Среднее x за win последних наблюдений, окно заканчивается на i + lead включительно (lead = 0 — честно); меньше minp наблюдений — NaN."""
    n = len(x)
    c = np.concatenate([[0.0], np.cumsum(x)])
    e = np.arange(n) + lead
    out = np.full(n, np.nan)
    ok = (e < n) & (e >= minp - 1)
    ee = e[ok]
    lo = np.maximum(ee + 1 - win, 0)
    out[ok] = (c[ee + 1] - c[lo]) / (ee + 1 - lo)
    return out


def anchor_col(P: pd.DataFrame, win: int = 252, lead: int = 0) -> pd.DataFrame:
    """date, ticker, a (ln якоря m_win: среднее RV своей бумаги за win сессий по день d)."""
    parts = []
    for t, g in P.groupby("ticker", sort=False):
        parts.append(pd.DataFrame({"date": g["date"].to_numpy(), "ticker": t, "a": np.log(win_mean(g["rv"].to_numpy(float), win, lead=lead))}))
    return pd.concat(parts, ignore_index=True)


def la_of(fr: pd.DataFrame, A: pd.DataFrame) -> np.ndarray:
    m = fr[["date", "ticker"]].merge(A, on=["date", "ticker"], how="left", validate="one_to_one")
    assert (m["date"].to_numpy() == fr["date"].to_numpy()).all()
    return m["a"].to_numpy(float)


# ---- КЛ1, QLIKE, слой ---------------------------------------------------------------------------------------------------------------
def qlike(y, f):
    r = np.asarray(y, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def _closed_n(tp_sorted: np.ndarray, d_query: np.ndarray) -> np.ndarray:
    return np.searchsorted(tp_sorted, d_query, side="right")


def kl1(date, tp, y, f, d_query=None) -> np.ndarray:
    """КЛ1: c = exp(var(e)/2), e = ln(y/f) по закрытым парам (t⁺ ≤ d), var с ddof=1; < 60 пар — 1. d_query — даты запроса (по умолчанию даты строк)."""
    date, tp, y, f = (np.asarray(a) for a in (date, tp, y, f))
    dq = date if d_query is None else np.asarray(d_query)
    good = np.isfinite(y) & np.isfinite(f) & (y > 0) & (f > 0)
    tpg = tp[good].astype("datetime64[ns]")
    e = np.log(y[good].astype(float) / f[good].astype(float))
    o = np.argsort(tpg, kind="stable")
    c1 = np.concatenate([[0.0], np.cumsum(e[o])])
    c2 = np.concatenate([[0.0], np.cumsum(e[o] ** 2)])
    n = _closed_n(tpg[o], dq.astype("datetime64[ns]"))
    nn = np.maximum(n, 2).astype(float)
    var = np.maximum((c2[n] - c1[n] ** 2 / nn) / (nn - 1.0), 0.0)
    return np.where(n >= MINP, np.exp(var / 2.0), 1.0)


def xs(F, la, w, codes, k) -> np.ndarray:
    """Срез по карточке: ln G = ln F + w·[(la − A_d) − (ln F − M_d)], A_d, M_d — средние по бумагам даты с конечным якорем; дата с < 12 такими бумагами или w = 0 — F."""
    lf = np.log(F)
    fin = np.isfinite(la)
    cnt = np.bincount(codes, weights=fin.astype(float), minlength=k)
    mk = (np.bincount(codes, weights=np.where(fin, lf, 0.0), minlength=k) / np.maximum(cnt, 1))[codes]
    ma = (np.bincount(codes, weights=np.where(fin, la, 0.0), minlength=k) / np.maximum(cnt, 1))[codes]
    w = np.broadcast_to(np.asarray(w, float), F.shape)
    on = fin & (cnt[codes] >= MINB) & (w != 0)
    with np.errstate(invalid="ignore"):
        lo = lf + w * ((la - ma) - (lf - mk))
    return np.where(on, np.exp(lo), F)


class Step:
    """Слой «срез» над F одного зерна: PIT w по закрытым парам. closure='d' — МУТАНТ (пара закрыта по дате d); clip — обрезка дат закрытия сверху (заморозка)."""

    def __init__(self, date, tp, y, closure: str = "tp", clip=None):
        self.date = np.asarray(date).astype("datetime64[ns]")
        self.ud, self.codes = np.unique(self.date, return_inverse=True)
        self.k = len(self.ud)
        self.y = np.asarray(y, float)
        self.ok = np.isfinite(self.y) & (self.y > 0)
        self.y1 = np.where(self.ok, self.y, 1.0)
        tpc = self.date if closure == "d" else np.asarray(tp).astype("datetime64[ns]")
        self.o = np.argsort(tpc, kind="stable")
        dq = self.ud if clip is None else np.minimum(self.ud, np.datetime64(clip, "ns"))
        self.n_d = _closed_n(tpc[self.o], dq)
        cs = np.concatenate([[0.0], np.cumsum(self.ok[self.o].astype(float))])
        self.npairs_d = cs[self.n_d]

    def csum(self, x: np.ndarray) -> np.ndarray:
        cs = np.concatenate([[0.0], np.cumsum(x[self.o])])
        return cs[self.n_d]

    def costs(self, F, la, grid=GW) -> np.ndarray:
        """Суммы QLIKE закрытых пар по датам для каждого w сетки: (даты × сетка)."""
        return np.column_stack([self.csum(np.where(self.ok, qlike(self.y1, xs(F, la, v, self.codes, self.k)), 0.0)) for v in grid])

    def pick(self, F, la, grid=GW, fixed=None) -> np.ndarray:
        """w по датам (PIT): минимум суммы, ничья — меньшее w, меньше 60 пар — 0. fixed — МУТАНТ «w одно на весь dev»."""
        if fixed is not None:
            return np.full(self.k, float(fixed))
        C = self.costs(F, la, grid)
        return np.where(self.npairs_d >= MINP, np.asarray(grid)[np.argmin(C, axis=1)], 0.0)

    def apply(self, F, la, w_d) -> np.ndarray:
        return xs(F, la, w_d[self.codes], self.codes, self.k)


def run_dev(frames: list, la, closure: str = "tp", fixed=None) -> tuple:
    """Для каждого зерна: F (КЛ1 PIT), G (срез), w по строкам. la — ln якоря по строкам кадра (общий порядок строк у зёрен)."""
    Fs, Gs, Ws = [], [], []
    for fr in frames:
        F = fr["f"].to_numpy(float) * kl1(fr["date"], fr["tp"], fr["y"], fr["f"])
        st = Step(fr["date"], fr["tp"], fr["y"], closure)
        w = st.pick(F, la, fixed=fixed)
        Fs.append(F), Gs.append(st.apply(F, la, w)), Ws.append(w[st.codes])
    return Fs, Gs, Ws


# ---- метрики ------------------------------------------------------------------------------------------------------------------------------
def loss_frame(fr: pd.DataFrame, preds: list) -> pd.DataFrame:
    """date, ticker, tp, L (среднее QLIKE по зёрнам); строки y ≤ 0 вне."""
    y = fr["y"].to_numpy(float)
    ok = y > 0
    L = fr.loc[ok, ["date", "ticker", "tp"]].copy()
    L["L"] = np.mean([qlike(y[ok], p[ok]) for p in preds], axis=0)
    return L.reset_index(drop=True)


def m17(L: pd.DataFrame) -> float:
    g = L.groupby("ticker")["L"].mean()
    assert len(g) == 17
    return float(g.mean())


def eff(c: float, b: float) -> float:
    return 100.0 * (1.0 - c / b)


def year_m17(L: pd.DataFrame) -> pd.Series:
    return L.assign(yr=L["date"].dt.year).groupby(["yr", "ticker"])["L"].mean().groupby(level=0).mean()


def dm_p1(Lb: pd.DataFrame, Lc: pd.DataFrame, lag: int = 4) -> float:
    """Односторонний p (кандидат лучше): дневной ряд средней по бумагам разности потерь, Бартлетт, γ_k с отдельным центрированием, N(0,1)."""
    x = (Lb["L"].to_numpy() - Lc["L"].to_numpy())
    x = pd.Series(x).groupby(Lb["date"].to_numpy()).mean().sort_index().to_numpy()
    v = float(np.var(x, ddof=1))
    for k in range(1, lag + 1):
        a, b = x[k:], x[:-k]
        v += 2 * (1 - k / (lag + 1)) * float(np.sum((a - a.mean()) * (b - b.mean())) / (len(a) - 1))
    t = x.mean() / sqrt(v / len(x))
    return 0.5 * erfc(t / sqrt(2.0))
