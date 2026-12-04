"""H1-2: диапазон дня из баров M10. lx_d = ln x_d, x_d = E_перест[D_d]/RVc_d (определение механизма D1 гибрида, Д7:
`models_v2/gl3v/t4/c1_m10._perm_range`, 1000 перестановок баров 2…K, seed [номер бумаги, ordinal даты]); lx5_d — среднее lx за 5 сессий, кончая d.

PIT: только бары основной сессии 10:00…18:40 календарного дня d; сессия — будний день с ≥ 42 барами, иначе NaN.
Вечерний бар или бар дня d+1 в расчёт дня d не попадает. Бары читаются фильтром begin < 2021-12-31 (до обработки).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2 import daily as DL
from models_v2.gl3v.lgbm_h1a import guard
from models_v2.gl3v.t4 import c1_m10 as M10

MIN_BARS, SLOTS, ROLL5 = M10.MIN_BARS, M10.SLOTS, 5
BARS_DIR = "data/iss_check/bars_10m_full"


def load_bars(root, t: str, cut: pd.Timestamp = guard.BAR_CUT) -> pd.DataFrame:
    """Бары бумаги строго до `cut` (фильтр в чтении parquet) -> begin, open, high, low, close по возрастанию begin."""
    p = guard.guard_path(root / BARS_DIR / f"{t}.parquet")
    b = pd.read_parquet(p, filters=[("begin", "<", cut)], columns=["begin", "open", "high", "low", "close"])
    return guard.check_bars(b.sort_values("begin").reset_index(drop=True), cut)


def session_xd(bars: pd.DataFrame, k: int) -> pd.DataFrame:
    """(date, K, rvc, xD) по дням-сессиям бумаги `k` (номер в data.TICKERS — для seed перестановок)."""
    b = DL.main_session(bars).sort_values("begin").reset_index(drop=True)
    ir = DL.intraday_returns(b)
    day = b["begin"].dt.normalize().to_numpy()
    first = np.r_[True, day[1:] != day[:-1]]
    base = np.where(first, b["open"].to_numpy(float), np.r_[np.nan, b["close"].to_numpy(float)[:-1]])
    r = ir["r"].to_numpy(float)
    u, l = np.log(b["high"].to_numpy(float) / base), np.log(b["low"].to_numpy(float) / base)
    ud, st, K = np.unique(day, return_index=True, return_counts=True)
    keep = (K >= MIN_BARS) & (pd.DatetimeIndex(ud).dayofweek < 5)
    rows = []
    for d0, a0, kk in zip(ud[keep], st[keep], K[keep]):
        rvs = float(((100 * r[a0:a0 + kk]) ** 2).sum())
        rng = np.random.default_rng([k, pd.Timestamp(d0).toordinal()])
        _, dexp = M10._perm_range(r[a0:a0 + kk], u[a0:a0 + kk], l[a0:a0 + kk], rng)
        rows.append((pd.Timestamp(d0), int(kk), rvs / 1e4, dexp / rvs if rvs > 0 else np.nan))
    return pd.DataFrame(rows, columns=["date", "K", "rvc", "xD"])


def lx_feats(bars: pd.DataFrame, k: int) -> pd.DataFrame:
    """(date, lx, lx5) бумаги. lx5 — среднее lx по 5 последним сессиям, кончая d (все пять обязаны быть определены)."""
    t = session_xd(bars, k)
    with np.errstate(divide="ignore", invalid="ignore"):
        lx = np.log(t["xD"].where(t["xD"] > 0))
    out = pd.DataFrame({"date": t["date"], "lx": lx.replace([np.inf, -np.inf], np.nan)})
    out["lx5"] = out["lx"].rolling(ROLL5, min_periods=ROLL5).mean()
    return out


def mono_bars(days: int = 6, n_main: int = 53, c: float = 0.001) -> pd.DataFrame:
    """Дни монотонного роста: high = close, low = open, r_k = c → x_D = K, lx = ln K (ручной ответ). После 18:40 — дикие вечерние бары."""
    rows = []
    for d in pd.bdate_range("2019-03-04", periods=days):
        for j in range(n_main):
            o = 100.0 * np.exp(c * j)
            rows.append((d + pd.Timedelta(minutes=600 + 10 * j), o, o * np.exp(c), o, o * np.exp(c)))
        for j in range(5):
            rows.append((d + pd.Timedelta(minutes=1130 + 10 * j), 500.0, 900.0, 50.0, 700.0))
    return pd.DataFrame(rows, columns=["begin", "open", "high", "low", "close"])


def known_problems(fn) -> list:
    """`fn(bars, k) -> (date, lx, lx5)`: ручной ответ ln K и NaN lx5 первых 4 сессий; K < 42 → NaN; порча баров после d,
    вечерних баров дня d и баров дня d+1 не меняет lx дня d (побитно)."""
    bad = []
    m = fn(mono_bars(), 0)
    if not np.allclose(m["lx"], np.log(53.0), atol=1e-9, rtol=0):
        bad.append(f"ln 53 не получен: {m['lx'].round(6).tolist()}")
    if m["lx5"].iloc[:4].notna().any() or not np.allclose(m["lx5"].iloc[4:], np.log(53.0), atol=1e-9, rtol=0):
        bad.append("lx5: первые 4 сессии должны быть NaN, затем ln 53")
    if fn(mono_bars(n_main=41), 0)["lx"].notna().any():
        bad.append("день с K < 42 баров должен давать NaN")
    base, alt = synthetic_bars(), synthetic_bars(seed=99)
    d = pd.bdate_range("2019-03-04", periods=12)[5]
    ref = fn(base, 2).set_index("date")
    cut = pd.concat([base[base["begin"] < d + pd.Timedelta(days=1)], alt[alt["begin"] >= d + pd.Timedelta(days=1)]], ignore_index=True)
    got = fn(cut, 2).set_index("date")
    if not np.array_equal(ref.loc[:d].to_numpy(), got.loc[:d].to_numpy(), equal_nan=True):
        bad.append("порча баров после дня d изменила признаки дней ≤ d")
    ev = base.copy()
    me = (ev["begin"].dt.normalize() == d) & ((ev["begin"].dt.hour * 60 + ev["begin"].dt.minute) > 1120)
    ev.loc[me, ["high", "close"]] = ev.loc[me, ["high", "close"]] * 1.9
    if not np.array_equal(ref.loc[d].to_numpy(), fn(ev, 2).set_index("date").loc[d].to_numpy(), equal_nan=True):
        bad.append("вечерний бар дня d изменил признак основной сессии")
    return bad


def synthetic_bars(days: int = 12, seed: int = 3) -> pd.DataFrame:
    """Синтетика: `days` будних дней по 53 бара основной сессии + вечерние бары 18:50…23:50, шаг 10 минут."""
    rng = np.random.default_rng(seed)
    rows, px = [], 100.0
    for d in pd.bdate_range("2019-03-04", periods=days):
        for m in range(600, 1430, 10):
            o = px
            px = o * float(np.exp(rng.normal(0, 0.002)))
            hi, lo = max(o, px) * (1 + abs(rng.normal(0, 0.0005))), min(o, px) * (1 - abs(rng.normal(0, 0.0005)))
            rows.append((d + pd.Timedelta(minutes=m), o, hi, lo, px))
    return pd.DataFrame(rows, columns=["begin", "open", "high", "low", "close"])
