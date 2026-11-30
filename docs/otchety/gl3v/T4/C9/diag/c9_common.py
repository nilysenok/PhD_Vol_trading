"""C9 диагностики (arhitektor, лист Р7-ARH9, толкование (71)): общие функции. Только чтение сохранённых рядов dev
(t⁺ ≤ 2021-12-31, проверяется); full-файлы не читаются; ничего не пишет, кроме stdout. Числа — «потолок / просмотр»:
диагностика до регистрации C9, не выбор и не регистрация эффекта.
"""
from __future__ import annotations

import math
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "2"

import pickle  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import t as tdist  # noqa: E402

ROOT = Path(__file__).resolve().parents[6]
T4 = ROOT / "data/regen/gl3v/T4"
KAL = ROOT / "data/regen/gl3v/KAL"
END = pd.Timestamp("2021-12-31")


def _guard(k: pd.DataFrame) -> None:
    if pd.to_datetime(k["tp"]).max() > END or pd.to_datetime(k["date"]).max() > END:
        raise SystemExit("кадр выходит за dev")


def unit(name: str) -> dict:
    d = pickle.load(open(T4 / name, "rb"))
    u = d.get("u", d)
    k = u["key"].reset_index(drop=True)
    _guard(k)
    u["key"] = k
    return u


def as_ln(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    return v if np.nanmedian(v) < 0 else np.log(v)


def kal(model: str, kl: str, h: int, key: pd.DataFrame) -> np.ndarray:
    """ln F ряда KAL dev, выровненный по ключу (date, ticker); rv обязан совпасть с y."""
    d = pd.read_parquet(KAL / f"KAL.{model}.{kl}.dev.h{h}.parquet")
    _guard(d)
    m = key[["date", "ticker"]].merge(d, on=["date", "ticker"], how="left", validate="one_to_one")
    if m["f_s0"].isna().any():
        raise SystemExit(f"KAL {model} {kl} h{h}: нет строк")
    if not np.allclose(m["rv"].to_numpy(), key["y"].to_numpy(), rtol=1e-12, atol=0):
        raise SystemExit(f"KAL {model} {kl} h{h}: rv ≠ y")
    return np.log(m["f_s0"].to_numpy())


def qlike(y, lnf):
    r = y / np.exp(lnf)
    return r - np.log(r) - 1.0


def m17(key, loss, mask=None):
    s = pd.Series(loss)
    tk = key["ticker"].to_numpy()
    if mask is not None:
        s, tk = s[mask], tk[mask]
    return float(s.groupby(tk).mean().mean())


def dm(key, l_alt, l_base, h):
    """Как `T4/C8/diag/d1_mix.py`: свёртка по датам, NW Бартлетт, HLN, одностор. (H1: alt лучше); MDE = 2,123·SE."""
    d = pd.Series(l_alt - l_base).groupby(key["date"].to_numpy()).mean().to_numpy()
    b = pd.Series(l_base).groupby(key["date"].to_numpy()).mean().to_numpy()
    T = len(d)
    L = h - 1 + math.ceil(4 * (T / 100) ** (2 / 9))
    e = d - d.mean()
    v = float(np.sum(e * e)) / T
    for j in range(1, L + 1):
        v += 2 * (1 - j / (L + 1)) * float(np.sum(e[j:] * e[:-j])) / T
    se = math.sqrt(v / T)
    st = d.mean() / se * math.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    p = float(tdist.cdf(st, T - 1))
    se_pct = 100 * se / b.mean()
    return dict(d_pct=round(-100 * d.mean() / b.mean(), 3), se_pct=round(se_pct, 3), mde_pct=round(2.123 * se_pct, 3), p=round(p, 4))


def row(key, y, base, alt, h, name, base_name):
    """Строка таблицы: М17, Δ % к базе (плюс — alt лучше), годы, худший год, бумаги, DM."""
    lb, la = qlike(y, base), qlike(y, alt)
    mb, ma = m17(key, lb), m17(key, la)
    yrs = pd.to_datetime(key["date"]).dt.year.to_numpy()
    yd = {}
    for yr in sorted(set(yrs)):
        m = yrs == yr
        yd[int(yr)] = round(100 * (1 - m17(key, la, m) / m17(key, lb, m)), 2)
    tk = key["ticker"].to_numpy()
    nt = sum(la[tk == t].mean() < lb[tk == t].mean() for t in np.unique(tk))
    r = dm(key, la, lb, h)
    return dict(name=name, base=base_name, m17=round(ma, 5), m17_base=round(mb, 5), adv_pct=round(100 * (1 - ma / mb), 3),
                years_better=sum(v > 0 for v in yd.values()), worst=min(yd.values()), tickers=int(nt), **r, years=yd)


def shift_sessions(key, v, n=252, fill=None):
    """Сдвиг на n строк бумаги в порядке даты без переноса; первые n — fill (или NaN)."""
    out = np.full(len(v), np.nan) if fill is None else np.array(fill, float, copy=True)
    for _, idx in key.groupby("ticker").indices.items():
        idx = np.asarray(idx)
        idx = idx[np.argsort(key["date"].to_numpy()[idx], kind="stable")]
        out[idx[n:]] = np.asarray(v)[idx[:-n]]
    return out


def month_starts(key):
    d = pd.to_datetime(key["date"])
    return sorted(d.dt.to_period("M").unique())


def pit_state_sigma(key, y, h, min_hist=250, win=22):
    """PIT-состояние σ: rv_m дня d = среднее y пар с t⁺ ∈ (d − win сессий бумаги; d] (известны на d);
    терциль ln rv_m по собственным прошлым датам бумаги (< d), не меньше min_hist дат; иначе 1 (средний)."""
    st = np.ones(len(y), int)
    lrv = np.full(len(y), np.nan)
    tp = pd.to_datetime(key["tp"]).to_numpy()
    dt = pd.to_datetime(key["date"]).to_numpy()
    for _, idx in key.groupby("ticker").indices.items():
        idx = np.asarray(idx)
        idx = idx[np.argsort(dt[idx], kind="stable")]
        tpi, yi, di = tp[idx], y[idx], dt[idx]
        order = np.argsort(tpi, kind="stable")
        tps, ys = tpi[order], yi[order]
        cs = np.concatenate([[0.0], np.cumsum(ys)])
        hi = np.searchsorted(tps, di, side="right")  # пары с t⁺ ≤ d
        lo = np.maximum(hi - win, 0)
        cnt = hi - lo
        val = np.where(cnt >= win // 2, (cs[hi] - cs[lo]) / np.maximum(cnt, 1), np.nan)
        lv = np.log(val)
        lrv[idx] = lv
        for j in range(len(idx)):
            past = lv[:j]
            past = past[~np.isnan(past)]
            if len(past) >= min_hist and not np.isnan(lv[j]):
                q1, q2 = np.quantile(past, [1 / 3, 2 / 3])
                st[idx[j]] = 0 if lv[j] <= q1 else (2 if lv[j] > q2 else 1)
    return st, lrv


def pit_state_level(key, y, lnf, states, h, kind="arith", min_dates=252, min_n=300):
    """Уровень по состоянию, PIT помесячно: для месяца D пул — пары с t⁺ < начала D (панель 17 бумаг);
    c_s = mean(y/F) (arith, QLIKE-оптимальный множитель) или exp(ū_s + ½ s_s²) (logn, Йенсен);
    c_all — то же без состояния. Возвращает ln c_s, ln c_all по строкам. До min_dates закрытых дат — 0."""
    dt = pd.to_datetime(key["date"])
    tp = pd.to_datetime(key["tp"]).to_numpy()
    per = dt.dt.to_period("M").to_numpy()
    r = y / np.exp(lnf)
    u = np.log(r)
    lcs = np.zeros(len(y))
    lca = np.zeros(len(y))
    for P in sorted(set(per)):
        D = P.start_time
        rows = per == P
        pool = tp < np.datetime64(D)
        if len(np.unique(tp[pool])) < min_dates:
            continue

        def c_of(m):
            if kind == "arith":
                return float(np.log(r[m].mean()))
            if kind == "lmean":  # только первый момент ln-ошибки (сдвиг медианы), без члена дисперсии
                return float(u[m].mean())
            return float(u[m].var(ddof=1) * 0.5 + u[m].mean())

        ca = c_of(pool)
        lca[rows] = ca
        for s in np.unique(states):
            ms = pool & (states == s)
            lcs[rows & (states == s)] = c_of(ms) if ms.sum() >= min_n else ca
    return lcs, lca


def pit_weight(key, y, la, lb, min_dates=252, grid=None, w0=0.0):
    """Вес w пула ln F = (1 − w)·ln a + w·ln b, PIT помесячно: для месяца D — минимум средней QLIKE (М17-свёртка)
    по парам с t⁺ < начала D (панель); до min_dates закрытых дат — w0. Без S, без a_i (урок INV_P22)."""
    grid = np.linspace(0, 1, 21) if grid is None else grid
    dt = pd.to_datetime(key["date"])
    tp = pd.to_datetime(key["tp"]).to_numpy()
    per = dt.dt.to_period("M").to_numpy()
    tk = key["ticker"].to_numpy()
    w = np.full(len(y), w0)
    hist = []
    for P in sorted(set(per)):
        pool = tp < np.datetime64(P.start_time)
        if len(np.unique(tp[pool])) < min_dates:
            hist.append((str(P), None))
            continue
        best, bw = np.inf, w0
        for g in grid:
            q = qlike(y[pool], (1 - g) * la[pool] + g * lb[pool])
            v = pd.Series(q).groupby(tk[pool]).mean().mean()
            if v < best:
                best, bw = v, g
        w[per == P] = bw
        hist.append((str(P), bw))
    return w, hist


def pit_weight_state(key, y, la, lb, states, min_dates=252, min_n=2000, grid=None):
    """Как pit_weight, но вес свой для каждого PIT-состояния (доверие по состоянию); мало пар состояния — общий вес."""
    w_all, _ = pit_weight(key, y, la, lb, min_dates=min_dates, grid=grid)
    grid = np.linspace(0, 1, 21) if grid is None else grid
    dt = pd.to_datetime(key["date"])
    tp = pd.to_datetime(key["tp"]).to_numpy()
    per = dt.dt.to_period("M").to_numpy()
    tk = key["ticker"].to_numpy()
    w = w_all.copy()
    for P in sorted(set(per)):
        pool = tp < np.datetime64(P.start_time)
        if len(np.unique(tp[pool])) < min_dates:
            continue
        for s_ in np.unique(states):
            m = pool & (states == s_)
            if m.sum() < min_n:
                continue
            vals = [pd.Series(qlike(y[m], (1 - g) * la[m] + g * lb[m])).groupby(tk[m]).mean().mean() for g in grid]
            w[(per == P) & (states == s_)] = grid[int(np.argmin(vals))]
    return w


def half_weights(key, y, la, lb, grid=None):
    """(б-П): вес, подобранный на одной половине дат, применён к другой."""
    grid = np.linspace(0, 1, 101) if grid is None else grid
    d = pd.to_datetime(key["date"])
    cut = np.sort(d.unique())[d.nunique() // 2]
    half = (d <= cut).to_numpy()
    tk = key["ticker"].to_numpy()

    def best(m):
        vals = [pd.Series(qlike(y[m], (1 - g) * la[m] + g * lb[m])).groupby(tk[m]).mean().mean() for g in grid]
        return float(grid[int(np.argmin(vals))])

    w1, w2, wa = best(half), best(~half), best(np.ones(len(y), bool))
    lf = np.where(half, (1 - w2) * la + w2 * lb, (1 - w1) * la + w1 * lb)
    return lf, (w1, w2, wa)


def fmt(r):
    keys = ("name", "base", "m17", "m17_base", "adv_pct", "years_better", "worst", "tickers", "d_pct", "se_pct", "mde_pct", "p")
    return " | ".join(str(r[k]) for k in keys) + " | " + str(r["years"])


HEAD = "ряд | база | М17 | М17 базы | Δ % | лет лучше | худший год % | бумаг | Δ DM % | SE % | MDE % | p | по годам %"
