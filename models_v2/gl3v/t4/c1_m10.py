"""Цикл 1 гибрида: M10-вход 17 бумаг (бары ≤ 2025-12-31, `END`; склад цикла 1 r2 построен до переноса границы и содержит даты ≤ 2021) —ворота П-1, шкала С, состояния ступеней X, W, U, D, G.

Бары основной сессии 10:00…18:40 (`models_v2.daily`), r_1 = ln(close/open), r_k = ln(close_k/close_{k-1}) внутри дня. Сессия — рабочий по календарю день (пн–пт) с ≥ 42 барами; суббота и воскресенье (в т. ч. рабочие субботы) — не сессии.
Таблица дня `day_table(t)` (всё — данные ≤ закрытия дня, PIT):
- rvc — RV основной сессии (шкала С), lg = ln(1e4·rvc/K);
- e — «экстремальный бар»: max|r| дня > 99-й перцентиль |r| баров сессий < d (≥ 20 прошлых сессий; X1);
- xW, xWs — состояние фильтра W1-A (`wa_filt`, θ по сессиям < 1 января года) и статический корень минус lg; xWp — xW со сдвигом на 252 сессии бумаги;
- z2, z3 — состав U1 (концентрация дисперсии дня, доля последнего часа; определения `wk_data`), профиль слотов — 250 прошлых сессий;
- xD = E_перест[D]/RV, xDr = D/RV (DRe, D = 1e4·ln²(H/L), 1000 перестановок баров 2…K дня; seed [номер бумаги, ordinal даты]).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2 import daily as DL
from models_v2.gl3v.common import data
from models_v2.s18 import wa_filt as WF

ROOT = Path(__file__).resolve().parents[3]
BARS = ROOT / "data/iss_check/bars_10m_full"
OUT = Path(os.environ.get("C1_DATA", ROOT / "data/regen/gl3v/T4")) / "C1_m10_tables.r2.parquet"  # r2: без выходных; прежний склад не трогается
END = pd.Timestamp("2025-12-31")  # граница чтения баров (Ж-314 п. 5, толкование (41)): только для gl3v главы 3; бары 2026 не читаются
CUT = END + pd.Timedelta(days=1)
SLOTS, MIN_BARS, PROF_WIN, MIN_OBS, Q_EXT, N_PERM, SHIFT = 53, 42, 250, 20, 0.99, 1000, 252
LAST = np.arange(47, 53)


def load_main(t: str):
    """Бары основной сессии бумаги (begin ≤ 2025-12-31) -> (DataFrame, максимальный begin файла в чтении)."""
    b = pd.read_parquet(BARS / f"{t}.parquet", filters=[("begin", "<", CUT)], columns=["begin", "open", "high", "low", "close"])
    if b["begin"].max() >= CUT:
        raise data.ScopeError(f"{t}: бары > {END.date()}")
    allb = b.sort_values("begin").reset_index(drop=True)
    return DL.main_session(allb).sort_values("begin").reset_index(drop=True), allb


def rv_diss(allb: pd.DataFrame) -> pd.Series:
    """RV диссертации: Σ квадратов ln(close_i/close_{i-1}) по ВСЕМ барам подряд (ночной разрыв входит), по дате бара."""
    r = np.log(allb["close"]).diff()
    return (r ** 2).groupby(allb["begin"].dt.normalize()).sum()


def gate_rows(t: str, rv_o: pd.Series, tol: float = 1e-9) -> list:
    """Ворота П-1 бумаги: по годам доля дат |Σr²/RV − 1| > tol — (а) все бары как в диссертации, (б) бары 10:00…18:40."""
    main, allb = load_main(t)
    ir = DL.intraday_returns(main)
    rm = (ir["r"] ** 2).groupby(ir["date"]).sum()
    j = pd.DataFrame({"rv": rv_o}).join(rv_diss(allb).rename("a")).join(rm.rename("m"))
    bad_a, bad_m = ~((j["a"] / j["rv"] - 1).abs() <= tol), ~((j["m"] / j["rv"] - 1).abs() <= tol)
    g = pd.DataFrame({"year": j.index.year, "bad_all": bad_a.to_numpy(), "bad_main": bad_m.to_numpy()}).groupby("year")
    return [dict(ticker=t, year=int(y), n=int(len(d)), share_bad_all=float(d["bad_all"].mean()),
                 share_bad_main=float(d["bad_main"].mean())) for y, d in g]


def profile(r2: np.ndarray, pr: np.ndarray) -> np.ndarray:
    """Профиль слотов p̄ (S, 53): среднее r²_j/RV по ≤ 250 прошлым сессиям слота (< s); < 20 наблюдений — среднее годных слотов дня (нет — 1)."""
    S = len(r2)
    share = np.where(pr, r2 / np.maximum(r2.sum(1), 1e-300)[:, None], 0.0)
    pbar, cnt = np.full((S, SLOTS), np.nan), np.zeros((S, SLOTS))
    for j in range(SLOTS):
        ix = np.flatnonzero(pr[:, j])
        if len(ix) == 0:
            continue
        pbar[ix, j] = pd.Series(share[ix, j]).rolling(PROF_WIN, min_periods=1).mean().shift(1).to_numpy()
        cnt[ix, j] = pd.Series(np.ones(len(ix))).rolling(PROF_WIN, min_periods=1).sum().shift(1).fillna(0).to_numpy()
    good = pr & np.isfinite(pbar) & (cnt >= MIN_OBS) & (np.nan_to_num(pbar) > 0)
    out = np.ones((S, SLOTS))
    for s in range(S):
        if good[s].any():
            out[s] = np.where(good[s], pbar[s], pbar[s][good[s]].mean())
    return np.where(pr, out, 0.0)


def _perm_range(r: np.ndarray, u: np.ndarray, l: np.ndarray, rng) -> tuple:
    """(D наблюдаемый, E_перест[D]) для дня: бар 1 на месте, бары 2…K — перестановки. Размах — max(c_{k-1}+u_k) − min(c_{k-1}+l_k) от открытия."""
    K = len(r)
    c1 = r[0]
    hi0, lo0 = u[0], l[0]
    if K == 1:
        return 1e4 * (hi0 - lo0) ** 2, 1e4 * (hi0 - lo0) ** 2

    def rng_of(idx):
        cum = c1 + np.cumsum(r[idx], axis=-1)
        prev = np.concatenate([np.full(cum.shape[:-1] + (1,), c1), cum[..., :-1]], axis=-1)
        return np.maximum(hi0, (prev + u[idx]).max(-1)) - np.minimum(lo0, (prev + l[idx]).min(-1))
    ident = np.arange(1, K)
    obs = rng_of(ident)
    idx = rng.permuted(np.tile(ident, (N_PERM, 1)), axis=1)
    return 1e4 * obs ** 2, float(1e4 * (rng_of(idx) ** 2).mean())


def day_table(t: str, k: int, rv_o: pd.Series | None = None) -> tuple:
    """Таблица дней бумаги `t` (номер k — для seed) без фильтра W1-A: -> (DataFrame, входы фильтра dict)."""
    b, _ = load_main(t)
    ir = DL.intraday_returns(b)
    day = b["begin"].dt.normalize().to_numpy()
    first = np.r_[True, day[1:] != day[:-1]]
    base = np.where(first, b["open"].to_numpy(float), np.r_[np.nan, b["close"].to_numpy(float)[:-1]])
    r = ir["r"].to_numpy(float)
    u, l = np.log(b["high"].to_numpy(float) / base), np.log(b["low"].to_numpy(float) / base)
    mins = (b["begin"].dt.hour * 60 + b["begin"].dt.minute).to_numpy()
    slot = (mins - 600) // 10
    ud, st, K = np.unique(day, return_index=True, return_counts=True)
    keep = (K >= MIN_BARS) & (pd.DatetimeIndex(ud).dayofweek < 5)  # шкала С: без сессий выходного дня (протокол разд. 2, толкование 17)
    S = int(keep.sum())
    r2, pr = np.zeros((S, SLOTS)), np.zeros((S, SLOTS), bool)
    rows, dates = [], []
    for s, (d0, a0, kk) in enumerate(zip(ud[keep], st[keep], K[keep])):
        sl = slot[a0:a0 + kk]
        if (mins[a0:a0 + kk] - 600).min() < 0 or sl.max() >= SLOTS or len(set(sl)) != kk:
            raise ValueError(f"{t} {d0}: бары вне сетки 10:00…18:40 или дубль слота")
        r2[s, sl], pr[s, sl] = (100 * r[a0:a0 + kk]) ** 2, True
        dates.append(d0)
    pbar = profile(r2, pr)
    absr, bs = np.abs(r), np.r_[0, np.cumsum(K[keep])]
    # бары только сохранённых сессий подряд (для порога экстремальности)
    sel = np.concatenate([np.arange(a0, a0 + kk) for a0, kk in zip(st[keep], K[keep])])
    ab = absr[sel]
    rvs = r2.sum(1)
    w = pbar / np.maximum(pbar.sum(1), 1e-300)[:, None]
    z2 = np.log(((r2 / rvs[:, None]) ** 2).sum(1) / (w ** 2).sum(1))
    wl, sl_ = w[:, LAST].sum(1), (r2[:, LAST] / rvs[:, None]).sum(1)
    wl1 = np.where(wl > 0, wl, 1.0)
    z3 = np.where(wl > 0, np.log((sl_ + 0.01 * wl1) / (1.01 * wl1)), np.nan)
    e, xd, xdr = np.zeros(S, int), np.full(S, np.nan), np.full(S, np.nan)
    for s, (d0, a0, kk) in enumerate(zip(ud[keep], st[keep], K[keep])):
        past = ab[:bs[s]]
        if s >= MIN_OBS:
            e[s] = int(ab[bs[s]:bs[s + 1]].max() > np.quantile(past, Q_EXT))
        rng = np.random.default_rng([k, pd.Timestamp(d0).toordinal()])
        dobs, dexp = _perm_range(r[a0:a0 + kk], u[a0:a0 + kk], l[a0:a0 + kk], rng)
        xd[s], xdr[s] = dexp / rvs[s], dobs / rvs[s]
    tab = pd.DataFrame({"date": pd.DatetimeIndex(dates), "ticker": t, "K": K[keep], "rvc": rvs / 1e4, "lg": np.log(rvs / K[keep]),
                        "e": e, "z2": z2, "z3": z3, "xD": xd, "xDr": xdr})
    m =np.concatenate([kk * w[s, slot[a0:a0 + kk]] for s, (a0, kk) in enumerate(zip(st[keep], K[keep]))])
    a = 1e4 * r[sel] ** 2 / m
    start = np.concatenate([[0], np.cumsum(K[keep])]).astype(np.int64)
    return tab, dict(a=a, lm=np.log(m), start=start, reset=np.r_[True, np.zeros(S - 1, bool)])


def filter_states(tab: pd.DataFrame, inp: dict) -> pd.DataFrame:
    """xW (динамика), xWs (статика), xWp (сдвиг на 252 сессии бумаги) — θ каждого года Y по сессиям < 01.01.Y; остальное — NaN."""
    d = pd.DatetimeIndex(tab["date"])
    xw, xs = np.full(len(tab), np.nan), np.full(len(tab), np.nan)
    for Y in range(2017, 2022):
        s_end = int((d < pd.Timestamp(Y, 1, 1)).sum())
        try:
            th, _ = WF.fit(inp["a"], inp["lm"], inp["start"], inp["reset"], s_end)
        except ValueError:
            continue
        L = WF.filt(th, inp["a"], inp["lm"], inp["start"], inp["reset"])[1]
        stt = WF.static_root(inp["a"], inp["start"], th[3])
        sel = np.asarray(d.year == Y)
        xw[sel], xs[sel] = (L - tab["lg"].to_numpy())[sel], (stt - tab["lg"].to_numpy())[sel]
    xp = np.full(len(tab), np.nan)
    xp[SHIFT:] = xw[:-SHIFT]
    return tab.assign(xW=xw, xWs=xs, xWp=xp)


def code_sha() -> str:
    h = hashlib.sha256()
    for p in (Path(__file__), Path(WF.__file__)):
        h.update(p.read_bytes())
    return h.hexdigest()


def build(force: bool = False) -> pd.DataFrame:
    """Все 17 бумаг -> parquet (новый файл; существующий не перезаписывается без force)."""
    if OUT.exists() and not force:
        return pd.read_parquet(OUT)
    parts = []
    for k, t in enumerate(data.TICKERS):
        tab, inp = day_table(t, k)
        parts.append(filter_states(tab, inp))
        print("m10", t, len(tab), flush=True)
    df = pd.concat(parts, ignore_index=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    OUT.with_suffix(".json").write_text(json.dumps({"code_sha256": code_sha(), "max_date": str(df["date"].max().date()), "rows": len(df)}))
    return df


def rvc_map(df: pd.DataFrame) -> dict:
    return {t: g.set_index("date")["rvc"] for t, g in df.groupby("ticker")}
