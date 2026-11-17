"""W12-DX, признаки четырёх информационных групп по сессиям SBER (план `docs/otchety/harj_struct/W12/DX/PLAN.md`, разд. 2). Ничего не пишет.
Статус: DEVELOPMENT / разведка. Только бары ≤ cut 18:40 (`Src().bars`); дни — `daily.build_daily` (правило дней IMOEX, как `wk_data`); сетка 53 слота, профиль, z2/z3 —
`wa_data`, `wk_data` (импорт без правки). Скользящие окна — по сессиям склада, только сессии ≤ s (`roll`). Цели t⁺ не читаются: признак сессии s зависит от баров ≤ s.
API: `COLS` (группа -> имена), `SESS` (сессионные ряды для G2); `build(cut) -> dict` (days, rv, z2, z3, признаки G1, G3, G4, ряды G2, `bars_sha`); `roll(x, w)`; `shift(n, k)`."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from models_v2 import daily as D
from models_v2.s4.prov4 import PAPERS
from models_v2.s17.fwd_src import LAST_SESSION, Src
from models_v2.s18 import rr_data as RR
from models_v2.s18 import wa_data as WA
from models_v2.s18 import wk_data as WKD

FIRST, EPS, MIN_PAP = np.arange(0, 6), 0.01, 8
COLS = {"G1": ("a_close", "a_open", "a_asym", "a_ret", "a_gap"), "G2": ("b1", "b5", "b22", "b66", "bj"),
        "G3": ("c_rq", "c_rq5", "c_20", "c_miss", "c_park"), "G4": ("m_imx", "m_rel", "m_ret", "m_gap", "m_brd")}
SESS = ("rv1", "rv5", "rv22", "rv66", "bj")     # G2: b_k = ln(rv_k / F) считается в `w12dx` с F своей пары


def roll(x, w: int) -> np.ndarray:
    """Среднее x по w последним сессиям ≤ s (включая s); меньше w сессий или NaN в окне — NaN."""
    x, out = np.asarray(x, float), np.full(len(x), np.nan)
    if len(x) >= w:
        out[w - 1:] = np.lib.stride_tricks.sliding_window_view(x, w).mean(axis=1)
    return out


def shift(n: int, k: int) -> np.ndarray:
    """Индекс сессии s − k (без переноса: s < k -> −1)."""
    s = np.arange(n) - k
    return np.where(s >= 0, s, -1)


def ohlc(bars: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Основная сессия дней `days`: open первого бара, close последнего, max high, min low."""
    m = D.main_session(bars).sort_values("begin")
    m = m[m["begin"].dt.normalize().isin(days)]
    g = m.groupby(m["begin"].dt.normalize())
    return pd.DataFrame({"o": g["open"].first(), "c": g["close"].last(), "h": g["high"].max(), "l": g["low"].min()}).reindex(days)


def day_feats(rv, o: pd.DataFrame) -> tuple:
    """(r_oc/√RV в единицах σ дня, ln(1 + 1e4·g²/RV)): g — open дня против close предыдущей сессии ряда."""
    oo, cc = o["o"].to_numpy(float), o["c"].to_numpy(float)
    g = np.r_[np.nan, np.log(oo[1:] / cc[:-1])]
    return 100.0 * np.log(cc / oo) / np.sqrt(rv), np.log1p(1e4 * g ** 2 / rv)


def sber(src: Src, cut) -> dict:
    b = src.bars("SBER", cut)
    dd, _ = D.build_daily(b, src.index_days(cut))
    t = WA.bars_table(b, dd)
    days = pd.DatetimeIndex(dd.index)
    y, pr, i = WA._grid(t, days)
    rg = np.zeros_like(y)
    rg[i, t["slot"].to_numpy()] = t["r"].to_numpy(float)
    pbar, _ = WA.profile(y, pr)
    K, rv = dd["n_bars"].to_numpy(int), dd["rv"].to_numpy(float)
    m = np.where(pr, K[:, None] * pbar / pbar.sum(1)[:, None], 0.0)
    z2, z3 = WKD.features(y, pr, m, K)
    with np.errstate(divide="ignore", invalid="ignore"):
        sh, w = np.where(pr, y / rv[:, None], 0.0), np.where(pr, m / K[:, None], 0.0)
        sF, wF = sh[:, FIRST].sum(1), w[:, FIRST].sum(1)
        a_open = np.where(wF > 0, np.log((sF + EPS * wF) / ((1.0 + EPS) * wF)), np.nan)
        a_asym = ((y * (rg > 0)).sum(1) - (y * (rg < 0)).sum(1)) / rv
        o = ohlc(b, days)
        a_ret, a_gap = day_feats(rv, o)
        c_rq = np.log(K * (y ** 2).sum(1) / (3.0 * rv ** 2))
        r20 = np.add.reduceat(rg, np.arange(0, WA.SLOTS, 2), axis=1)
        c_20 = np.log(1e4 * (r20 ** 2).sum(1) / rv)
        c_park = np.log(1e4 * np.log(o["h"].to_numpy(float) / o["l"].to_numpy(float)) ** 2 / (4.0 * np.log(2.0)) / rv)
    j = dd["j"].to_numpy(float)
    f = dict(days=days, rv=rv, K=K, z2=z2, z3=z3, a_close=z3, a_open=a_open, a_asym=a_asym, a_ret=a_ret, a_gap=a_gap, c_rq=c_rq, c_rq5=roll(c_rq, 5), c_20=c_20,
             c_miss=np.log(WA.SLOTS / K), c_park=c_park, rv1=rv, rv5=roll(rv, 5), rv22=roll(rv, 22), rv66=roll(rv, 66))
    with np.errstate(divide="ignore", invalid="ignore"):
        f["bj"] = 5.0 * roll(j, 5) / (5.0 * roll(rv, 5))
    return f, b


def market(src: Src, cut, days: pd.DatetimeIndex, rv: np.ndarray) -> tuple:
    bI = src.bars("IMOEX", cut)
    dI, _ = D.build_daily(bI, None)
    dI_days = pd.DatetimeIndex(dI.index)
    rvI = dI["rv"].to_numpy(float)
    rI, gI = day_feats(rvI, ohlc(bI, dI_days))
    with np.errstate(divide="ignore", invalid="ignore"):
        on = lambda x: pd.Series(x, index=dI_days).reindex(days).to_numpy(float)  # noqa: E731
        rvi = on(rvI)
        imx = on(np.log(rvI / roll(rvI, 22)))
        lr = np.log(rv / rvi)
        rel = lr - roll(lr, 66)
    h, idays, cols = hashlib.sha256(RR.bars_sha(bI).encode()), src.index_days(cut), []
    for p in PAPERS:
        bp = src.bars(p, cut)
        h.update(RR.bars_sha(bp).encode())
        dp, _ = D.build_daily(bp, idays)
        x = dp["rv"].to_numpy(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            cols.append(pd.Series(np.log(x / roll(x, 22)), index=pd.DatetimeIndex(dp.index)).reindex(days).to_numpy(float))
    P = np.column_stack(cols)
    ok = np.isfinite(P).sum(1)
    with np.errstate(all="ignore"):
        brd = np.where(ok >= MIN_PAP, np.nanmedian(np.where(np.isfinite(P), P, np.nan), axis=1), np.nan)
    return dict(m_imx=imx, m_rel=rel, m_ret=on(rI), m_gap=on(gI), m_brd=brd, n_pap=ok), h.hexdigest()


def build(cut=LAST_SESSION) -> dict:
    src = Src()
    f, b = sber(src, cut)
    g, hm = market(src, cut, f["days"], f["rv"])
    f.update(g)
    for k in [c for cs in COLS.values() for c in cs if c in f] + list(SESS):
        f[k] = np.where(np.isfinite(f[k]), f[k], np.nan)
    f["bars_sha"] = hashlib.sha256((RR.bars_sha(b) + hm).encode()).hexdigest()
    return f
