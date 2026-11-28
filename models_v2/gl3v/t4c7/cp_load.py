"""Цикл 7 гибрида, K7-5a: M10-доходности 17 бумаг на общей сетке сессий и PIT-фактор «PC1 остальных 16» (ARH7 разд. 11, C7_CARD_h5 разд. 3).

Бары — только через `t4/c1_m10.load_main` (основная сессия 10:00…18:40, бары ≤ 2025-12-31, `c1_m10.END`); дальше dev обрезается по дате ≤ 2021-12-31.
Сессия бумаги — рабочий день (пн–пт) с ≥ 42 барами (`MIN_BARS`); иначе строка сессии у бумаги — NaN. Календарь — объединение сессий 17 бумаг.
R[s, k, i] — ln-доходность бара k (слот (мин − 600)//10, 53 слота) бумаги i; rvo[s, i] — RV шкалы О (Σ квадратов по ВСЕМ барам даты, ночь входит).
Фактор бумаги i в сессии s: нагрузки PC1 (`s18.c_factor`, k = 1) остальных 16 бумаг по 120 сессиям строго < s; бумага i в фактор не входит.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2 import daily as DL
from models_v2.gl3v.common import data
from models_v2.gl3v.t4 import c1_m10 as M
from models_v2.s18 import c_factor as CF

SLOTS, MIN_BARS, W_SESS, MIN_HIST, MIN_FIT = M.SLOTS, M.MIN_BARS, CF.W_SESS, CF.MIN_HIST, 200
END = {"dev": pd.Timestamp("2021-12-31"), "full": M.END}
OUT = Path(os.environ.get("C7_DATA", M.ROOT / "data/regen/gl3v/T4")) / "C7_cp.parquet"
OUT_DAYS = OUT.with_name("C7_cp_days.parquet")


@dataclass
class Panel:
    dates: pd.DatetimeIndex   # (S,) общий календарь сессий
    R: np.ndarray             # (S, 53, P) доходности баров, NaN — нет бара / не сессия бумаги
    nb: np.ndarray            # (S, P) число баров основной сессии (0 — не сессия)
    rvo: np.ndarray           # (S, P) RV шкалы О (raw ln²), NaN — нет
    tickers: tuple

    def others(self, i: int) -> np.ndarray:
        return np.array([j for j in range(len(self.tickers)) if j != i])


def ticker_days(t: str, end: pd.Timestamp) -> tuple:
    """Бумага -> (даты сессий, R (n, 53), nb (n,), rvo по датам сессий); бары ≤ end."""
    main, allb = M.load_main(t)
    main, allb = main[main["begin"] <= end + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)], allb[allb["begin"].dt.normalize() <= end]
    ir = DL.intraday_returns(main)
    day = main["begin"].dt.normalize().to_numpy()
    ud, st, K = np.unique(day, return_index=True, return_counts=True)
    keep = (K >= MIN_BARS) & (pd.DatetimeIndex(ud).dayofweek < 5)
    mins = (main["begin"].dt.hour * 60 + main["begin"].dt.minute).to_numpy()
    slot, r = (mins - 600) // 10, ir["r"].to_numpy(float)
    R = np.full((int(keep.sum()), SLOTS), np.nan)
    for n, (a0, kk) in enumerate(zip(st[keep], K[keep])):
        sl = slot[a0:a0 + kk]
        if sl.min() < 0 or sl.max() >= SLOTS or len(set(sl)) != kk:
            raise ValueError(f"{t}: бары вне сетки 10:00…18:40 или дубль слота")
        R[n, sl] = r[a0:a0 + kk]
    dates = pd.DatetimeIndex(ud[keep])
    return dates, R, K[keep], M.rv_diss(allb).reindex(dates).to_numpy(float)


def build_panel(per: dict, tickers: tuple = data.TICKERS) -> Panel:
    """per[t] = (dates, R, nb, rvo) -> Panel на объединённом календаре."""
    cal = pd.DatetimeIndex(sorted(set().union(*[set(per[t][0]) for t in tickers])))
    S, P = len(cal), len(tickers)
    R, nb, rvo = np.full((S, SLOTS, P), np.nan), np.zeros((S, P), int), np.full((S, P), np.nan)
    for i, t in enumerate(tickers):
        ix = cal.get_indexer(per[t][0])
        R[ix, :, i], nb[ix, i], rvo[ix, i] = per[t][1], per[t][2], per[t][3]
    return Panel(cal, R, nb, rvo, tuple(tickers))


def load(scope: str = "dev") -> Panel:
    """Панель 17 бумаг: dev — сессии ≤ 2021-12-31; full — ≤ 2025-12-31 (из файла `C7_cp*.parquet`, если он есть)."""
    if scope == "full" and OUT.exists() and OUT_DAYS.exists():
        return read_files()
    end = END[scope]
    return build_panel({t: ticker_days(t, end) for t in data.TICKERS})


def write_full(force: bool = False) -> Panel:
    """Новый файл `C7_cp.parquet` (длинный: date, ticker, slot, r) и `C7_cp_days.parquet` (nb, rvo); существующий — не перезаписывается без force."""
    if (OUT.exists() or OUT_DAYS.exists()) and not force:
        raise FileExistsError(str(OUT))
    pn = build_panel({t: ticker_days(t, END["full"]) for t in data.TICKERS})
    s, k, i = np.nonzero(np.isfinite(pn.R))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"date": pn.dates[s], "ticker": np.array(pn.tickers)[i], "slot": k.astype(np.int16), "r": pn.R[s, k, i]}).to_parquet(OUT, index=False)
    d, p = np.nonzero(pn.nb > 0)
    pd.DataFrame({"date": pn.dates[d], "ticker": np.array(pn.tickers)[p], "nb": pn.nb[d, p], "rvo": pn.rvo[d, p]}).to_parquet(OUT_DAYS, index=False)
    return pn


def read_files() -> Panel:
    a, b = pd.read_parquet(OUT), pd.read_parquet(OUT_DAYS)
    if a["date"].max() > END["full"]:
        raise data.ScopeError("C7_cp: даты > 2025-12-31")
    cal = pd.DatetimeIndex(sorted(b["date"].unique()))
    tk = data.TICKERS
    R, nb, rvo = np.full((len(cal), SLOTS, len(tk)), np.nan), np.zeros((len(cal), len(tk)), int), np.full((len(cal), len(tk)), np.nan)
    ti = {t: i for i, t in enumerate(tk)}
    R[cal.get_indexer(a["date"]), a["slot"].to_numpy(int), a["ticker"].map(ti).to_numpy(int)] = a["r"].to_numpy()
    ix, jx = cal.get_indexer(b["date"]), b["ticker"].map(ti).to_numpy(int)
    nb[ix, jx], rvo[ix, jx] = b["nb"].to_numpy(), b["rvo"].to_numpy()
    return Panel(cal, R, nb, rvo, tuple(tk))


def factor(pn: Panel, s: int, i: int) -> dict | None:
    """Фактор бумаги i для сессии s: нагрузки PC1 остальных 16 по окну сессий [s − 120, s − 1] (строго < s) и β_i по тем же барам; None — нет истории/покрытия.

    -> dict(oth (16,), sig (16,), W (16, 1), beta, n_hist, n_fit).
    """
    lo = max(0, s - W_SESS)
    if s - lo < MIN_HIST:
        return None
    oth = pn.others(i)
    Rw = pn.R[lo:s][:, :, oth].reshape(-1, len(oth))
    with np.errstate(all="ignore"):
        ld = CF.loadings(Rw, 1)
        if ld is None:
            return None
        f = CF.scores(Rw, ld[0], ld[1])[:, 0]
    ri = pn.R[lo:s, :, i].reshape(-1)
    m = np.isfinite(f) & np.isfinite(ri)
    ff = float(np.sum(f[m] * f[m]))  # sum, не matmul: на macOS (Accelerate) matmul даёт ложные предупреждения
    if m.sum() < MIN_FIT or not ff > 0:
        return None
    return dict(oth=oth, sig=ld[0], W=ld[1], beta=float(np.sum(f[m] * ri[m]) / ff), n_hist=s - lo, n_fit=int(m.sum()))


def day_factor(pn: Panel, s: int, fc: dict) -> np.ndarray:
    """Фактор f_k баров сессии s (53,) по нагрузкам `fc`; NaN — бар не покрыт (< 8 бумаг)."""
    with np.errstate(all="ignore"):
        return CF.scores(pn.R[s][:, fc["oth"]], fc["sig"], fc["W"])[:, 0]
