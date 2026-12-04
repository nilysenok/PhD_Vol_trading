"""Позиции подхода A (S1, S2, дневной ТФ) кодом коммита c22a4b367 из `v4_c22a/` (без правок).

Каталог вывода и пути задаются снаружи; numba-кэш направлен в `kontr/out/numba_cache`.
"""
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import dannye

KOD = Path(__file__).resolve().parent / "v4_c22a"
OUT_PO_UMOLCHANIYU = Path(__file__).resolve().parent / "out"
STRATEGII = [("S1", "S1"), ("S2", "S2")]   # (id в коде, имя в wf_positions_A)
_MODULI = {}
_CENY = None


def zagruzit_kod(kesh=None):
    """Импортировать вынесенный код; годы теста A — 2022–2025 (переменные модуля)."""
    if _MODULI:
        return _MODULI["swf"], _MODULI["v4"]
    kesh = Path(kesh) if kesh else OUT_PO_UMOLCHANIYU / "numba_cache"
    kesh.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(kesh))
    os.environ["NUMBA_NUM_THREADS"] = "1"
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(KOD))
    import strategies_walkforward as swf
    import strategies_walkforward_v4 as v4
    swf.A_TEST_YEARS = list(dannye.GODA)
    v4.A_TEST_YEARS = list(dannye.GODA)
    _MODULI.update(swf=swf, v4=v4)
    return swf, v4


def spisok_bumag():
    swf, _ = zagruzit_kod()
    return list(swf.TICKERS)


def pozicii_bumagi(ticker, ceny):
    """Позиции A для S1, S2 по одной бумаге; столбцы как в wf_positions_A.parquet."""
    swf, v4 = zagruzit_kod()
    tdf = ceny[ceny["ticker"] == ticker].sort_values("date").reset_index(drop=True)
    close = tdf["close"].values.astype(np.float64)
    high = tdf["high"].values.astype(np.float64)
    low = tdf["low"].values.astype(np.float64)
    op = tdf["open"].values.astype(np.float64)
    vol = tdf["volume"].values.astype(np.float64)
    dates = pd.to_datetime(tdf["date"].values)
    n = len(close)
    lr = np.zeros(n)
    lr[:-1] = np.log(close[1:] / np.maximum(close[:-1], 1e-12))
    ind = swf.compute_base(close, high, low, op, vol, False)
    sma_cache = swf.precompute_sma_cache(
        close, sorted(set(swf.SIGNAL_GRIDS["S1"]["ma_window"] + swf.SIGNAL_GRIDS["S2"]["bb_window"])))
    rows = []
    for sid, sname in STRATEGII:
        res, _, _, _ = v4.approach_a_v4(sid, "daily", close, high, low, vol, op, ind, sma_cache,
                                        {}, {}, {}, {}, None, dates, False, lr)
        for year in dannye.GODA:
            pos = res.get(year)
            if pos is None:
                continue
            ys = swf._year_bounds(dates, year)[0]
            ye = swf._year_bounds(dates, year + 1)[0]
            for bar in range(ys, ye):
                rows.append((dates[bar], ticker, sname, year,
                             round(float(pos[bar]), 6), round(float(pos[bar] * lr[bar]), 8)))
    return pd.DataFrame(rows, columns=["date", "ticker", "strategy", "year", "position",
                                       "daily_gross_return"])


def _rabotnik(ticker):
    t0 = time.time()
    return ticker, pozicii_bumagi(ticker, _CENY), time.time() - t0


def pozicii_vse(ceny, processy=6, log=print):
    """Все 17 бумаг; процессов не больше 8 (fork, ceny наследуются)."""
    global _CENY
    zagruzit_kod()
    _CENY = ceny
    bumagi = spisok_bumag()
    est = set(ceny["ticker"].unique())
    if set(bumagi) - est:
        raise SystemExit(f"в данных нет бумаг: {sorted(set(bumagi) - est)}")
    parts = []
    t0 = time.time()
    with mp.get_context("fork").Pool(min(int(processy), 8)) as pool:
        for i, (tk, df, dt) in enumerate(pool.imap_unordered(_rabotnik, bumagi), 1):
            parts.append(df)
            log(f"  [{i}/{len(bumagi)}] {tk} {len(df)} строк, {dt:.0f} с (всего {time.time() - t0:.0f} с)")
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["strategy", "ticker", "date"]).reset_index(drop=True)
