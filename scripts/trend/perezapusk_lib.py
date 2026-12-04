"""Л3: перезапуск S3/S4 (daily, A/B/C/D) кодом диссертации без правки moex_volatility.

Выходы пишет только perezapusk.py в docs/plany/trend/perezapusk/. Здесь — чистые функции:
обрезка по границе, прогон одной бумаги (логика v4 + run_v4_2026_fix), сверка.
"""
import os
import sys
import hashlib
from pathlib import Path
from math import sqrt

import numpy as np
import pandas as pd

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")

ROOT = Path(__file__).resolve().parents[2]
MV = ROOT / "moex_volatility"
SAVED = MV / "results" / "final" / "strategies" / "walkforward_v4"
CUTOFF = pd.Timestamp("2026-02-27")
STRATS = ("S3", "S4")
YEARS = (2022, 2023, 2024, 2025)
KEYS = ["strategy", "approach", "ticker", "date"]


def clip_date(df, col, cutoff=CUTOFF):
    """Обрезка date <= cutoff сразу после чтения."""
    d = pd.to_datetime(df[col])
    return df[d <= cutoff].reset_index(drop=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dir_shas(d):
    """sha файлов верхнего уровня каталога."""
    return {p.name: sha256(p) for p in sorted(Path(d).iterdir()) if p.is_file()}


def load_modules(scripts_dir=None):
    """Импорт модулей диссертации с ограничением S3/S4, daily, годов; OUT_DIR не используется.

    scripts_dir — копия скриптов другого коммита (git archive в каталог вне репозитория);
    данные всегда из moex_volatility/results/final/strategies/data (DATA_DIR переопределяется).
    """
    sys.path.insert(0, str(scripts_dir or MV / "scripts"))
    import strategies_walkforward as swf
    import strategies_walkforward_v4 as v4
    swf.DATA_DIR = v4.DATA_DIR = MV / "results" / "final" / "strategies" / "data"
    v4.TIMEFRAMES = ["daily"]
    v4.STRATEGY_IDS = list(STRATS)
    for mod in (swf, v4):
        mod.A_TEST_YEARS = list(YEARS)
        mod.BCD_TEST_YEARS = list(YEARS)
    return swf, v4


def load_inputs(swf):
    """Сырые цены и прогнозы диссертации, обрезка по CUTOFF сразу при чтении."""
    dd = swf.DATA_DIR
    daily = pd.read_parquet(dd / "ohlcv_daily_full.parquet")
    daily["date"] = pd.to_datetime(daily["date"])
    daily = clip_date(daily, "date")
    vpred = pd.read_parquet(dd / "vpred_aligned.parquet")
    vpred["date"] = pd.to_datetime(vpred["date"])
    vpred = clip_date(vpred, "date")
    return daily, vpred


def _sigma_dict(vpred, ticker, dates, n):
    out = {}
    vp = vpred[vpred["ticker"] == ticker].sort_values("date")
    vd = pd.to_datetime(vp["date"].values)
    for h in ("h1", "h5", "h22"):
        col = f"sigma_{h}"
        if col not in vp.columns:
            continue
        arr = np.full(n, np.nan)
        idx = np.searchsorted(vd, dates, side="right") - 1
        ok = idx >= 0
        arr[ok] = vp[col].values[idx[ok]]
        out[h] = arr
    return out


def run_ticker(swf, v4, daily, vpred, ticker, strats=STRATS):
    """Позиции A/B/C/D по годам 2022-2025 и 2026 (из массива года 2025, как run_v4_2026_fix)."""
    tdf = daily[daily["ticker"] == ticker].sort_values("date").reset_index(drop=True)
    close, high, low = (tdf[c].values.astype(np.float64) for c in ("close", "high", "low"))
    open_arr, volume = (tdf[c].values.astype(np.float64) for c in ("open", "volume"))
    dates = pd.to_datetime(tdf["date"].values)
    n = len(close)
    log_ret = np.zeros(n)
    log_ret[:-1] = np.log(close[1:] / np.maximum(close[:-1], 1e-12))
    ind = swf.compute_base(close, high, low, open_arr, volume, False)
    sg = swf.SIGNAL_GRIDS
    sma = swf.precompute_sma_cache(close, sorted(set(sg["S1"].get("ma_window", []) + sg["S2"].get("bb_window", []))))
    dc = swf.precompute_donchian_cache(high, low, sg["S3"].get("dc_window", []))
    st = swf.precompute_supertrend_cache(high, low, close, sg["S4"].get("atr_period", []), sg["S4"].get("multiplier", []))
    vw = swf.precompute_vwap_cache(close, high, low, volume, sg["S6"].get("vwap_window", []))
    pivot = {"classic": swf.calc_pivot_daily(high, low, close, "classic")}
    sig = _sigma_dict(vpred, ticker, dates, n)
    rows, trades = [], []
    ys26 = swf._year_bounds(dates, 2026)[0]
    for sid in strats:
        sname = swf.STRATEGY_NAMES[sid]
        a, ap, atr, aex = v4.approach_a_v4(sid, "daily", close, high, low, volume, open_arr, ind,
                                           sma, dc, st, vw, pivot, None, dates, False, log_ret)
        b, _, _ = v4.approach_b_v4(sid, "daily", close, high, low, volume, ind, sma, dc, st, vw,
                                   pivot, None, dates, sig, False, log_ret, ap, aex)
        c, _, _ = v4.approach_c_v4(sid, "daily", dates, a, sig, False, log_ret, n)
        d, _, _ = v4.approach_d_v4(sid, "daily", dates, a, sig, False, log_ret, n)
        for year, tl in atr.items():
            trades.extend(v4._trades_to_rows_v4(tl, sname, "daily", ticker, "A", year, dates))
        for ap_name, res in (("A", a), ("B", b), ("C", c), ("D", d)):
            for year in YEARS:
                arr = res.get(year)
                if arr is None:
                    continue
                s, e = swf._year_bounds(dates, year)[0], swf._year_bounds(dates, year + 1)[0]
                rows.extend(_rows(dates, sname, ticker, ap_name, year, arr, log_ret, s, e))
            arr25 = res.get(2025)
            if arr25 is not None and ys26 < n:
                rows.extend(_rows(dates, sname, ticker, ap_name, 2026, arr25, log_ret, ys26, n))
    return rows, trades


def _rows(dates, sname, ticker, ap, year, arr, log_ret, s, e):
    return [(dates[b], sname, "daily", ticker, ap, year,
             round(float(arr[b]), 6), round(float(arr[b] * log_ret[b]), 8)) for b in range(s, min(e, len(arr)))]


POS_COLS = ["date", "strategy", "tf", "ticker", "approach", "test_year", "position", "daily_gross_return"]


def to_frame(rows):
    return pd.DataFrame(rows, columns=POS_COLS)


def load_saved():
    """Сохранённые позиции S3/S4 daily 2022-2026 (daily_positions.parquet уже содержит слитые 2026)."""
    p = pd.read_parquet(SAVED / "daily_positions.parquet")
    p = p[(p["tf"] == "daily") & p["strategy"].isin(["S3_Donchian", "S4_Supertrend"])
          & p["approach"].isin(list("ABCD")) & (p["test_year"] >= 2022)]
    return clip_date(p, "date")


def compare(new, old, tol=1e-9):
    """Сверка по (strategy, approach, ticker, date). Возвращает (сводка, по бумагам и годам)."""
    dup_old = int(old.duplicated(KEYS).sum())
    dup_new = int(new.duplicated(KEYS).sum())
    o = old.drop_duplicates(KEYS, keep="last")
    n = new.drop_duplicates(KEYS, keep="last")
    m = n.merge(o, on=KEYS, how="outer", suffixes=("_n", "_o"), indicator=True)
    both = m[m["_merge"] == "both"].copy()
    both["dpos"] = (both["position_n"] - both["position_o"]).abs()
    both["dret"] = (both["daily_gross_return_n"] - both["daily_gross_return_o"]).abs()
    both["same"] = both["dpos"] <= tol
    both["year"] = pd.to_datetime(both["date"]).dt.year
    g = both.groupby(["strategy", "approach"])
    summ = g.agg(n=("same", "size"), share_same=("same", "mean"),
                 max_dpos=("dpos", "max"), max_dret=("dret", "max")).reset_index()
    summ["only_new"] = [int(((m["_merge"] == "left_only") & (m["strategy"] == s) & (m["approach"] == a)).sum())
                        for s, a in zip(summ["strategy"], summ["approach"])]
    summ["only_old"] = [int(((m["_merge"] == "right_only") & (m["strategy"] == s) & (m["approach"] == a)).sum())
                        for s, a in zip(summ["strategy"], summ["approach"])]
    by = both.groupby(["strategy", "approach", "ticker", "year"]).agg(
        n=("same", "size"), share_same=("same", "mean"), n_diff=("same", lambda x: int((~x).sum())),
        max_dpos=("dpos", "max"), max_dret=("dret", "max")).reset_index()
    return {"dup_old": dup_old, "dup_new": dup_new}, summ, by
