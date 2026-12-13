"""Л9 п. 2(б), п. 3: опыт с порчей цен — входит ли год Y в отбор параметров A.

Цены портятся только в памяти процесса (множитель на день для open/high/low/close); данные репозитория не меняются.
Режимы: clean (эталон того же варианта), corrupt_Y (второе полугодие Y), control_Y1 (порча года Y+1, кроме первого бара),
boundary_Y1 (порча только первого бара Y+1: его close входит в доходность последнего бара обучения базы),
boundary_Y (порча только первого бара Y: его close входит в доходность последнего бара обучения варианта do_goda_Y).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a_sprav_lib as A  # noqa: E402

SEED = 20261204
SIGMA = 0.15
OPYT_TICKERS = ["SBER", "LKOH", "MTLR"]
OPYT_YEARS = (2023, 2025)
OPYT_VARIANTS = ("baza", "do_goda_Y")
MODES = ("clean", "corrupt_Y", "control_Y1", "boundary_Y1", "boundary_Y")
CSV = A.OUT / "opyt.csv"
META = A.OUT / "opyt_meta.json"
PX = ("open", "high", "low", "close")


def window(daily, ticker, year, mode):
    """[lo, hi) — окно порчи; None для clean."""
    ts = pd.Timestamp
    if mode == "clean":
        return None
    dd = daily[daily["ticker"] == ticker]["date"]
    first = dd[dd >= ts(f"{year + 1}-01-01")].min()
    if mode == "corrupt_Y":
        return ts(f"{year}-07-01"), ts(f"{year + 1}-01-01")
    if mode == "boundary_Y":
        f0 = dd[dd >= ts(f"{year}-01-01")].min()
        return f0, f0 + pd.Timedelta(days=1)
    if mode == "boundary_Y1":
        return first, first + pd.Timedelta(days=1)
    if year + 1 <= 2025:
        return ts(f"{year + 1}-07-01"), ts(f"{year + 2}-01-01")
    return first + pd.Timedelta(days=1), ts("2026-03-01")


def corrupt(daily, ticker, lo, hi, seed=SEED, sigma=SIGMA):
    """Копия цен: в окне [lo, hi) open/high/low/close бумаги умножены на один случайный множитель дня (порядок OHLC сохранён)."""
    d = daily.copy()
    m = ((d["ticker"] == ticker) & (d["date"] >= lo) & (d["date"] < hi)).to_numpy()
    f = np.exp(sigma * np.random.default_rng(seed).standard_normal(int(m.sum())))
    for c in PX:
        v = d[c].to_numpy(copy=True)
        v[m] = v[m] * f
        d[c] = v
    return d, int(m.sum())


def _work(task):
    ticker, year, mode = task
    g = A._G
    lo_hi = window(g["daily"], ticker, year, mode)
    daily, n = (g["daily"], 0) if lo_hi is None else corrupt(g["daily"], ticker, *lo_hi)
    t = time.time()
    _, params = A.run_a(g["swf"], g["v4"], daily, ticker, years=(year,))
    return task, params, n, lo_hi, round(time.time() - t, 1)


def clean_equals_full(variant, params):
    """Эталон опыта (один год) совпадает с записью полного прогона варианта (params.csv)."""
    full = pd.read_csv(A.OUT / variant / "params.csv", float_precision="round_trip")
    new = A.params_frame(params)
    ok = {}
    for (s, t, y), g in new.groupby(["strategy", "ticker", "test_year"]):
        ref = full[(full["strategy"] == s) & (full["ticker"] == t) & (full["test_year"] == y)]
        a, b = g.sort_values("rank").astype(str).values, ref.sort_values("rank")[A.PARAM_COLS].astype(str).values
        ok[(s, t, y)] = bool(a.shape == b.shape and (a == b).all())
    return ok


def run(workers=2):
    rows, meta = [], {"seed": SEED, "sigma": SIGMA, "tickers": OPYT_TICKERS, "years": list(OPYT_YEARS), "sec": {}}
    for variant in OPYT_VARIANTS:
        tasks = [(t, y, m) for t in OPYT_TICKERS for y in OPYT_YEARS for m in MODES]
        t0 = time.time()
        with A.make_pool(variant, workers) as pool:
            res = pool.map(_work, tasks, chunksize=1)
        meta["sec"][variant] = round(time.time() - t0, 1)
        recs = {(task, p[0]): p for task, params, *_ in res for p in params}
        eq = {}
        for task, params, *_ in res:
            if task[2] == "clean":
                eq.update(clean_equals_full(variant, params))
        for task, params, n, lo_hi, sec in res:
            tk, y, mode = task
            for p in params:
                base = recs[((tk, y, "clean"), p[0])]
                c = A.compare_recs(base[5], p[5])
                dc = max(abs(a[3] - b[3]) for a, b in zip(base[5], p[5]))
                rows.append({"variant": variant, "ticker": tk, "test_year": y, "strategy": p[0], "mode": mode,
                             "window": "" if lo_hi is None else f"{lo_hi[0].date()}..{lo_hi[1].date()}",
                             "n_days_corrupted": n, "params_changed": c["params_changed"],
                             "set_changed": c["set_changed"], "criterion_changed": c["criterion_changed"],
                             "max_abs_dcrit": dc, "clean_equals_full": eq[(p[0], tk, y)], "sec": sec})
    out = pd.DataFrame(rows)
    out.to_csv(CSV, index=False)
    meta["csv_sha256"] = A.sha(CSV)
    META.write_text(json.dumps(meta, indent=1))
    return out


def summary(df):
    """По (вариант, режим): сколько из (бумага, год, стратегия) изменили параметры / критерий."""
    g = df.groupby(["variant", "mode"])
    s = g.agg(n=("params_changed", "size"), params=("params_changed", "sum"), sets=("set_changed", "sum"),
              crit=("criterion_changed", "sum"), full_ok=("clean_equals_full", "all")).reset_index()
    return s
