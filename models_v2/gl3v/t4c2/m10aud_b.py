"""Р4-H1, аудит данных M10 2022–2025, проверки 5–9 блока п. 5 (Ж-314): пропуски и события, утечка (PIT на реальных барах), замки, отказ на барах 2026."""
from __future__ import annotations

import json
import tempfile

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.t4 import c1_m10 as M
from models_v2.gl3v.t4c2.m10aud_a import START

D0 = pd.Timestamp("2023-06-30")
PIT_COLS = ["K", "rvc", "lg", "e", "z2", "z3", "xD", "xDr"]


def rv_worst(bars: dict, rv_tab: pd.DataFrame, n: int = 8) -> pd.DataFrame:
    """Даты с наибольшим расхождением Σr² всех баров и RV панели (2022–2025)."""
    P = pd.read_parquet(data.FEATURES_DISS, columns=["date", "ticker", "rv"], filters=[("date", "<=", M.END)])
    P["date"] = pd.to_datetime(P["date"])
    rows = []
    for t in rv_tab[rv_tab["eq_all_1e9"] < 1.0]["ticker"].unique():
        j = pd.DataFrame({"rv": P[P["ticker"] == t].set_index("date")["rv"]}).join(M.rv_diss(bars[t][1]).rename("a"))
        j = j[j.index >= START]
        rel = (j["a"] / j["rv"] - 1).abs()
        rows += [dict(ticker=t, date=str(d.date()), rv_panel=float(j.loc[d, "rv"]), rv_bars=float(j.loc[d, "a"]), rel=float(rel[d])) for d in rel[rel > 1e-9].index]
    return pd.DataFrame(rows).sort_values("rel", ascending=False).head(n).reset_index(drop=True)


def events(bars: dict, thr: float = 0.15, n: int = 12) -> tuple:
    """(крупнейшие скачки close между соседними барами |ln| > thr; число баров с нарушением OHLC / неположительной ценой)."""
    rows, bad = [], 0
    for t, (_, a) in bars.items():
        w = a[a["begin"] >= START]
        r = np.log(a["close"]).diff().loc[w.index]
        bad += int(((w["high"] < w["low"]) | (w[["open", "high", "low", "close"]] <= 0).any(axis=1)).sum())
        rows += [dict(ticker=t, begin=str(a.loc[i, "begin"]), ratio=float(np.exp(r[i]))) for i in r[r.abs() > thr].index]
    df = pd.DataFrame(rows)
    return (df.assign(a=df["ratio"].map(lambda x: abs(np.log(x)))).sort_values("a", ascending=False).drop(columns="a").head(n).reset_index(drop=True) if len(df) else df), bad


def _two_runs(allb: pd.DataFrame, seed: int = 0) -> tuple:
    """day_table на барах ≤ 2025-12-31 и на тех же барах, где бары после D0 умножены на случайные множители; -> две таблицы."""
    rng = np.random.default_rng(seed)
    f = allb.copy()
    fut = f["begin"] > D0 + pd.Timedelta(days=1)
    k = np.exp(rng.normal(0, 0.05, int(fut.sum())))
    for c in ("open", "high", "low", "close"):
        f.loc[fut, c] = f.loc[fut, c].to_numpy() * k
    old, out = M.BARS, []
    with tempfile.TemporaryDirectory() as d:
        try:
            M.BARS = type(old)(d)
            allb.to_parquet(M.BARS / "AAA.parquet", index=False)
            f.to_parquet(M.BARS / "BBB.parquet", index=False)
            out = [M.day_table(t, 14)[0] for t in ("AAA", "BBB")]
        finally:
            M.BARS = old
    return out[0], out[1]


def pit_real(bars: dict) -> dict:
    """PIT на реальных барах SBER: бары после 2023-06-30 искажены -> строки склада дат ≤ 2023-06-30 не меняются (побитно); искажённые будущие даты меняются."""
    a, b = _two_runs(bars["SBER"][1])
    ok, fut = (a["date"] <= D0).to_numpy(), (a["date"] > D0).to_numpy()
    same = {c: bool(np.array_equal(a[c].to_numpy()[ok], b[c].to_numpy()[ok], equal_nan=True)) for c in PIT_COLS}
    return dict(rows_past=int(ok.sum()), rows_future=int(fut.sum()), same_past=same, future_changed=bool(not np.array_equal(a["xD"].to_numpy()[fut], b["xD"].to_numpy()[fut])))


def locks() -> dict:
    """Только stat/exists: права и время файлов баров, test_locked, замки `zamki.json`."""
    fs = sorted(M.BARS.glob("*.parquet"))
    z = json.loads((M.ROOT / ".claude/hooks/zamki.json").read_text(encoding="utf-8"))
    st = [p.stat() for p in fs]
    return dict(dir=str(M.BARS.relative_to(M.ROOT)), dir_mode=oct(M.BARS.stat().st_mode & 0o777), n_files=len(fs), file_modes=sorted({oct(s.st_mode & 0o777) for s in st}),
                mtime_min=str(pd.Timestamp(min(s.st_mtime for s in st), unit="s").date()), mtime_max=str(pd.Timestamp(max(s.st_mtime for s in st), unit="s").date()),
                test_locked_exists=(M.ROOT / "test_locked").exists(), zakrytye_papki=z["zakrytye_papki"], tolko_dopisyvanie=z.get("tolko_dopisyvanie", []),
                under_closed_folder=any(str(M.BARS.relative_to(M.ROOT)).startswith(x) for x in z["zakrytye_papki"]),
                opened_files=sorted(str(p.relative_to(M.ROOT)) for p in M.ROOT.rglob("OPENED_*.json") if "data/iss_check" in str(p)))


def selftest_2026() -> dict:
    """Синтетика с баром 2026: `load_main` его не возвращает; при снятом фильтре — `ScopeError` (страховка)."""
    rng, old, res = np.random.default_rng(0), M.BARS, {}
    days = list(pd.bdate_range("2025-12-29", "2026-01-12"))
    b = pd.concat([pd.DataFrame({"begin": pd.Timestamp(d) + pd.to_timedelta(600 + 10 * np.arange(53), unit="m"), "open": 100.0, "high": 101.0, "low": 99.0,
                                 "close": 100 + rng.normal(0, 0.1, 53)}) for d in days], ignore_index=True)
    with tempfile.TemporaryDirectory() as d:
        try:
            M.BARS = type(old)(d)
            b.to_parquet(M.BARS / "AAA.parquet", index=False)
            _, a = M.load_main("AAA")
            res["max_begin_returned"] = str(a["begin"].max())
            res["bars_2026_in_file"] = int((b["begin"] >= M.CUT).sum())
            res["bars_2026_returned"] = int((a["begin"] >= M.CUT).sum())
            real_read = M.pd.read_parquet
            M.pd.read_parquet = lambda p, **kw: real_read(p, **{k: v for k, v in kw.items() if k != "filters"})
            try:
                M.load_main("AAA")
                res["scope_error_without_filter"] = False
            except data.ScopeError:
                res["scope_error_without_filter"] = True
            finally:
                M.pd.read_parquet = real_read
        finally:
            M.BARS = old
    return res


def real_max_begin(bars: dict) -> str:
    return str(max(a["begin"].max() for _, a in bars.values()))
