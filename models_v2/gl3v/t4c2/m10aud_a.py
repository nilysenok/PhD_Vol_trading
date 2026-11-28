"""Р4-H1, аудит данных M10 2022–2025, проверки 1–5 блока п. 5 (Ж-314): доступность, состав, границы дат, основная сессия, формула RV.

Бары читает только `c1_m10.load_main` (фильтр `begin < 2026-01-01` при чтении). Footer parquet (число строк, min/max `begin`) — метаданные, не строки данных.
SHA256 — по байтам файла (журнал состава, `dannye.md` п. 4); значения баров ≥ 2026 в расчёт не входят.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from models_v2 import daily as DL
from models_v2.gl3v.common import data
from models_v2.gl3v.t4 import c1_m10 as M

START = pd.Timestamp("2022-01-01")
YEARS = (2022, 2023, 2024, 2025)


def sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inventory() -> tuple:
    """(таблица 17 читаемых файлов с SHA и footer, список всех файлов каталога, список не читаемых)."""
    allf = sorted(p.name for p in M.BARS.glob("*.parquet"))
    rows = []
    for t in data.TICKERS:
        p = M.BARS / f"{t}.parquet"
        f = pq.ParquetFile(p)
        i = f.schema_arrow.names.index("begin")
        st = [f.metadata.row_group(g).column(i).statistics for g in range(f.metadata.num_row_groups)]
        rows.append(dict(ticker=t, path=str(p.relative_to(M.ROOT)), bytes=p.stat().st_size, sha256=sha(p), rows_footer=f.metadata.num_rows,
                         begin_min_footer=str(min(s.min for s in st)), begin_max_footer=str(max(s.max for s in st))))
    return pd.DataFrame(rows), allf, [n for n in allf if n[:-8] not in data.TICKERS]


def read_all() -> dict:
    """{бумага: (main, allb)} — бары ≤ 2025-12-31 (главная и все)."""
    return {t: M.load_main(t) for t in data.TICKERS}


def bounds(bars: dict) -> pd.DataFrame:
    rows = []
    for t, (_, a) in bars.items():
        w = a[a["begin"] >= START]
        rows.append(dict(ticker=t, begin_min=str(w["begin"].min()), begin_max=str(w["begin"].max()), n_2022_2025=len(w),
                         **{f"n{y}": int((w["begin"].dt.year == y).sum()) for y in YEARS}, n_ge_2026=int((a["begin"] >= M.CUT).sum())))
    return pd.DataFrame(rows)


def sessions(bars: dict) -> tuple:
    """(по бумаге-году: сессий склада, дней с барами основной сессии < 42, выходных с барами; доля баров вне 10:00–18:40) и календарь объединения."""
    rows, cal = [], {}
    for t, (m, a) in bars.items():
        k = m.groupby(m["begin"].dt.normalize()).size()
        k = k[k.index >= START]
        keep = (k >= M.MIN_BARS) & (k.index.dayofweek < 5)
        cal[t] = set(k.index[keep])
        out = a[a["begin"] >= START]
        slot = out["begin"].dt.strftime("%H:%M")
        off = ~((slot >= DL.T_FROM) & (slot <= DL.T_TO))
        for y in YEARS:
            s = k.index.year == y
            o = out["begin"].dt.year == y
            rows.append(dict(ticker=t, year=y, sessions=int((keep & s).sum()), short_lt42=int(((k < M.MIN_BARS) & s).sum()),
                             weekend_with_bars=int(((k.index.dayofweek >= 5) & s).sum()), share_bars_outside_main=float(off[o].mean())))
    return pd.DataFrame(rows), cal


def rv_check(bars: dict) -> pd.DataFrame:
    """Σr² баров против RV панели диссертации (features_all, даты ≤ 2025-12-31): (а) все бары подряд, (б) основная сессия без ночного разрыва."""
    P = pd.read_parquet(data.FEATURES_DISS, columns=["date", "ticker", "rv"], filters=[("date", "<=", M.END)])
    P["date"] = pd.to_datetime(P["date"])
    rows = []
    for t, (m, a) in bars.items():
        ir = DL.intraday_returns(m)
        j = pd.DataFrame({"rv": P[P["ticker"] == t].set_index("date")["rv"]}).join(M.rv_diss(a).rename("a")).join((ir["r"] ** 2).groupby(ir["date"]).sum().rename("m"))
        j = j[(j.index >= START)].dropna(subset=["rv"])
        for y, g in j.groupby(j.index.year):
            ra, rm = (g["a"] / g["rv"] - 1).abs(), (g["m"] / g["rv"] - 1).abs()
            rows.append(dict(ticker=t, year=int(y), n=len(g), n_no_bars=int(g["a"].isna().sum()), eq_all_1e9=float((ra <= 1e-9).mean()), exact_all_1e12=float((ra <= 1e-12).mean()),
                             eq_main_1e9=float((rm <= 1e-9).mean()), med_ratio_main=float(np.nanmedian(g["m"] / g["rv"])), max_rel_all=float(np.nanmax(ra))))
    return pd.DataFrame(rows)
