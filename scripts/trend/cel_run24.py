"""Т-009, Л56: счёт точек круга 24 — правила `cel_sel24` (P24) на рынке с дивидендами (`cel_run9.Bundle`: `dv` — сырые цены + дивиденд; основа без дивидендов — рынок без зачислений; вызов —
`cel_run13.wides13`). Показатели обоими исполнениями, `dd_port`, `wr_t`, `mera_t`, `K`, `K_t` по решётке (`cel_grid24`), столбцы календарной шкалы, статистика весов, годовая волатильность портфельного ряда,
заходы бумаг в отбор, наибольшее число бумаг на местах, оборот отбора (`turn`), для TC — доля пересмотров, на которых ограничение по отрасли сменило состав мест (`chg`) — `cel/vol_krug24.json`, реестр
(дозапись; прежние строки не меняются). Статистика двух основ — из `cel/vol_krug19.json`."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid24 as G24  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run12 as R12  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_sel24 as S24  # noqa: E402

VOL24 = R.CEL / "vol_krug24.json"
VOL19 = R.CEL / "vol_krug19.json"


def add_k24(df24, df_prev):
    """K и K_t точек круга 24 по решётке (меры соседей — из таблицы круга или реестра); без соседей K = мера точки; допуск."""
    out = df24.copy()
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df_prev["name"], df_prev[key])), **dict(zip(df24["name"], df24[key]))}
        out[col] = [float(np.mean([m[n]] + [m[x] for x in G24.neighbours_names(n)])) for n in df24["name"]]
    out["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in out.itertuples()]
    return out


def market_of(bundle, pt):
    """(рынок точки, кэш состояний): основа без дивидендов — рынок без зачислений, `dv` — сырые цены + дивиденд."""
    kind = R9.kind_of(pt)
    return (bundle.mk, bundle.caches["raw"]) if not pt.dv else (bundle.market(kind), bundle.cache(kind))


def point_stats24(bundle, pt, wc):
    """Статистика точки: волатильность и веса (`cel_run12.point_stats`), заходы в отбор, оборот и `chg` (`cel_sel24.selection_stats24`, ключи `sel_*`, `turn`, `chg`), число бумаг на местах (`maxn`)."""
    mk, cache = market_of(bundle, pt)
    st = S24.selection_stats24(mk, pt, cache)
    return {**R12.point_stats(wc), **{(k if k in ("turn", "chg") else f"sel_{k}"): v for k, v in st.items()}, "maxn": S24.max_held24(mk, pt, cache)}


def run_krug24(bundle, kr, df_prev, log=print):
    """(таблица круга 24 в порядке номеров, {имя: статистика} новых точек)."""
    rows, stats, t0, n0 = [], {}, time.time(), len(df_prev)
    pts = G24.krug24()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = R13.wides13(bundle, pt)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "L", "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **R6.eval6(wc, wn, kr, pt.strat), "krug": 24, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        stats[pt.name] = point_stats24(bundle, pt, wc)
        if (i - n0) % 5 == 0:
            log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    return R9.add_kal9(add_k24(pd.DataFrame(rows), df_prev)[R6.COLS6], df_prev), stats


def split24(df):
    """(круги до 24, круг 24) — по столбцу `krug` строк реестра."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k < 24], df[k == 24]
