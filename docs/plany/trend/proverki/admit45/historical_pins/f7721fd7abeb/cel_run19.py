"""Т-009, Л48: счёт точек круга 19 — правила `cel_sel19` (P19) на рынке с дивидендами (`cel_run9.Bundle`: `dv` — сырые цены + дивиденд; основа без дивидендов — рынок без зачислений; вызов — `cel_run13.wides13`).
Показатели обоими исполнениями, `dd_port`, `wr_t`, `mera_t`, `K`, `K_t` по решётке (`cel_grid19`), столбцы календарной шкалы, статистика весов, годовая волатильность портфельного ряда и заходы бумаг в отбор
(`cel/vol_krug19.json`), реестр (дозапись; прежние строки не меняются). Статистика четырёх основ — из `cel/vol_krug18.json` (там же `maxn`)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid19 as G19  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run12 as R12  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_sel19 as S19  # noqa: E402

VOL19 = R.CEL / "vol_krug19.json"
VOL18 = R.CEL / "vol_krug18.json"


def add_k19(df19, df_prev):
    """K и K_t точек круга 19 по решётке (меры соседей — из таблицы круга или реестра); без соседей K = мера точки; допуск."""
    out = df19.copy()
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df_prev["name"], df_prev[key])), **dict(zip(df19["name"], df19[key]))}
        out[col] = [float(np.mean([m[n]] + [m[x] for x in G19.neighbours_names(n)])) for n in df19["name"]]
    out["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in out.itertuples()]
    return out


def point_stats19(bundle, pt, wc):
    """Статистика точки: волатильность и веса (`cel_run12.point_stats`), заходы бумаг в отбор (`cel_sel19.selection_runs19`) и наибольшее число бумаг на местах одновременно (`maxn`, `cel_sel19.max_held19`)."""
    kind = R9.kind_of(pt)
    mk, cache = (bundle.mk, bundle.caches["raw"]) if not pt.dv else (bundle.market(kind), bundle.cache(kind))
    return {**R12.point_stats(wc), **{f"sel_{k}": v for k, v in S19.selection_runs19(bundle.mk, pt).items()}, "maxn": S19.max_held19(mk, pt, cache)}


def run_krug19(bundle, kr, df_prev, log=print):
    """(таблица круга 19 в порядке номеров, {имя: статистика} новых точек и четырёх основ (из `vol_krug18.json`))."""
    rows, stats, t0, n0 = [], {}, time.time(), len(df_prev)
    pts = G19.krug19()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = R13.wides13(bundle, pt)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "L", "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **R6.eval6(wc, wn, kr, pt.strat), "krug": 19, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        stats[pt.name] = point_stats19(bundle, pt, wc)
        if (i - n0) % 10 == 0:
            log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    prev = json.loads(VOL18.read_text(encoding="utf-8"))
    stats.update({n: prev[n] for n in G19.BASES.values()})
    return R9.add_kal9(add_k19(pd.DataFrame(rows), df_prev)[R6.COLS6], df_prev), stats


def split19(df):
    """(круги до 19, круг 19) — по столбцу `krug` строк реестра."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k < 19], df[k == 19]
