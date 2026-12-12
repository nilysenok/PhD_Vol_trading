"""Т-009, Л47: счёт точек круга 18 — правила `cel_sel18` (P18) на рынке с дивидендами (`cel_run9.Bundle`: `dv` — сырые цены + дивиденд; основа без дивидендов — рынок без зачислений; вызов — `cel_run13.wides13`).
Показатели обоими исполнениями, `dd_port`, `wr_t`, `mera_t`, `K`, `K_t` по решётке (`cel_grid18`), столбцы календарной шкалы, статистика весов, годовая волатильность портфельного ряда и заходы бумаг в отбор
(`cel/vol_krug18.json`), реестр (дозапись; прежние строки не меняются). Справочные строки `MAu` — участники ансамблей (K = мера точки, без соседей)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid16 as G16  # noqa: E402
import cel_grid18 as G18  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run12 as R12  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_sel16 as S16  # noqa: E402
import cel_sel18 as S18  # noqa: E402

VOL18 = R.CEL / "vol_krug18.json"


def add_k18(df18, df_prev):
    """K и K_t точек круга 18 по решётке (меры соседей — из таблицы круга или реестра); без соседей K = мера точки; допуск."""
    out = df18.copy()
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df_prev["name"], df_prev[key])), **dict(zip(df18["name"], df18[key]))}
        out[col] = [float(np.mean([m[n]] + [m[x] for x in G18.neighbours_names(n)])) for n in df18["name"]]
    out["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in out.itertuples()]
    return out


def point_stats18(bundle, pt, wc):
    """Статистика точки: волатильность и веса (`cel_run12.point_stats`), заходы бумаг в отбор (`cel_sel16.selection_runs`; у точек `ks` — заходы в отбор по рангу, не в позицию) и наибольшее число бумаг,
    занимающих места одновременно на любом баре (`maxn`, `cel_sel18.max_held`; рынок и кэш точки — как при счёте её позиций)."""
    kind = R9.kind_of(pt)
    mk, cache = (bundle.mk, bundle.caches["raw"]) if not pt.dv else (bundle.market(kind), bundle.cache(kind))
    return {**R12.point_stats(wc), **{f"sel_{k}": v for k, v in S16.selection_runs(bundle.mk, pt).items()}, "maxn": S18.max_held(mk, pt, cache)}


def base_stats18(bundle, stats17):
    """Статистика четырёх основ (S4u, S4ux, S3f, S3x): строки `cel/vol_krug17.json` плюс `maxn` (число бумаг одновременно — для сравнения точек MC с основой)."""
    out = {}
    for n in G18.BASES.values():
        p = G18.to18(G16.base_point(n), bs=n)
        wc, _ = R13.wides13(bundle, p)
        out[n] = {**stats17[n], "maxn": point_stats18(bundle, p, wc)["maxn"]}
    return out


def run_krug18(bundle, kr, df_prev, log=print):
    """(таблица круга 18 в порядке номеров, {имя: статистика} новых точек, их основ без дивидендов и четырёх основ (`base_stats18`))."""
    rows, stats, t0, n0 = [], {}, time.time(), len(df_prev)
    pts = G18.krug18()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = R13.wides13(bundle, pt)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "L", "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **R6.eval6(wc, wn, kr, pt.strat), "krug": 18, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        stats[pt.name] = point_stats18(bundle, pt, wc)
        if (i - n0) % 10 == 0:
            log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    stats.update(base_stats18(bundle, json.loads((R.CEL / "vol_krug17.json").read_text(encoding="utf-8"))))
    return R9.add_kal9(add_k18(pd.DataFrame(rows), df_prev)[R6.COLS6], df_prev), stats


def split18(df):
    """(круги до 18, круг 18) — по столбцу `krug` строк реестра."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k < 18], df[k == 18]
