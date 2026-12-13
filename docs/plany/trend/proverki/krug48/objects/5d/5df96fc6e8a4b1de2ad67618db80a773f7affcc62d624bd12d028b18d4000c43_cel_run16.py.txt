"""Т-009, Л44: счёт точек круга 16 — правила `cel_sel16` (P16: `hyK`, `qr`, `lqM`, `eo`, `mhH` поверх S4u, S4ux, S3f, S3x) на рынке с дивидендами (`cel_run9.Bundle`: `dv` — сырые цены + дивиденд; основа без
дивидендов — рынок без зачислений; вызов — `cel_run13.wides13`). Показатели обоими исполнениями, `dd_port`, `wr_t`, `mera_t`, `K`, `K_t` по решётке (`cel_grid16`), столбцы календарной шкалы, статистика весов,
годовая волатильность портфельного ряда и заходы бумаг в отбор (`cel/vol_krug16.json`), реестр (дозапись; прежние строки не меняются)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid13 as G13  # noqa: E402
import cel_grid16 as G16  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run12 as R12  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_sel16 as S16  # noqa: E402

VOL16 = R.CEL / "vol_krug16.json"


def add_k16(df16, df_prev):
    """K и K_t точек круга 16 по решётке (меры соседей — из таблицы круга или реестра); без соседей K = мера точки; допуск."""
    out = df16.copy()
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df_prev["name"], df_prev[key])), **dict(zip(df16["name"], df16[key]))}
        out[col] = [float(np.mean([m[n]] + [m[x] for x in G16.neighbours_names(n)])) for n in df16["name"]]
    out["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in out.itertuples()]
    return out


def old_nodes():
    """Основы круга 16 (S4u, S4ux, S3f, S3x): для них и их основ без дивидендов статистика (волатильность, веса, заходы в отбор) считается отдельно."""
    return set(G16.BASES.values())


def point_stats16(bundle, pt, wc):
    """Статистика точки: волатильность и веса (`cel_run12.point_stats`) и заходы бумаг в отбор (`cel_sel16.selection_runs`; отбор — по барам рынка основы, одинаков с `dv`)."""
    return {**R12.point_stats(wc), **{f"sel_{k}": v for k, v in S16.selection_runs(bundle.mk, pt).items()}}


def run_krug16(bundle, kr, df_prev, log=print):
    """(таблица круга 16 в порядке номеров, {имя: статистика} новых точек, их основ, S4u, S4ux, S3f, S3x и их основ)."""
    rows, stats, t0, n0 = [], {}, time.time(), len(df_prev)
    pts = G16.krug16()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = R13.wides13(bundle, pt)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "L", "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **R6.eval6(wc, wn, kr, pt.strat), "krug": 16, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        stats[pt.name] = point_stats16(bundle, pt, wc)
        if (i - n0) % 10 == 0:
            log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    allp = G16.all_by_name16()
    for n in sorted(old_nodes()):
        p0 = G16.base_point(n)
        for x, px in ((n, p0), (p0.base, G13.to_base13(p0))):
            if x not in stats:
                stats[x] = point_stats16(bundle, px, R13.wides13(bundle, allp[x])[0])
    return R9.add_kal9(add_k16(pd.DataFrame(rows), df_prev)[R6.COLS6], df_prev), stats


def split16(df):
    """(круги до 16, круг 16) — по столбцу `krug` строк реестра."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k < 16], df[k == 16]
