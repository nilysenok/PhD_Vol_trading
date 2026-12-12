"""Т-009, Л45: счёт точек круга 17 — правила `cel_sel16` (P16) с `tpG` (`cel_sel17`) и весами `wS50` (`cel_sel12.hold_weight`) на рынке с дивидендами (`cel_run9.Bundle`: `dv` — сырые цены + дивиденд; основа без
дивидендов — рынок без зачислений; вызов — `cel_run13.wides13`). Показатели обоими исполнениями, `dd_port`, `wr_t`, `mera_t`, `K`, `K_t` по решётке (`cel_grid17`), столбцы календарной шкалы, статистика весов,
годовая волатильность портфельного ряда, заходы бумаг в отбор и (у точек `tpG`) дни выходов по цели (`cel/vol_krug17.json`), реестр (дозапись; прежние строки не меняются)."""
from __future__ import annotations

import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid13 as G13  # noqa: E402
import cel_grid17 as G17  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run12 as R12  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_sel16 as S16  # noqa: E402
import cel_sel17 as S17  # noqa: E402

VOL17 = R.CEL / "vol_krug17.json"


def add_k17(df17, df_prev):
    """K и K_t точек круга 17 по решётке (меры соседей — из таблицы круга или реестра); без соседей K = мера точки; допуск."""
    out = df17.copy()
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df_prev["name"], df_prev[key])), **dict(zip(df17["name"], df17[key]))}
        out[col] = [float(np.mean([m[n]] + [m[x] for x in G17.neighbours_names(n)])) for n in df17["name"]]
    out["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in out.itertuples()]
    return out


def tp_days(bundle, pt, win=R.WIN["full"]):
    """{бумага: [дни (ISO), в которые позиция закрыта по цели `tpG`]} за окно оценки: бары выхода — `cel_sel17.tp_exit_flags` по состоянию точки до этого правила (`tp = 0`) на рынке точки; дни без повтора."""
    kind = R9.kind_of(pt)
    mk, cache = (bundle.mk, bundle.caches["raw"]) if not pt.dv else (bundle.market(kind), bundle.cache(kind))
    lo, hi = (np.datetime64(pd.Timestamp(x).date()) for x in win)
    out = {}
    for t, (s, _) in S16.bar_states16(mk, replace(pt, tp=0.0), cache).items():
        b = mk.bars[pt.tf][t]
        days = np.unique(b.day[S17.tp_exit_flags(b.c, s, pt.tp)].astype("datetime64[D]"))
        out[t] = [str(x) for x in days[(days >= lo) & (days <= hi)]]
    return out


def point_stats17(bundle, pt, wc):
    """Статистика точки: волатильность и веса (`cel_run12.point_stats`), заходы бумаг в отбор (`cel_sel16.selection_runs`); у точек с целью прибыли — дни выходов по цели (`tp_days`)."""
    st = {**R12.point_stats(wc), **{f"sel_{k}": v for k, v in S16.selection_runs(bundle.mk, pt).items()}}
    return {**st, "tp_days": tp_days(bundle, pt)} if getattr(pt, "tp", 0.0) else st


def old_nodes():
    """Основы круга 16–17 (S4u, S4ux, S3f, S3x): для них и их основ без дивидендов статистика считается отдельно."""
    return set(G17.BASES.values())


def run_krug17(bundle, kr, df_prev, log=print):
    """(таблица круга 17 в порядке номеров, {имя: статистика} новых точек, их основ, S4u, S4ux, S3f, S3x и их основ без дивидендов; статистика узлов из прежних кругов — в `cel/vol_krug15.json`)."""
    rows, stats, t0, n0 = [], {}, time.time(), len(df_prev)
    pts = G17.krug17()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = R13.wides13(bundle, pt)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "L", "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **R6.eval6(wc, wn, kr, pt.strat), "krug": 17, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        stats[pt.name] = point_stats17(bundle, pt, wc)
        if (i - n0) % 10 == 0:
            log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    allp = G17.all_by_name17()
    for n in sorted(old_nodes()):
        p0 = G17.G16.base_point(n)
        for x, px in ((n, p0), (p0.base, G13.to_base13(p0))):
            if x not in stats:
                stats[x] = point_stats17(bundle, px, R13.wides13(bundle, allp[x])[0])
    return R9.add_kal9(add_k17(pd.DataFrame(rows), df_prev)[R6.COLS6], df_prev), stats


def split17(df):
    """(круги до 17, круг 17) — по столбцу `krug` строк реестра."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k < 17], df[k == 17]
