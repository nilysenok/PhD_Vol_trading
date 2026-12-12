"""Т-009, Л43: счёт точек круга 15 — правила `cel_sel15` (P15: S4 и S3 с `xd`, `puW`, `pQ`) и `cel_sel13` (S3 с каналом выхода M 75 / 100) на рынке с дивидендами (`cel_run9.Bundle`: `dv` — сырые цены +
дивиденд; основа без дивидендов — рынок без зачислений; вызов — `cel_run13.wides13`). Показатели обоими исполнениями, `dd_port`, `wr_t`, `mera_t`, `K`, `K_t` по решётке (`cel_grid15`), столбцы календарной
шкалы, статистика весов и годовая волатильность портфельного ряда (`cel/vol_krug15.json`), реестр (дозапись; прежние строки не меняются)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid15 as G15  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run12 as R12  # noqa: E402
import cel_run13 as R13  # noqa: E402

VOL15 = R.CEL / "vol_krug15.json"


def add_k15(df15, df_prev):
    """K и K_t точек круга 15 по решётке (меры соседей — из таблицы круга или реестра); без соседей K = мера точки; допуск."""
    out = df15.copy()
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df_prev["name"], df_prev[key])), **dict(zip(df15["name"], df15[key]))}
        out[col] = [float(np.mean([m[n]] + [m[x] for x in G15.neighbours_names(n)])) for n in df15["name"]]
    out["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in out.itertuples()]
    return out


def old_nodes():
    """Узлы семейств, уже бывшие в реестре кругов 1–14, и точки сравнения (S3f, S4u): для них статистика (волатильность, веса) считается отдельно."""
    return {n for f in G15.FAMILY_RU15 for n in G15.family_nodes(f)} | {G15.S4U, G15.S3_FIXED}


def run_krug15(bundle, kr, df_prev, log=print):
    """(таблица круга 15 в порядке номеров, {имя: статистика} новых точек, их основ, узлов из прежних кругов, S3f и S4u)."""
    rows, stats, t0, n0 = [], {}, time.time(), len(df_prev)
    pts = G15.krug15()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = R13.wides13(bundle, pt)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "L", "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **R6.eval6(wc, wn, kr, pt.strat), "krug": 15, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        stats[pt.name] = R12.point_stats(wc)
        if (i - n0) % 10 == 0:
            log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    allp = G15.all_by_name15()
    for n in sorted(old_nodes() - set(stats)):
        for x in (n, allp[n].base):
            if x not in stats:
                stats[x] = R12.point_stats(R13.wides13(bundle, allp[x])[0])
    return R9.add_kal9(add_k15(pd.DataFrame(rows), df_prev)[R6.COLS6], df_prev), stats


def split15(df):
    """(круги до 15, круг 15) — по столбцу `krug` строк реестра."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k < 15], df[k == 15]
