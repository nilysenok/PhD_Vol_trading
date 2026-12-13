"""Т-009, Л42: счёт точек круга 14 — правила `cel_sel14` (P14, S4) и `cel_sel13` (S3, HG) на рынке с дивидендами (`cel_run9.Bundle`: `dv` — сырые цены + дивиденд; основа без дивидендов — рынок без зачислений;
вызов — `cel_run13.wides13`). Показатели обоими исполнениями, `dd_port`, `wr_t`, `mera_t`, `K`, `K_t` по решётке (`cel_grid14`), столбцы календарной шкалы, статистика весов и годовая волатильность портфельного
ряда (`cel/vol_krug14.json`), число входов, отменённых паузой, по годам (`cel/pauzy_krug14.json`), реестр (дозапись; прежние строки не меняются)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid14 as G14  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run12 as R12  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_sel14 as S14  # noqa: E402

VOL14, PAUSE14 = R.CEL / "vol_krug14.json", R.CEL / "pauzy_krug14.json"
YEARS = range(2015, 2022)


def add_k14(df14, df_prev):
    """K и K_t точек круга 14 по решётке (меры соседей — из таблицы круга или реестра); без соседей K = мера точки; допуск."""
    out = df14.copy()
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df_prev["name"], df_prev[key])), **dict(zip(df14["name"], df14[key]))}
        out[col] = [float(np.mean([m[n]] + [m[x] for x in G14.neighbours_names(n)])) for n in df14["name"]]
    out["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in out.itertuples()]
    return out


def old_nodes():
    """Узлы семейств, уже бывшие в реестре кругов 1–13, и точки сравнения: для них статистика (волатильность, веса) считается отдельно."""
    return {n for f in G14.FAMILY_RU14 for n in G14.family_nodes(f)} | {G14.S4B, G14.S4C, G14.S3_FIXED}


def run_krug14(bundle, kr, df_prev, log=print):
    """(таблица круга 14 в порядке номеров, {имя: статистика} новых точек, их основ, узлов из прежних кругов, S3f и точек сравнения)."""
    rows, stats, t0, n0 = [], {}, time.time(), len(df_prev)
    pts = G14.krug14()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = R13.wides13(bundle, pt)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "L", "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **R6.eval6(wc, wn, kr, pt.strat), "krug": 14, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        stats[pt.name] = R12.point_stats(wc)
        if (i - n0) % 10 == 0:
            log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    allp = G14.all_by_name14()
    for n in sorted(old_nodes() - set(stats)):
        for x in (n, allp[n].base):
            if x not in stats:
                stats[x] = R12.point_stats(R13.wides13(bundle, allp[x])[0])
    return R9.add_kal9(add_k14(pd.DataFrame(rows), df_prev)[R6.COLS6], df_prev), stats


def pause_counts(bundle):
    """{имя точки HB: {год: число входов, отменённых паузой, по 17 бумагам}} за 2015–2021 (состояние полосы до фильтра, рынок `dv`)."""
    mk, cache, allp, out = bundle.market("dv"), bundle.cache("dv"), G14.all_by_name14(), {}
    for n in G14.family_nodes("HB"):
        cnt = dict.fromkeys(map(str, YEARS), 0)
        for day, blocked in S14.pause_blocked(mk, allp[n], cache).values():
            yr = day[blocked].astype("datetime64[Y]").astype(int) + 1970
            for y in YEARS:
                cnt[str(y)] += int((yr == y).sum())
        out[n] = cnt
    return out


def split14(df):
    """(круги до 14, круг 14) — по столбцу `krug` строк реестра."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k < 14], df[k == 14]
