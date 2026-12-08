"""Т-009, Л60: счёт точек круга 28 — правила `cel_sel25` (P25) с ветками `cel_sel27` (P27) и `cel_sel28` (P28: `xmK`, `xc`) на рынке с дивидендами (`cel_run9.Bundle`; вызов — `cel_run13.wides13`). Показатели обоими
исполнениями, `dd_port`, `wr_t`, `mera_t`, `K`, `K_t` по решётке (`cel_grid28`; соседи — внутри круга), столбцы календарной шкалы, статистика весов, волатильность, заходы в отбор, число бумаг на местах,
оборот отбора — `cel/vol_krug28.json`, реестр (дозапись; прежние строки не меняются)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid28 as G28  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run25 as R25  # noqa: E402

VOL28 = R.CEL / "vol_krug28.json"


def add_k28(df28, df_prev):
    """K и K_t точек круга 28 по решётке (меры соседей — из таблицы круга или реестра); допуск."""
    out = df28.copy()
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df_prev["name"], df_prev[key])), **dict(zip(df28["name"], df28[key]))}
        out[col] = [float(np.mean([m[n]] + [m[x] for x in G28.neighbours_names(n)])) for n in df28["name"]]
    out["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in out.itertuples()]
    return out


def run_krug28(bundle, kr, df_prev, log=print):
    """(таблица круга 28 в порядке номеров, {имя: статистика} новых точек)."""
    rows, stats, t0, n0 = [], {}, time.time(), len(df_prev)
    pts = G28.krug28()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = R13.wides13(bundle, pt)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "L", "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **R6.eval6(wc, wn, kr, pt.strat), "krug": 28, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        stats[pt.name] = R25.point_stats25(bundle, pt, wc)
        log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    return R9.add_kal9(add_k28(pd.DataFrame(rows), df_prev)[R6.COLS6], df_prev), stats


def split28(df):
    """(круги до 28, круг 28) — по столбцу `krug` строк реестра."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k < 28], df[k == 28]
