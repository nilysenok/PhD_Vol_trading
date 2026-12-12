"""Т-009, Л65: счёт точек круга 33 — правила `cel_sel25` (P25) на рынке с дивидендами (`cel_run9.Bundle`; вызов — `cel_run13.wides13`); состояния точек `ec` / `agK` — `cel_sel33.states33` (ветка в `cel_sel22.states22`).
Показатели обоими исполнениями, `dd_port`, `wr_t`, `mera_t`, `K`, `K_t` по решётке (`cel_grid33`; соседи — внутри семейства), столбцы календарной шкалы, статистика весов, волатильность, заходы в отбор, число бумаг
на местах, оборот отбора, доля пересмотров с совпадающим составом мест с S4w (`compose`) и с S4x (`compose_x`), доля пересмотров с пустыми местами (`empty`) — `cel/vol_krug33.json` (статистика точки — как в круге 32,
`cel_run32.point_stats32`); реестр (дозапись; прежние строки не меняются)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid33 as G33  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run32 as R32  # noqa: E402

VOL33 = R.CEL / "vol_krug33.json"
point_stats33 = R32.point_stats32                                              # статистика точки не зависит от правила (у точек без `xw` — без исключений)


def add_k33(df33, df_prev):
    """K и K_t точек круга 33 по решётке (меры соседей — из таблицы круга или реестра); допуск."""
    out = df33.copy()
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df_prev["name"], df_prev[key])), **dict(zip(df33["name"], df33[key]))}
        out[col] = [float(np.mean([m[n]] + [m[x] for x in G33.neighbours_names(n)])) for n in df33["name"]]
    out["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in out.itertuples()]
    return out


def run_krug33(bundle, kr, df_prev, log=print):
    """(таблица круга 33 в порядке номеров, {имя: статистика} новых точек)."""
    rows, stats, t0, n0 = [], {}, time.time(), len(df_prev)
    pts = G33.krug33()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = R13.wides13(bundle, pt)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "L", "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **R6.eval6(wc, wn, kr, pt.strat), "krug": 33, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        stats[pt.name] = point_stats33(bundle, pt, wc)
        log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    return R9.add_kal9(add_k33(pd.DataFrame(rows), df_prev)[R6.COLS6], df_prev), stats


def split33(df):
    """(круги до 33, круг 33) — по столбцу `krug` строк реестра."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k < 33], df[k == 33]
