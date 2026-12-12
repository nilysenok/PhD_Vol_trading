"""Т-009, Л64: счёт точек круга 32 — правила `cel_sel25` (P25) на рынке с дивидендами (`cel_run9.Bundle`; вызов — `cel_run13.wides13`); состояния точек `hDN50.M` — `cel_sel32.states32`, ранг точек `xwK` —
`cel_sel32.scores32` (ветки в `cel_sel22.states22` и `cel_sel25.scores25`). Показатели обоими исполнениями, `dd_port`, `wr_t`, `mera_t`, `K`, `K_t` по решётке (`cel_grid32`; соседи — внутри круга, у B2C — и S4x),
столбцы календарной шкалы, статистика весов, волатильность, заходы в отбор, число бумаг на местах, оборот отбора, доля пересмотров с совпадающим составом мест с S4w (`compose`) и с S4x (`compose_x`), доля пересмотров
с пустыми местами (`empty`), у `xwK` — число пересмотров, доля с исключением и число исключений по бумагам (`xw`) — `cel/vol_krug32.json`; реестр (дозапись; прежние строки не меняются)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid32 as G32  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run24 as R24  # noqa: E402
import cel_run30 as R30  # noqa: E402
import cel_sel29 as S29  # noqa: E402
import cel_sel32 as S32  # noqa: E402

VOL32 = R.CEL / "vol_krug32.json"


def add_k32(df32, df_prev):
    """K и K_t точек круга 32 по решётке (меры соседей — из таблицы круга или реестра); допуск."""
    out = df32.copy()
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df_prev["name"], df_prev[key])), **dict(zip(df32["name"], df32[key]))}
        out[col] = [float(np.mean([m[n]] + [m[x] for x in G32.neighbours_names(n)])) for n in df32["name"]]
    out["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in out.itertuples()]
    return out


def point_stats32(bundle, pt, wc):
    """Статистика точки: как круга 30 (веса, волатильность, заходы в отбор, оборот, `maxn`, `compose` к S4w, `empty`), `compose_x` — доля пересмотров с составом мест как у S4x; у `xwK` — `xw` (исключения)."""
    mk, _ = R24.market_of(bundle, pt)
    st = {**R30.point_stats30(bundle, pt, wc), "compose_x": S29.compose_share(mk, pt, G32.all_by_name32()[G32.S4X])}
    return {**st, "xw": S32.exclusion_stats(mk, pt)} if pt.xw else st


def run_krug32(bundle, kr, df_prev, log=print):
    """(таблица круга 32 в порядке номеров, {имя: статистика} новых точек)."""
    rows, stats, t0, n0 = [], {}, time.time(), len(df_prev)
    pts = G32.krug32()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = R13.wides13(bundle, pt)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "L", "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **R6.eval6(wc, wn, kr, pt.strat), "krug": 32, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        stats[pt.name] = point_stats32(bundle, pt, wc)
        log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    return R9.add_kal9(add_k32(pd.DataFrame(rows), df_prev)[R6.COLS6], df_prev), stats


def split32(df):
    """(круги до 32, круг 32) — по столбцу `krug` строк реестра."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k < 32], df[k == 32]
