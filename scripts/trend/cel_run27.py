"""Т-009, Л59: счёт точек круга 27 — правила `cel_sel25` (P25) с ветками `cel_sel27` (P27: `nP`, `p67` / `p33`) на рынке с дивидендами (`cel_run9.Bundle`; вызов — `cel_run13.wides13`). Показатели обоими исполнениями,
`dd_port`, `wr_t`, `mera_t`, `K`, `K_t` по решётке (`cel_grid27`; соседи вне круга — точки реестра), столбцы календарной шкалы, статистика весов, волатильность, заходы в отбор, число бумаг на местах, оборот отбора,
доля пересмотров с пустыми местами (`empty`; у основы S4w — под ключом `_S4w`) — `cel/vol_krug27.json`, реестр (дозапись; прежние строки не меняются)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid27 as G27  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run24 as R24  # noqa: E402
import cel_run25 as R25  # noqa: E402
import cel_sel27 as S27  # noqa: E402

VOL27 = R.CEL / "vol_krug27.json"


def add_k27(df27, df_prev):
    """K и K_t точек круга 27 по решётке (меры соседей — из таблицы круга или реестра); допуск."""
    out = df27.copy()
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df_prev["name"], df_prev[key])), **dict(zip(df27["name"], df27[key]))}
        out[col] = [float(np.mean([m[n]] + [m[x] for x in G27.neighbours_names(n)])) for n in df27["name"]]
    out["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in out.itertuples()]
    return out


def point_stats27(bundle, pt, wc):
    """Статистика точки круга 25 (`cel_run25.point_stats25`) и доля пересмотров с пустыми местами `empty` (`cel_sel27.empty_share`)."""
    mk, cache = R24.market_of(bundle, pt)
    return {**R25.point_stats25(bundle, pt, wc), "empty": S27.empty_share(mk, pt, cache)}


def run_krug27(bundle, kr, df_prev, log=print):
    """(таблица круга 27 в порядке номеров, {имя: статистика} новых точек; под ключом `_S4w` — `empty` основы)."""
    rows, stats, t0, n0 = [], {}, time.time(), len(df_prev)
    pts = G27.krug27()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = R13.wides13(bundle, pt)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "L", "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **R6.eval6(wc, wn, kr, pt.strat), "krug": 27, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        stats[pt.name] = point_stats27(bundle, pt, wc)
        log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    ref = G27.all_by_name27()[G27.S4W]
    mk, cache = R24.market_of(bundle, ref)
    stats["_S4w"] = {"empty": S27.empty_share(mk, ref, cache)}
    return R9.add_kal9(add_k27(pd.DataFrame(rows), df_prev)[R6.COLS6], df_prev), stats


def split27(df):
    """(круги до 27, круг 27) — по столбцу `krug` строк реестра."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k < 27], df[k == 27]
