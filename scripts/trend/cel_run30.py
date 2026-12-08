"""Т-009, Л62: счёт точек круга 30 — правила `cel_sel25` (P25) с условием `maW` (`cel_sel30`) на рынке с дивидендами (`cel_run9.Bundle`; вызов — `cel_run13.wides13`); основы сигнала ZA — состояния основы
(`cel_sel22.states22`, у `aDN` — `cel_sel23.and_states`). Показатели обоими исполнениями, `dd_port`, `wr_t`, `mera_t`, `K`, `K_t` по решётке (`cel_grid30`; соседи — внутри круга), столбцы календарной шкалы,
статистика весов, волатильность, заходы в отбор, число бумаг на местах, оборот отбора, доля пересмотров с совпадающим составом мест с S4w (`compose`), доля пересмотров с пустыми местами (`empty`) — `cel/vol_krug30.json`,
реестр (дозапись; прежние строки не меняются)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid30 as G30  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run24 as R24  # noqa: E402
import cel_run25 as R25  # noqa: E402
import cel_sel27 as S27  # noqa: E402
import cel_sel29 as S29  # noqa: E402

VOL30 = R.CEL / "vol_krug30.json"


def add_k30(df30, df_prev):
    """K и K_t точек круга 30 по решётке (меры соседей — из таблицы круга или реестра); допуск."""
    out = df30.copy()
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df_prev["name"], df_prev[key])), **dict(zip(df30["name"], df30[key]))}
        out[col] = [float(np.mean([m[n]] + [m[x] for x in G30.neighbours_names(n)])) for n in df30["name"]]
    out["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in out.itertuples()]
    return out


def point_stats30(bundle, pt, wc):
    """Статистика точки: как круга 25 (веса, волатильность, заходы в отбор, оборот, `maxn`), доля пересмотров с составом мест, как у S4w (`compose`), и доля пересмотров с пустыми местами (`empty`)."""
    mk, cache = R24.market_of(bundle, pt)
    ref = G30.all_by_name30()[G30.S4W]
    return {**R25.point_stats25(bundle, pt, wc), "compose": S29.compose_share(mk, pt, ref), "empty": S27.empty_share(mk, pt, cache)}


def run_krug30(bundle, kr, df_prev, log=print):
    """(таблица круга 30 в порядке номеров, {имя: статистика} новых точек)."""
    rows, stats, t0, n0 = [], {}, time.time(), len(df_prev)
    pts = G30.krug30()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = R13.wides13(bundle, pt)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "L", "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **R6.eval6(wc, wn, kr, pt.strat), "krug": 30, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        stats[pt.name] = point_stats30(bundle, pt, wc)
        log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    return R9.add_kal9(add_k30(pd.DataFrame(rows), df_prev)[R6.COLS6], df_prev), stats


def split30(df):
    """(круги до 30, круг 30) — по столбцу `krug` строк реестра."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k < 30], df[k == 30]
