"""Т-009, Л58: счёт точек круга 26 — правила `cel_sel25` (P25) со счётом ранга `cel_sel26` (P26) на рынке с дивидендами (`cel_run9.Bundle`; вызов — `cel_run13.wides13`). Показатели обоими исполнениями, `dd_port`, `wr_t`,
`mera_t`, `K`, `K_t` по решётке (`cel_grid26`; соседи вне круга — точки реестра), столбцы календарной шкалы, статистика весов, волатильность, заходы в отбор, число бумаг на местах, оборот отбора и (у VB, VC) доля
месяцев, в которых тройка совпадает с тройкой S4c (`tm_c`) — `cel/vol_krug26.json`, реестр (дозапись; прежние строки не меняются)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid25 as G25  # noqa: E402
import cel_grid26 as G26  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run24 as R24  # noqa: E402
import cel_run25 as R25  # noqa: E402
import cel_sel26 as S26  # noqa: E402

VOL26 = R.CEL / "vol_krug26.json"


def add_k26(df26, df_prev):
    """K и K_t точек круга 26 по решётке (меры соседей — из таблицы круга или реестра); допуск."""
    out = df26.copy()
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df_prev["name"], df_prev[key])), **dict(zip(df26["name"], df26[key]))}
        out[col] = [float(np.mean([m[n]] + [m[x] for x in G26.neighbours_names(n)])) for n in df26["name"]]
    out["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in out.itertuples()]
    return out


def point_stats26(bundle, pt, wc):
    """Статистика точки круга 25 (`cel_run25.point_stats25`) и у VB, VC — `tm_c`: доля месяцев с тройкой S4c."""
    st = R25.point_stats25(bundle, pt, wc)
    if pt.fam in ("VB", "VC"):
        mk, _ = R24.market_of(bundle, pt)
        st["tm_c"] = S26.triple_match_c(mk, pt, G25.all_by_name25()[G26.S4C])["full"]
    return st


def run_krug26(bundle, kr, df_prev, log=print):
    """(таблица круга 26 в порядке номеров, {имя: статистика} новых точек)."""
    rows, stats, t0, n0 = [], {}, time.time(), len(df_prev)
    pts = G26.krug26()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = R13.wides13(bundle, pt)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "L", "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **R6.eval6(wc, wn, kr, pt.strat), "krug": 26, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        stats[pt.name] = point_stats26(bundle, pt, wc)
        log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    return R9.add_kal9(add_k26(pd.DataFrame(rows), df_prev)[R6.COLS6], df_prev), stats


def split26(df):
    """(круги до 26, круг 26) — по столбцу `krug` строк реестра."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k < 26], df[k == 26]
