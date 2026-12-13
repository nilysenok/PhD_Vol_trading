"""Т-009, Л53: счёт точек круга 22 — правила `cel_sel22` (P22) на рынке с дивидендами (`cel_run9.Bundle`: `dv` — сырые цены + дивиденд; основа без дивидендов — рынок без зачислений; вызов — `cel_run13.wides13`).
Показатели обоими исполнениями, `dd_port`, `wr_t`, `mera_t`, `K`, `K_t` по решётке (`cel_grid22`), столбцы календарной шкалы, статистика весов, годовая волатильность портфельного ряда, заходы бумаг в отбор,
наибольшее число бумаг на местах, доля сессий с включённым запретом (bf, kr: `lim`), число выходов по времени и доля сделок основы, закрывшихся бы в прибыль (ts: `ts_exits`, `ts_win`) — `cel/vol_krug22.json`,
реестр (дозапись; прежние строки не меняются). Статистика двух основ — из `cel/vol_krug19.json`."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid22 as G22  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run12 as R12  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_sel21 as S21  # noqa: E402
import cel_sel22 as S22  # noqa: E402

VOL22 = R.CEL / "vol_krug22.json"
VOL19 = R.CEL / "vol_krug19.json"


def add_k22(df22, df_prev):
    """K и K_t точек круга 22 по решётке (меры соседей — из таблицы круга или реестра); без соседей K = мера точки; допуск."""
    out = df22.copy()
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df_prev["name"], df_prev[key])), **dict(zip(df22["name"], df22[key]))}
        out[col] = [float(np.mean([m[n]] + [m[x] for x in G22.neighbours_names(n)])) for n in df22["name"]]
    out["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in out.itertuples()]
    return out


def point_stats22(bundle, pt, wc):
    """Статистика точки: волатильность и веса (`cel_run12.point_stats`), заходы бумаг в отбор (`sel_*`), число бумаг на местах (`maxn`), доля сессий с запретом (`lim`; bf, kr), выходы по времени (`ts_exits`, `ts_win`; ts)."""
    kind = R9.kind_of(pt)
    mk, cache = (bundle.mk, bundle.caches["raw"]) if not pt.dv else (bundle.market(kind), bundle.cache(kind))
    out = {**R12.point_stats(wc), **{f"sel_{k}": v for k, v in S21.selection_runs21(bundle.mk, pt).items()}, "maxn": S22.max_held22(mk, pt, cache)}
    lim, ts = S21.limit_share(bundle.mk, pt), S22.time_stats(mk, pt, cache)
    out = out if lim is None else {**out, "lim": lim}
    return out if ts is None else {**out, "ts_exits": ts["exits"], "ts_win": ts["base_win"]}


def run_krug22(bundle, kr, df_prev, log=print):
    """(таблица круга 22 в порядке номеров, {имя: статистика} новых точек и двух основ (из `vol_krug19.json`))."""
    rows, stats, t0, n0 = [], {}, time.time(), len(df_prev)
    pts = G22.krug22()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = R13.wides13(bundle, pt)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "L", "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **R6.eval6(wc, wn, kr, pt.strat), "krug": 22, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        stats[pt.name] = point_stats22(bundle, pt, wc)
        if (i - n0) % 4 == 0:
            log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    prev = json.loads(VOL19.read_text(encoding="utf-8"))
    stats.update({n: prev[n] for n in G22.BASES22})
    return R9.add_kal9(add_k22(pd.DataFrame(rows), df_prev)[R6.COLS6], df_prev), stats


def split22(df):
    """(круги до 22, круг 22) — по столбцу `krug` строк реестра."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k < 22], df[k == 22]
