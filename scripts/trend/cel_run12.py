"""Т-008, Л38: счёт точек круга 12 — правила `cel_sel12` (P12) на рынке с дивидендами (`cel_run9.Bundle`: `dv` — сырые цены + дивиденд; `exd` — скорректированный ряд + маски отсечки; основа без дивидендов —
рынок без зачислений), точки FD — круга 11 (`cel_run11.wides11`). Показатели обоими исполнениями, `dd_port`, `wr_t`, `mera_t`, `K`, `K_t` по решётке (`cel_grid12`), столбцы календарной шкалы, статистика весов
и годовая волатильность портфельного ряда (`cel/vol_krug12.json`), реестр (дозапись; прежние строки не меняются)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid12 as G12  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_run7 as R7  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run11 as R11  # noqa: E402
import cel_sel12 as S12  # noqa: E402

VOL12 = R.CEL / "vol_krug12.json"


def wides_on(mk, pt, cache):
    """Пара Wide (close, next) точки P12 на рынке mk (кэш состояний базы — cache)."""
    pos = S12.positions12(mk, pt, cache)
    ser = {t: M.bar_series(mk.bars[pt.tf][t], s) for t, s in pos.items()}
    wc, wn = M.to_wide(mk, pt.tf, ser, "close"), M.to_wide(mk, pt.tf, ser, "next")
    wc.scale = wn.scale = S12.scale_of(pt)
    return wc, wn


def wides12(bundle, pt, gchoice=None, cache=None):
    """Пара Wide точки любого круга: P12 — здесь (рынок по правилу: основа без дивидендов — `bundle.mk`, `dv` — сырые цены, `exd` — скорректированный ряд); остальные — `cel_run11.wides11`."""
    if not isinstance(pt, G12.P12):
        return R11.wides11(bundle, pt, gchoice, cache)
    if not pt.dv:
        return wides_on(bundle.mk, pt, bundle.caches["raw"])
    kind = R9.kind_of(pt)
    return wides_on(bundle.market(kind), pt, bundle.cache(kind))


def weight_stats(wc, win=R.WIN["full"]):
    """Веса портфеля по Wide (вес бумаги = |позиция| / 17, позиция дня — среднее по барам): средняя сумма весов в дни с позицией (доля) и наибольший вес одной бумаги за день (доля)."""
    rows = M.rows_of(wc, *win)
    tot = np.abs(wc.P[rows]).sum(axis=1) / M.NT
    inv = tot > 0
    return {"wsum": float(tot[inv].mean()) if inv.any() else 0.0, "wmax": float(np.abs(wc.P[rows]).max() / M.NT) if len(tot) else 0.0}


def point_stats(wc):
    """Годовая волатильность портфельного ряда (%), средняя сумма весов в дни с позицией и наибольший вес одной бумаги (доли)."""
    return {"vol": R7.port_vol(wc), **weight_stats(wc)}


def add_k12(df12, df_prev):
    """K и K_t точек круга 12 по решётке (меры соседей — из таблицы круга или реестра); без соседей K = мера точки; допуск."""
    out = df12.copy()
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df_prev["name"], df_prev[key])), **dict(zip(df12["name"], df12[key]))}
        out[col] = [float(np.mean([m[n]] + [m[x] for x in G12.neighbours_names(n)])) for n in df12["name"]]
    out["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in out.itertuples()]
    return out


def run_krug12(bundle, kr, df_prev, log=print):
    """(таблица круга 12 в порядке номеров, {имя: статистика} новых точек и основы сравнения REF12)."""
    rows, stats, t0, n0 = [], {}, time.time(), len(df_prev)
    pts = G12.krug12()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = wides12(bundle, pt)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "L", "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **R6.eval6(wc, wn, kr, pt.strat), "krug": 12, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        stats[pt.name] = point_stats(wc)
        if (i - n0) % 10 == 0:
            log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    allp = G12.all_by_name12()
    old = {n for f in G12.FAMILY_RU12 for n in G12.family_nodes(f)} | {G12.REF12}               # узлы, уже бывшие в реестре кругов 1–11, и точка сравнения: статистика для таблиц
    for n in sorted(old - set(stats)):
        for x in (n, allp[n].base):
            if x not in stats:
                stats[x] = point_stats(wides12(bundle, allp[x])[0])
    return R9.add_kal9(add_k12(pd.DataFrame(rows), df_prev)[R6.COLS6], df_prev), stats


def split12(df):
    """(круги до 12, круг 12) — по столбцу `krug` строк реестра."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k < 12], df[k == 12]
