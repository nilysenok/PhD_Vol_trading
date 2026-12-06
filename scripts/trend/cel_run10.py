"""Т-005, Л32: счёт точек круга 10 — дивидендное правило `dv` | `exd` на любой точке-основе кругов 4–8 (`cel_grid10`). Состояние основы считается на рынке круга 9 (`cel_run9.Bundle`: сырые цены + дивиденд для `dv`;
прямо скорректированный ряд + маски отсечки для `exd`) тем же движком, что у самой основы (`cel_run8.wides8`) — правила не копируются. Основы без дивидендов, которых нет в реестре, считаются как точки кругов 4–8.
Показатели обоими исполнениями, `dd_port`, `wr_t`, `mera_t`, `K`, `K_t` по решётке семейства (меры узлов кругов 1–9 — из реестра как есть), столбцы календарной шкалы, реестр (только дозапись)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid10 as G10  # noqa: E402
import cel_grid9 as G9  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_run8 as R8  # noqa: E402
import cel_run9 as R9  # noqa: E402

COLS10 = R9.COLS9
N_BEFORE = 1154                                    # строки реестра кругов 1–9 (не меняются)


def is_div10(pt):
    """Точка круга 10 с дивидендным правилом (не основа без дивидендов)."""
    return isinstance(pt, G9.P9) and pt.fam in G10.FAMILY_RU10


def src_of(pt):
    """Основа точки круга 10 (точка кругов 4–8 или основа без дивидендов круга 10)."""
    return G10.all_by_name10()[pt.src]


def wides10(bundle, pt, gchoice=None, cache=None):
    """Пара Wide (close, next) точки любого круга: круг 10 — состояние основы `src` на рынке правила (`dv`, `exd`); остальные — `cel_run9.wides9`."""
    if not is_div10(pt):
        return R9.wides9(bundle, pt, gchoice, cache)
    kind = R9.kind_of(pt)
    return R8.wides8(bundle.market(kind), src_of(pt), None, bundle.cache(kind))


def sides_of(pt):
    return "LS" if getattr(pt, "shorts", False) else "L"


def add_k10(df10, df_prev):
    """K (по mera) и K_t (по mera_t) и допуск точек круга 10: соседи — по решётке семейства (меры узлов кругов 1–9 — из реестра как есть); без соседей K = мера точки."""
    out = df10.copy()
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df_prev["name"], df_prev[key])), **dict(zip(df10["name"], df10[key]))}
        out[col] = [float(np.mean([m[n]] + [m[x] for x in G10.neighbours_names(n)])) for n in df10["name"]]
    out["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in out.itertuples()]
    return out


def run_krug10(bundle, kr, df_prev, log=print):
    """Точки круга 10 на разработке: таблица в порядке номеров (номера — после последней строки реестра) со столбцами календарной шкалы."""
    rows, t0, n0, cache = [], time.time(), len(df_prev), {}
    pts = G10.krug10()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = wides10(bundle, pt, None, cache)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": sides_of(pt), "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **R6.eval6(wc, wn, kr, pt.strat), "krug": 10, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        if (i - n0) % 10 == 0:
            log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    return R9.add_kal9(add_k10(pd.DataFrame(rows), df_prev)[R6.COLS6], df_prev)


def split10(df):
    """(круги 1–9, круг 10)."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k <= 9], df[k == 10]
