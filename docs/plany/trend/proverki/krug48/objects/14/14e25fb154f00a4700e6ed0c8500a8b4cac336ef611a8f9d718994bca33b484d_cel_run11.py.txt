"""Т-007, Л34: счёт точек круга 11 — правила `cel_sel11` на рынке с дивидендами (`cel_run9.Bundle`: `dv` — сырые цены + дивиденд; `exd` — скорректированный ряд + маски отсечки; основа без дивидендов — рынок
без зачислений), показатели обоими исполнениями, `dd_port`, `wr_t`, `mera_t`, `K`, `K_t` по решётке (`cel_grid11`), столбцы календарной шкалы, годовая волатильность портфеля (`cel/vol_krug11.json`), реестр (дозапись).
Точки кругов 1–10 и точки EB с равными весами (общий способ круга 10) — `cel_run10.wides10`."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid11 as G11  # noqa: E402
import cel_grid4 as G4  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_run7 as R7  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run10 as R10  # noqa: E402
import cel_sel11 as S11  # noqa: E402

N_BEFORE = 1281                                    # строки реестра кругов 1–10 (не меняются)
VOL11 = R.CEL / "vol_krug11.json"


def wides_on(mk, pt, cache):
    """Пара Wide (close, next) точки P11 на рынке mk (кэш состояний — cache)."""
    pos = S11.positions11(mk, pt, cache)
    ser = {t: M.bar_series(mk.bars[pt.tf][t], s) for t, s in pos.items()}
    wc, wn = M.to_wide(mk, pt.tf, ser, "close"), M.to_wide(mk, pt.tf, ser, "next")
    wc.scale = wn.scale = S11.scale_of(pt)
    return wc, wn


def wides11(bundle, pt, gchoice=None, cache=None):
    """Пара Wide точки любого круга: P11 — здесь (рынок по правилу: основа без дивидендов — `bundle.mk`, `dv` — сырые цены, `exd` — скорректированный ряд); остальные — `cel_run10.wides10`."""
    if not isinstance(pt, G11.P11):
        return R10.wides10(bundle, pt, gchoice, cache)
    if not pt.dv:
        return wides_on(bundle.mk, pt, bundle.caches["raw"])
    kind = R9.kind_of(pt)
    return wides_on(bundle.market(kind), pt, bundle.cache(kind))


def ref_name(pt):
    """Основа для сравнения волатильности: та же нижняя полоса, то же число бумаг, равные веса, с `dv` (без нового правила)."""
    n = pt.o("top")
    return G4.stem(pt.strat, pt.tf, pt.a, pt.b, "f0") + (f"+lm63top{n}wNu" if n else "") + "+dv"


def add_k11(df11, df_prev):
    """K и K_t точек круга 11 по решётке (меры соседей — из таблицы круга или реестра); без соседей K = мера точки."""
    out = df11.copy()
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df_prev["name"], df_prev[key])), **dict(zip(df11["name"], df11[key]))}
        out[col] = [float(np.mean([m[n]] + [m[x] for x in G11.neighbours_names(n)])) for n in df11["name"]]
    out["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in out.itertuples()]
    return out


def run_krug11(bundle, kr, df_prev, log=print):
    """(таблица круга 11 в порядке номеров, {имя: годовая волатильность портфеля %} новых точек и их основ для сравнения)."""
    rows, vol, t0, n0 = [], {}, time.time(), len(df_prev)
    pts = G11.krug11()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = wides11(bundle, pt)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "L", "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **R6.eval6(wc, wn, kr, pt.strat), "krug": 11, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        vol[pt.name] = R7.port_vol(wc)
        if (i - n0) % 10 == 0:
            log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    allp = G11.all_by_name11()
    for p in G11.dv_points():
        r = ref_name(p)
        if r not in vol:
            vol[r] = R7.port_vol(wides11(bundle, allp[r])[0])
    return R9.add_kal9(add_k11(pd.DataFrame(rows), df_prev)[R6.COLS6], df_prev), vol


def split11(df):
    """(круги 1–10, круг 11)."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k <= 10], df[k == 11]
