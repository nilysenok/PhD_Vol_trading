"""Т-009, Л41: счёт точек круга 13 — правила `cel_sel13` (P13) на рынке с дивидендами (`cel_run9.Bundle`: `dv` — сырые цены + дивиденд; `exd` — скорректированный ряд + маски отсечки; основа без дивидендов — рынок
без зачислений), точки GB — круга 12 (`cel_run12.wides12`). Показатели обоими исполнениями, `dd_port`, `wr_t`, `mera_t`, `K`, `K_t` по решётке (`cel_grid13`), столбцы календарной шкалы, статистика весов
и годовая волатильность портфельного ряда (`cel/vol_krug13.json`), реестр (дозапись; прежние строки не меняются). Supertrend индекса берёт дневные high, low IMOEX (`cel_dannye13`)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid13 as G13  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run12 as R12  # noqa: E402
import cel_grid14 as G14  # noqa: E402
import cel_sel13 as S13  # noqa: E402
import cel_sel14 as S14  # noqa: E402
import cel_grid15 as G15  # noqa: E402
import cel_sel15 as S15  # noqa: E402
import cel_grid16 as G16  # noqa: E402
import cel_sel16 as S16  # noqa: E402
import cel_grid18 as G18  # noqa: E402
import cel_sel18 as S18  # noqa: E402
import cel_grid19 as G19  # noqa: E402
import cel_sel19 as S19  # noqa: E402
import cel_grid20 as G20  # noqa: E402
import cel_sel20 as S20  # noqa: E402
import cel_grid21 as G21  # noqa: E402
import cel_sel21 as S21  # noqa: E402
import cel_grid22 as G22  # noqa: E402
import cel_sel22 as S22  # noqa: E402
import cel_grid23 as G23  # noqa: E402
import cel_sel23 as S23  # noqa: E402
import cel_grid24 as G24  # noqa: E402
import cel_sel24 as S24  # noqa: E402
import cel_grid25 as G25  # noqa: E402
import cel_sel25 as S25  # noqa: E402

VOL13 = R.CEL / "vol_krug13.json"


def wides_on(mk, pt, cache):
    """Пара Wide (close, next) точки P13 на рынке mk (кэш состояний базы — cache)."""
    new = isinstance(pt, G18.P18)                                                                                  # Л47: круг 18 — `cel_sel18` (позиции и масштаб); Л48: круг 19 — `cel_sel19` (позиции)
    pos = (S25.positions25 if isinstance(pt, G25.P25) else S24.positions24 if isinstance(pt, G24.P24) else S23.positions23 if isinstance(pt, G23.P23) else S22.positions22 if isinstance(pt, G22.P22) else S21.positions21 if isinstance(pt, G21.P21) else S20.positions20 if isinstance(pt, G20.P20) else S19.positions19 if isinstance(pt, G19.P19) else S18.positions18 if new else S16.positions16 if isinstance(pt, G16.P16) else S15.positions15 if isinstance(pt, G15.P15) else S14.positions14 if isinstance(pt, G14.P14) else S13.positions13)(mk, pt, cache)       # Л44: круг 16 — `cel_sel16`; Л43: круг 15 — `cel_sel15`; Л42: круг 14 (S4) — `cel_sel14`
    ser = {t: M.bar_series(mk.bars[pt.tf][t], s) for t, s in pos.items()}
    wc, wn = M.to_wide(mk, pt.tf, ser, "close"), M.to_wide(mk, pt.tf, ser, "next")
    wc.scale = wn.scale = S18.scale18(pt) if new else S13.scale_of(pt)
    return wc, wn


def wides13(bundle, pt, gchoice=None, cache=None):
    """Пара Wide точки любого круга: P13 — здесь (основа без дивидендов — `bundle.mk`, `dv` — сырые цены, `exd` — скорректированный ряд); остальные — `cel_run12.wides12`."""
    if not isinstance(pt, G13.P13):
        return R12.wides12(bundle, pt, gchoice, cache)
    if not pt.dv:
        return wides_on(bundle.mk, pt, bundle.caches["raw"])
    kind = R9.kind_of(pt)
    return wides_on(bundle.market(kind), pt, bundle.cache(kind))


def add_k13(df13, df_prev):
    """K и K_t точек круга 13 по решётке (меры соседей — из таблицы круга или реестра); без соседей K = мера точки; допуск."""
    out = df13.copy()
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df_prev["name"], df_prev[key])), **dict(zip(df13["name"], df13[key]))}
        out[col] = [float(np.mean([m[n]] + [m[x] for x in G13.neighbours_names(n)])) for n in df13["name"]]
    out["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in out.itertuples()]
    return out


def old_nodes():
    """Узлы семейств, уже бывшие в реестре кругов 1–12, и основы сравнения: для них статистика (волатильность, веса) считается отдельно."""
    return {n for f in G13.FAMILY_RU13 for n in G13.family_nodes(f)} | set(G13.REF13) | {G13.S3_FIXED}


def run_krug13(bundle, kr, df_prev, log=print):
    """(таблица круга 13 в порядке номеров, {имя: статистика} новых точек, их основ, узлов из прежних кругов, S3f и точек сравнения)."""
    rows, stats, t0, n0 = [], {}, time.time(), len(df_prev)
    pts = G13.krug13()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = wides13(bundle, pt)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "L", "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **R6.eval6(wc, wn, kr, pt.strat), "krug": 13, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        stats[pt.name] = R12.point_stats(wc)
        if (i - n0) % 10 == 0:
            log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    allp = G13.all_by_name13()
    for n in sorted(old_nodes() - set(stats)):
        for x in (n, allp[n].base):
            if x not in stats:
                stats[x] = R12.point_stats(wides13(bundle, allp[x])[0])
    return R9.add_kal9(add_k13(pd.DataFrame(rows), df_prev)[R6.COLS6], df_prev), stats


def split13(df):
    """(круги до 13, круг 13) — по столбцу `krug` строк реестра."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k < 13], df[k == 13]
