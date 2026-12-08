"""Т-009, Л54: счёт точек круга 23 — правила `cel_sel23` (P23) на рынке с дивидендами (`cel_run9.Bundle`: `dv` — сырые цены + дивиденд; основа без дивидендов — рынок без зачислений; вызов — `cel_run13.wides13`).
Показатели обоими исполнениями, `dd_port`, `wr_t`, `mera_t`, `K`, `K_t` по решётке (`cel_grid23`), столбцы календарной шкалы, статистика весов, годовая волатильность портфельного ряда, заходы бумаг в отбор,
наибольшее число бумаг на местах, оборот отбора (`turn`: доля мест, сменивших бумагу за пересмотр), для spW — среднее число допущенных бумаг на дату пересмотра (`adm`) — `cel/vol_krug23.json`, реестр (дозапись;
прежние строки не меняются). Статистика двух основ — из `cel/vol_krug19.json`, оборот основ — считается здесь."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid16 as G16  # noqa: E402
import cel_grid19 as G19  # noqa: E402
import cel_grid23 as G23  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run12 as R12  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_sel23 as S23  # noqa: E402

VOL23 = R.CEL / "vol_krug23.json"
VOL19 = R.CEL / "vol_krug19.json"


def add_k23(df23, df_prev):
    """K и K_t точек круга 23 по решётке (меры соседей — из таблицы круга или реестра); без соседей K = мера точки; допуск."""
    out = df23.copy()
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df_prev["name"], df_prev[key])), **dict(zip(df23["name"], df23[key]))}
        out[col] = [float(np.mean([m[n]] + [m[x] for x in G23.neighbours_names(n)])) for n in df23["name"]]
    out["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in out.itertuples()]
    return out


def market_of(bundle, pt):
    """(рынок точки, кэш состояний): основа без дивидендов — рынок без зачислений, `dv` — сырые цены + дивиденд."""
    kind = R9.kind_of(pt)
    return (bundle.mk, bundle.caches["raw"]) if not pt.dv else (bundle.market(kind), bundle.cache(kind))


def point_stats23(bundle, pt, wc):
    """Статистика точки: волатильность и веса (`cel_run12.point_stats`), заходы в отбор, оборот и допуск (`cel_sel23.selection_stats23`, ключи `sel_*`, `turn`, `adm`), число бумаг на местах (`maxn`)."""
    mk, cache = market_of(bundle, pt)
    st = S23.selection_stats23(mk, pt, cache)
    out = {**R12.point_stats(wc), **{(k if k == "turn" else f"sel_{k}"): v for k, v in st.items() if k != "adm"}, "maxn": S23.max_held23(mk, pt, cache)}
    return out if "adm" not in st else {**out, "adm_n": st["adm"]}


def base_stats23(bundle, base, prev):
    """Статистика основы (S4u | S3x): прежняя (`vol_krug19.json`) плюс оборот отбора по месяцам."""
    pt = G23.to23(G19.to19(G16.base_point(base), bs=base))
    mk, cache = market_of(bundle, pt)
    return {**prev[base], "turn": S23.selection_stats23(mk, pt, cache)["turn"]}


def run_krug23(bundle, kr, df_prev, log=print):
    """(таблица круга 23 в порядке номеров, {имя: статистика} новых точек и двух основ)."""
    rows, stats, t0, n0 = [], {}, time.time(), len(df_prev)
    pts = G23.krug23()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = R13.wides13(bundle, pt)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "L", "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **R6.eval6(wc, wn, kr, pt.strat), "krug": 23, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        stats[pt.name] = point_stats23(bundle, pt, wc)
        if (i - n0) % 5 == 0:
            log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    prev = json.loads(VOL19.read_text(encoding="utf-8"))
    stats.update({b: base_stats23(bundle, b, prev) for b in G23.BASES23})
    return R9.add_kal9(add_k23(pd.DataFrame(rows), df_prev)[R6.COLS6], df_prev), stats


def split23(df):
    """(круги до 23, круг 23) — по столбцу `krug` строк реестра."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k < 23], df[k == 23]
