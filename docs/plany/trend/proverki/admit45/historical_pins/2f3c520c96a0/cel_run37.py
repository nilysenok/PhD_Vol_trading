"""Т-009, Л70: счёт точек круга 37 — правила `cel_sel25` (P25) на рынке с дивидендами (`cel_run9.Bundle`; вызов — `cel_run13.wides13`); показатель и допуск `wpa252` / ранг `wpr252` (`review25` → `cel_sel37.wp_*`), отключение
`eqK` и пропуск `xuK` (веса `positions25` × `cel_sel37.keep37`) — ветки в `cel_sel25`. Показатели обоими исполнениями, `dd_port`, `wr_t`, `mera_t`, `K`, `K_t` по решётке (`cel_grid37`; соседи — внутри семейства), столбцы
календарной шкалы, статистика весов, волатильность, заходы в отбор, число бумаг на местах, оборот отбора, доля пересмотров с совпадающим составом мест с S4w (`compose`) и с S4x (`compose_x`), доля пересмотров с пустыми
местами (`empty`); у `eqK` — доля выключенных сессий по годам и число переключений (`eq_*`), у `xuK` — пропуски (`xu_*`) — `cel/vol_krug37.json`; реестр (дозапись; прежние строки не меняются)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid37 as G37  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run24 as R24  # noqa: E402
import cel_run32 as R32  # noqa: E402
import cel_sel37 as S37  # noqa: E402

VOL37 = R.CEL / "vol_krug37.json"


def add_k37(df37, df_prev):
    """K и K_t точек круга 37 по решётке (меры соседей — из таблицы круга или реестра); допуск."""
    out = df37.copy()
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df_prev["name"], df_prev[key])), **dict(zip(df37["name"], df37[key]))}
        out[col] = [float(np.mean([m[n]] + [m[x] for x in G37.neighbours_names(n)])) for n in df37["name"]]
    out["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in out.itertuples()]
    return out


def point_stats37(bundle, pt, wc):
    """Статистика точки: как круга 32 (веса, волатильность, заходы в отбор, оборот, `maxn`, `compose` к S4w, `compose_x` к S4x, `empty`) и своя у `eqK` / `xuK` (`cel_sel37.stats37`)."""
    st = R32.point_stats32(bundle, pt, wc)
    if pt.eq or pt.xu:
        mk, cache = R24.market_of(bundle, pt)
        st = {**st, **S37.stats37(mk, pt, cache)}
    return st


def run_krug37(bundle, kr, df_prev, log=print):
    """(таблица круга 37 в порядке номеров, {имя: статистика} новых точек)."""
    rows, stats, t0, n0 = [], {}, time.time(), len(df_prev)
    pts = G37.krug37()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = R13.wides13(bundle, pt)
        assert (np.abs(wc.P).sum(axis=1) / M.NT).max() <= 1 + 1e-9 and (np.abs(wn.P).sum(axis=1) / M.NT).max() <= 1 + 1e-9, pt.name          # плеча нет: сумма весов на любом баре ≤ 1
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "L", "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **R6.eval6(wc, wn, kr, pt.strat), "krug": 37, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        stats[pt.name] = point_stats37(bundle, pt, wc)
        log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    return R9.add_kal9(add_k37(pd.DataFrame(rows), df_prev)[R6.COLS6], df_prev), stats


def split37(df):
    """(круги до 37, круг 37) — по столбцу `krug` строк реестра."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k < 37], df[k == 37]
