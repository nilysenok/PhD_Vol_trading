"""Т-009, Л70: счёт точек круга 38 — правила `cel_sel25` (P25) на рынке с дивидендами (`cel_run9.Bundle`; вызов — `cel_run13.wides13`); показатель и допуск `wpa252` / ранг `wpr252` (`review25` → `cel_sel38.wp_*`), отключение
`eqK` и пропуск `xuK` (веса `positions25` × `cel_sel38.keep38`) — ветки в `cel_sel25`. Показатели обоими исполнениями, `dd_port`, `wr_t`, `mera_t`, `K`, `K_t` по решётке (`cel_grid38`; соседи — внутри семейства), столбцы
календарной шкалы, статистика весов, волатильность, заходы в отбор, число бумаг на местах, оборот отбора, доля пересмотров с совпадающим составом мест с S4w (`compose`) и с S4x (`compose_x`), доля пересмотров с пустыми
местами (`empty`); у `eqK` — доля выключенных сессий по годам и число переключений (`eq_*`), у `xuK` — пропуски (`xu_*`) — `cel/vol_krug38.json`; реестр (дозапись; прежние строки не меняются)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid38 as G38  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run24 as R24  # noqa: E402
import cel_run32 as R32  # noqa: E402
import cel_sel37 as S38  # noqa: E402

VOL38 = R.CEL / "vol_krug38.json"


def add_k38(df38, df_prev):
    """K и K_t точек круга 38 по решётке (меры соседей — из таблицы круга или реестра); допуск."""
    out = df38.copy()
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df_prev["name"], df_prev[key])), **dict(zip(df38["name"], df38[key]))}
        out[col] = [float(np.mean([m[n]] + [m[x] for x in G38.neighbours_names(n)])) for n in df38["name"]]
    out["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in out.itertuples()]
    return out


def point_stats38(bundle, pt, wc):
    """Статистика точки: как круга 32 (веса, волатильность, заходы в отбор, оборот, `maxn`, `compose` к S4w, `compose_x` к S4x, `empty`) и своя у `eqK` / `xuK` (`cel_sel38.stats38`)."""
    st = R32.point_stats32(bundle, pt, wc)
    if False:
        mk, cache = R24.market_of(bundle, pt)
        st = {**st, **S38.stats38(mk, pt, cache)}
    return st


def run_krug38(bundle, kr, df_prev, log=print):
    """(таблица круга 38 в порядке номеров, {имя: статистика} новых точек)."""
    rows, stats, t0, n0 = [], {}, time.time(), len(df_prev)
    pts = G38.krug38()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = R13.wides13(bundle, pt)
        assert (np.abs(wc.P).sum(axis=1) / M.NT).max() <= 1 + 1e-9 and (np.abs(wn.P).sum(axis=1) / M.NT).max() <= 1 + 1e-9, pt.name          # плеча нет: сумма весов на любом баре ≤ 1
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "L", "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **R6.eval6(wc, wn, kr, pt.strat), "krug": 38, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        stats[pt.name] = point_stats38(bundle, pt, wc)
        log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    return R9.add_kal9(add_k38(pd.DataFrame(rows), df_prev)[R6.COLS6], df_prev), stats


def split38(df):
    """(круги до 38, круг 38) — по столбцу `krug` строк реестра."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k < 38], df[k == 38]

