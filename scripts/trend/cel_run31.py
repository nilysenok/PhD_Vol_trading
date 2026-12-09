"""Т-009, Л63: счёт точек круга 31 — правила `cel_sel25` (P25) на рынке с дивидендами (`cel_run9.Bundle`; вызов — `cel_run13.wides13`); состояния точек — `cel_sel31.states31` (ветка `ag` в `cel_sel22.states22`).
Показатели обоими исполнениями, `dd_port`, `wr_t`, `mera_t`, `K`, `K_t` по решётке (`cel_grid31`; соседи — внутри круга), столбцы календарной шкалы, статистика весов, волатильность, заходы в отбор, число бумаг на
местах, оборот отбора, доля пересмотров с совпадающим составом мест с S4w (`compose`), доля пересмотров с пустыми местами (`empty`) — `cel/vol_krug31.json`; бумаго-дни по группам «длинные оба / только полоса / только
канал / ни один» (`group_stats`) — `cel/grp_krug31.json` (у точек круга и у S4w); реестр (дозапись; прежние строки не меняются)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_grid31 as G31  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run24 as R24  # noqa: E402
import cel_run30 as R30  # noqa: E402
import cel_sel31 as S31  # noqa: E402

VOL31, GRP31 = R.CEL / "vol_krug31.json", R.CEL / "grp_krug31.json"


def add_k31(df31, df_prev):
    """K и K_t точек круга 31 по решётке (меры соседей — из таблицы круга или реестра); допуск."""
    out = df31.copy()
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df_prev["name"], df_prev[key])), **dict(zip(df31["name"], df31[key]))}
        out[col] = [float(np.mean([m[n]] + [m[x] for x in G31.neighbours_names(n)])) for n in df31["name"]]
    out["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in out.itertuples()]
    return out


def group_stats(mk, pt, wc, cache=None):
    """{группа: [бумаго-дней с позицией, из них прибыльных (доходность дня после комиссии > 0), сумма доходности на единицу позиции за день]} за окно оценки: группа дня — по состоянию полосы и канала на последнем
    баре предыдущей сессии (`cel_sel31.day_groups`); доходность на единицу позиции — (G − C) / |P| дня (вес и множитель вычтены); 0 — оба длинные, 1 — только полоса, 2 — только канал, 3 — ни один."""
    rows, out = M.rows_of(wc, *R.WIN["full"]), {g: [0, 0, 0.0] for g in S31.GROUPS}
    for t, (band, chan) in S31.raw_states(mk, pt, cache).items():
        j = D.TICKERS.index(t)
        days, g = S31.day_groups(mk.bars[pt.tf][t], band, chan)
        k = np.minimum(np.searchsorted(days, wc.dates), len(days) - 1)
        use = rows & wc.M[:, j] & (np.abs(wc.P[:, j]) > 0) & (days[k] == wc.dates)
        net, unit = wc.G[use, j] - wc.C[use, j], np.abs(wc.P[use, j])
        for gi, name in enumerate(S31.GROUPS):
            sel = g[k[use]] == gi
            out[name][0] += int(sel.sum())
            out[name][1] += int((net[sel] > 0).sum())
            out[name][2] += float((net[sel] / unit[sel]).sum())
    return out


def run_krug31(bundle, kr, df_prev, log=print):
    """(таблица круга 31 в порядке номеров, {имя: статистика} новых точек, {имя: бумаго-дни по группам} новых точек и S4w)."""
    rows, stats, grp, t0, n0 = [], {}, {}, time.time(), len(df_prev)
    pts = G31.krug31()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = R13.wides13(bundle, pt)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "L", "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **R6.eval6(wc, wn, kr, pt.strat), "krug": 31, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        stats[pt.name] = R30.point_stats30(bundle, pt, wc)
        if pt.dv:
            mk, cache = R24.market_of(bundle, pt)
            grp[pt.name] = group_stats(mk, pt, wc, cache)
        log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    ref = G31.all_by_name31()[G31.S4W]
    wc, _ = R13.wides13(bundle, ref)
    mk, cache = R24.market_of(bundle, ref)
    grp[ref.name] = group_stats(mk, ref, wc, cache)
    return R9.add_kal9(add_k31(pd.DataFrame(rows), df_prev)[R6.COLS6], df_prev), stats, grp


def split31(df):
    """(круги до 31, круг 31) — по столбцу `krug` строк реестра."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k < 31], df[k == 31]
