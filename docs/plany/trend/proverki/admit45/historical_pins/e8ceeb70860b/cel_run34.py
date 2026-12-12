"""Т-009, Л66: счёт точек круга 34 — правила `cel_sel25` (P25) на рынке с дивидендами (`cel_run9.Bundle`; вызов — `cel_run13.wides13`); состояния точек `rs` — `cel_sel34.states34` (ветка в `cel_sel22.states22`), места
точек `ncC` и недельная проверка `wkR` — в `cel_sel25` (`review25`, `held_grid25`). Показатели обоими исполнениями, `dd_port`, `wr_t`, `mera_t`, `K`, `K_t` по решётке (`cel_grid34`; соседи — внутри семейства),
столбцы календарной шкалы, статистика весов, волатильность, заходы в отбор, число бумаг на местах, оборот отбора, доля пересмотров с совпадающим составом мест с S4w (`compose`) и с S4x (`compose_x`), доля пересмотров
с пустыми местами (`empty`); у `rs` — дни без закрытия индекса (`idx_*`), у `wkR` — недельные проверки и потери места (`wk_*`), у `ncC` — пересмотры с пропуском по корреляции (`nc_*`) — `cel/vol_krug34.json`;
реестр (дозапись; прежние строки не меняются)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid34 as G34  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run24 as R24  # noqa: E402
import cel_run32 as R32  # noqa: E402
import cel_sel34 as S34  # noqa: E402

VOL34 = R.CEL / "vol_krug34.json"


def add_k34(df34, df_prev):
    """K и K_t точек круга 34 по решётке (меры соседей — из таблицы круга или реестра); допуск."""
    out = df34.copy()
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df_prev["name"], df_prev[key])), **dict(zip(df34["name"], df34[key]))}
        out[col] = [float(np.mean([m[n]] + [m[x] for x in G34.neighbours_names(n)])) for n in df34["name"]]
    out["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in out.itertuples()]
    return out


def point_stats34(bundle, pt, wc):
    """Статистика точки: как круга 32 (веса, волатильность, заходы в отбор, оборот, `maxn`, `compose` к S4w, `compose_x` к S4x, `empty`) и своя у правила: `rs` — дни без закрытия индекса, `wkR` — недельные проверки
    и потери места, `ncC` — пересмотры с пропуском по корреляции."""
    mk, _ = R24.market_of(bundle, pt)
    st = R32.point_stats32(bundle, pt, wc)
    if pt.rs:
        st.update(zip(("idx_days", "idx_lead", "idx_gap"), S34.idx_gaps(mk)))
    if pt.wk:
        st.update(S34.wk_stats(mk, pt))
    if pt.nc:
        st.update(S34.nc_stats(mk, pt))
    return st


def run_krug34(bundle, kr, df_prev, log=print):
    """(таблица круга 34 в порядке номеров, {имя: статистика} новых точек)."""
    rows, stats, t0, n0 = [], {}, time.time(), len(df_prev)
    pts = G34.krug34()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = R13.wides13(bundle, pt)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "L", "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **R6.eval6(wc, wn, kr, pt.strat), "krug": 34, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        stats[pt.name] = point_stats34(bundle, pt, wc)
        log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    return R9.add_kal9(add_k34(pd.DataFrame(rows), df_prev)[R6.COLS6], df_prev), stats


def split34(df):
    """(круги до 34, круг 34) — по столбцу `krug` строк реестра."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k < 34], df[k == 34]
