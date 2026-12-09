"""Т-009, Л68: счёт точек круга 35 — правила `cel_sel25` (P25) на рынке с дивидендами (`cel_run9.Bundle`; вызов — `cel_run13.wides13`); состояния точек `bx` и `rsaP` — `cel_sel35.states35` (ветка в `cel_sel22.states22`),
ранг `cr126` — `cel_sel35.scores35` (ветка в `cel_sel25.scores25`). Показатели обоими исполнениями, `dd_port`, `wr_t`, `mera_t`, `K`, `K_t` по решётке (`cel_grid35`; соседи — внутри семейства), столбцы календарной
шкалы, статистика весов, волатильность, заходы в отбор, число бумаг на местах, оборот отбора, доля пересмотров с совпадающим составом мест с S4w (`compose`) и с S4x (`compose_x`), доля пересмотров с пустыми
местами (`empty`); у точек с `rs` — дни без закрытия индекса (`idx_*`) — `cel/vol_krug35.json`; сессии периода оценки, перед которыми индекс ниже средней за 100 сессий, — `cel/bear_krug35.json`; реестр (дозапись;
прежние строки не меняются)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid35 as G35  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_run9 as R9  # noqa: E402
import cel_run13 as R13  # noqa: E402
import cel_run34 as R34  # noqa: E402
import cel_sel35 as S35  # noqa: E402

VOL35 = R.CEL / "vol_krug35.json"
BEAR35 = R.CEL / "bear_krug35.json"


def add_k35(df35, df_prev):
    """K и K_t точек круга 35 по решётке (меры соседей — из таблицы круга или реестра); допуск."""
    out = df35.copy()
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df_prev["name"], df_prev[key])), **dict(zip(df35["name"], df35[key]))}
        out[col] = [float(np.mean([m[n]] + [m[x] for x in G35.neighbours_names(n)])) for n in df35["name"]]
    out["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in out.itertuples()]
    return out


def bear_days35(mk):
    """Сессии периода оценки (дневной календарь рынка), перед которыми индекс ниже средней за 100 сессий: список дат ISO."""
    cal = mk.cal["D"]
    lo, hi = (np.datetime64(pd.Timestamp(x), "D") for x in R.WIN["full"])
    days = cal[(cal >= lo) & (cal <= hi)]
    return [str(d) for d in S35.bear_sessions(mk, days)]


def run_krug35(bundle, kr, df_prev, log=print):
    """(таблица круга 35 в порядке номеров, {имя: статистика} новых точек); статистика — как круга 34 (`cel_run34.point_stats34`)."""
    rows, stats, t0, n0 = [], {}, time.time(), len(df_prev)
    pts = G35.krug35()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = R13.wides13(bundle, pt)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "L", "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **R6.eval6(wc, wn, kr, pt.strat), "krug": 35, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        stats[pt.name] = R34.point_stats34(bundle, pt, wc)
        log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    return R9.add_kal9(add_k35(pd.DataFrame(rows), df_prev)[R6.COLS6], df_prev), stats


def split35(df):
    """(круги до 35, круг 35) — по столбцу `krug` строк реестра."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k < 35], df[k == 35]
