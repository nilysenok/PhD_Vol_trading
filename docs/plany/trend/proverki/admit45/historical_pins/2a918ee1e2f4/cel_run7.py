"""Т-004, Л25: счёт точек круга 7 — AD, AE, AG (`cel_sel7`, ансамбли), AF (правила W и X круга 5, `cel_run5.wides5`); веса — доли 1/N (scale = 17/N), показатели обоими исполнениями, `dd_port`,
исправленная доля прибыльных дней (`wr_t`, `mera_t`, `K_t`), K и K_t по соседям решётки круга 7, годовая волатильность портфеля (справочно, `cel/vol_krug7.json`), реестр.
Точки кругов 1–6 — `cel_run5.wides5`."""
from __future__ import annotations

import sys
import time
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid3 as G3  # noqa: E402
import cel_grid7 as G7  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run2 as R2  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run5 as R5  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_sel7 as SEL7  # noqa: E402

COLS7 = R6.COLS6
VOL7 = R.CEL / "vol_krug7.json"


def wides7(mk, pt, gchoice=None, cache=None):
    """Пара Wide (close, next) точки любого круга: AD, AE, AG — здесь; AF и точки кругов 1–6 — `cel_run5.wides5`. Веса — доли 1/N: scale = 17/N."""
    if not isinstance(pt, G7.P7):
        return R5.wides5(mk, pt, gchoice, cache)
    ser = SEL7.series_of7(mk, pt, cache)
    wc, wn = M.to_wide(mk, pt.tf, ser, "close"), M.to_wide(mk, pt.tf, ser, "next")
    wc.scale = wn.scale = R2.weight_k(pt.o("top"), pt.wts)
    return wc, wn


def port_vol(wc, win=R.WIN["full"]):
    """Годовая волатильность портфеля (справочно), %: std дневной доходности портфеля после комиссии (среднее по 17 бумагам, ddof = 1) × √252."""
    rows = M.rows_of(wc, *win)
    net = (wc.G[rows] - wc.C[rows]) @ np.full(M.NT, 1.0 / M.NT)
    return float(np.std(net, ddof=1) * sqrt(252) * 100) if len(net) > 1 else 0.0


def baseline_names(pts):
    """Имена одиночных точек (круги 4, 6, 7), с которыми сравниваются точки круга 7: основы без ансамбля, члены наборов параметров."""
    out = {p.base for p in pts}
    for p in pts:
        if isinstance(p, G7.P7) and p.pset:
            out |= set(G7.member_names(p.strat, p.pset, p.o("top")))
    return sorted(out)


def add_k7(df7, df_prev):
    """K (по mera) и K_t (по mera_t) и допуск точек круга 7: соседи — по решётке круга 7."""
    out = df7.copy()
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df_prev["name"], df_prev[key])), **dict(zip(df7["name"], df7[key]))}
        out[col] = [float(np.mean([m[n]] + [m[x] for x in G7.neighbours_names(n)])) for n in df7["name"]]
    out["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in out.itertuples()]
    return out


def run_krug7(mk, kr, df_prev, log=print):
    """70 точек круга 7 на разработке: (таблица в порядке номеров, {имя: волатильность портфеля} точек круга 7 и их основ); номера — после последней строки реестра."""
    rows, vol, t0, n0, cache = [], {}, time.time(), len(df_prev), {}
    pts = G7.krug7()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = wides7(mk, pt, None, cache)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "LS" if pt.shorts else "L", "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **R6.eval6(wc, wn, kr, pt.strat), "krug": 7, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        vol[pt.name] = port_vol(wc)
        if (i - n0) % 10 == 0:
            log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    allp = G7.all_by_name7()
    for n in baseline_names(pts):
        if n not in vol:
            vol[n] = port_vol(wides7(mk, allp[n], None, cache)[0])
    return add_k7(pd.DataFrame(rows), df_prev)[COLS7], vol


def append_reestr7(df7, path=R.REESTR):
    """Дозапись круга 7 в конец файла (строки 1–823 не читаются и не переписываются); повтор имени и номера не подряд — отказ."""
    path = Path(path)
    old = pd.read_csv(path, usecols=["name", "num", "dd_port", "wr_t"])
    dup = set(old["name"]) & set(df7["name"])
    if dup:
        raise SystemExit(f"реестр: уже записаны {sorted(dup)[:3]}… (реестр только дополняется)")
    if list(df7["num"]) != list(range(len(old) + 1, len(old) + len(df7) + 1)):
        raise SystemExit("реестр: номера круга 7 должны идти подряд после последней строки")
    if not path.read_bytes().endswith(b"\n"):
        raise SystemExit("реестр: нет перевода строки в конце файла")
    df7[COLS7].to_csv(path, mode="a", header=False, index=False, float_format="%.10g")


def split7(df):
    """(круги 1–6, круг 7)."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k <= 6], df[k == 7]


def is_p3(pt):
    return isinstance(pt, G3.P3)
