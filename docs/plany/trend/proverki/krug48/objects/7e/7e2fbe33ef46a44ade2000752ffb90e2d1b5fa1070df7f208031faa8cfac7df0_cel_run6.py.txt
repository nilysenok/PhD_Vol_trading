"""Т-004, Л24: счёт точек круга 6 — отбор круга 4 (`cel_sel4`, семейство M при Lm = 63), параметры канала и полосы под отбором; показатели обоими исполнениями, `dd_port`, исправленная
доля прибыльных дней (`cel_wrt`: wr_t, lag_wr_t, mera_t, K_t), K по соседям круга 6 (прежнее определение — рядом), реестр. Точки кругов 1–5 — `cel_run5.wides5`."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid6 as G6  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_wrt as W  # noqa: E402

COLS6 = R4.COLS4 + W.WRT_COLS


def eval6(wc, wn, kr, strat):
    """Показатели точки (`cel_run.eval_wides`) плюс wr_t, lag_wr_t, mera_t (K_t — по соседям, в `add_k6`)."""
    r = R.eval_wides(wc, wn, kr, strat)
    _, wrt = W.wr_pair(wc, M.rows_of(wc, *R.WIN["full"]))
    return {**r, **W.columns_of(strat, wrt, r["lag_sharpe"], r["lag_ret"], r["lag_dd"])}


def add_k6(df6, df_prev):
    """K (прежний, по mera) и K_t (по mera_t) и допуск точек круга 6: соседи — по решётке круга 6 (меры узлов круга 4 — из реестра)."""
    out = df6.copy()
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df_prev["name"], df_prev[key])), **dict(zip(df6["name"], df6[key]))}
        out[col] = [float(np.mean([m[n]] + [m[x] for x in G6.neighbours_names(n)])) for n in df6["name"]]
    out["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in out.itertuples()]
    return out


def run_krug6(mk, kr, df_prev, log=print):
    """111 точек круга 6 на разработке; номера — после последней строки реестра."""
    rows, t0, n0, cache = [], time.time(), len(df_prev), {}
    pts = G6.krug6()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = R4.wides4(mk, pt, None, cache)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "L", "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **eval6(wc, wn, kr, pt.strat), "krug": 6, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        if (i - n0) % 10 == 0:
            log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    return add_k6(pd.DataFrame(rows), df_prev)[COLS6]


def append_reestr6(df6, path=R.REESTR):
    """Дозапись круга 6 в конец файла (строки 1–712 не читаются и не переписываются); нужны столбцы dd_port и wr_t; повтор имени и номера не подряд — отказ."""
    path = Path(path)
    old = pd.read_csv(path, usecols=["name", "num", "dd_port", "wr_t"])
    dup = set(old["name"]) & set(df6["name"])
    if dup:
        raise SystemExit(f"реестр: уже записаны {sorted(dup)[:3]}… (реестр только дополняется)")
    if list(df6["num"]) != list(range(len(old) + 1, len(old) + len(df6) + 1)):
        raise SystemExit("реестр: номера круга 6 должны идти подряд после последней строки")
    if not path.read_bytes().endswith(b"\n"):
        raise SystemExit("реестр: нет перевода строки в конце файла")
    df6[COLS6].to_csv(path, mode="a", header=False, index=False, float_format="%.10g")


def split6(df):
    """(круги 1–5, круг 6)."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k <= 5], df[k == 6]
