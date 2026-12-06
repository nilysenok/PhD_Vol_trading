"""Т-005, Л28: счёт точек круга 8 — BA (отбор круга 4, `cel_run4`), BB (правило V круга 5), BC, BD, BE, BF (`cel_sel8`); веса — доли 1/N (scale = 17/N; без отбора — единичные, scale = 1),
показатели обоими исполнениями, `dd_port`, исправленная доля прибыльных дней (`wr_t`, `mera_t`, `K_t`), K и K_t по решётке семейства, реестр. Точки кругов 1–7 — `cel_run7.wides7`."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_dannye as D  # noqa: E402
import cel_grid8 as G8  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run2 as R2  # noqa: E402
import cel_run4 as R4  # noqa: E402
import cel_run6 as R6  # noqa: E402
import cel_run7 as R7  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402
import cel_sel8 as S8  # noqa: E402

COLS8 = R6.COLS6
N_BEFORE = 893                         # строки реестра кругов 1–7 (не меняются)


def state_of(b, pt):
    """Состояние бумаги точки BC, BD, BF (до отбора бумаг) по барам b."""
    if pt.fam == "BC":
        return S8.state_bc(b, pt.a, pt.b, pt.atr, pt.ctr)
    if pt.fam == "BD":
        return S8.state_bd_s3(b, pt.a, pt.m_exit, pt.q) if pt.strat == "S3" else S8.state_bd_s4(b, pt.a, pt.b, pt.q)
    if pt.strat == "S3":
        return S8.state_bf_s3(b, pt.a, pt.m_exit, pt.cf[0], pt.cf[1], pt.xit)
    return S8.state_bf_s4(b, pt.a, pt.b, pt.cf[0], pt.xit)


def states8(mk, pt, cache=None):
    """{бумага: состояние} точек BC, BD, BF; кэш по правилу (без отбора и с отбором состояние одно)."""
    key = ("p8", pt.fam, pt.strat, pt.tf, pt.a, pt.b, pt.atr, pt.ctr, pt.q, pt.cf, pt.xit)
    if cache is not None and key in cache:
        return cache[key]
    st = {t: state_of(b, pt) for t, b in mk.bars[pt.tf].items()}
    if cache is not None:
        cache[key] = st
    return st


def positions8(mk, pt, cache=None):
    """Позиции точки круга 8 по бумагам (состояние × маска отбора × k, k = 17/N; без отбора — состояние)."""
    n = pt.o("top")
    if pt.fam == "BE":
        sel, k = SEL4.select4(mk, pt), R2.weight_k(n, pt.wts)
        return {t: S8.state_be(b, pt.strat, pt.a, pt.b, SEL4.bar_mask(b, sel, D.TICKERS.index(t), "M")) * k for t, b in mk.bars[pt.tf].items()}
    st = states8(mk, pt, cache)
    return SEL4.selected4(mk, pt, st)[0] if n else st


def wides8(mk, pt, gchoice=None, cache=None):
    """Пара Wide (close, next) точки любого круга: BC, BD, BE, BF — здесь; BA, BB и точки кругов 1–7 — `cel_run7.wides7`."""
    if not isinstance(pt, G8.P8):
        return R7.wides7(mk, pt, gchoice, cache)
    ser = {t: M.bar_series(mk.bars[pt.tf][t], s) for t, s in positions8(mk, pt, cache).items()}
    wc, wn = M.to_wide(mk, pt.tf, ser, "close"), M.to_wide(mk, pt.tf, ser, "next")
    wc.scale = wn.scale = R2.weight_k(pt.o("top"), pt.wts)
    return wc, wn


def add_k8(df8, df_prev):
    """K (по mera) и K_t (по mera_t) и допуск точек круга 8: соседи — по решётке семейства (меры узлов кругов 1–7 — из реестра); у точки без соседей K = мера точки."""
    out = df8.copy()
    for col, key in (("K", "mera"), ("K_t", "mera_t")):
        m = {**dict(zip(df_prev["name"], df_prev[key])), **dict(zip(df8["name"], df8[key]))}
        out[col] = [float(np.mean([m[n]] + [m[x] for x in G8.neighbours_names(n)])) for n in df8["name"]]
    out["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in out.itertuples()]
    return out


def run_krug8(mk, kr, df_prev, log=print):
    """Новые точки круга 8 на разработке; номера — после последней строки реестра."""
    rows, t0, n0, cache = [], time.time(), len(df_prev), {}
    pts = G8.krug8()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = wides8(mk, pt, None, cache)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "L", "filt": pt.filt, "a": pt.a, "b": pt.b,
                     **R6.eval6(wc, wn, kr, pt.strat), "krug": 8, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": R4.port_dd(wc)})
        if (i - n0) % 10 == 0:
            log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    return add_k8(pd.DataFrame(rows), df_prev)[COLS8]


def append_reestr8(df8, path=R.REESTR):
    """Дозапись круга 8 в конец файла (строки 1–893 не читаются и не переписываются); повтор имени и номера не подряд — отказ."""
    path = Path(path)
    old = pd.read_csv(path, usecols=["name", "num", "dd_port", "wr_t"])
    dup = set(old["name"]) & set(df8["name"])
    if dup:
        raise SystemExit(f"реестр: уже записаны {sorted(dup)[:3]}… (реестр только дополняется)")
    if list(df8["num"]) != list(range(len(old) + 1, len(old) + len(df8) + 1)):
        raise SystemExit("реестр: номера круга 8 должны идти подряд после последней строки")
    if not path.read_bytes().endswith(b"\n"):
        raise SystemExit("реестр: нет перевода строки в конце файла")
    df8[COLS8].to_csv(path, mode="a", header=False, index=False, float_format="%.10g")


def split8(df):
    """(круги 1–7, круг 8)."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k <= 7], df[k == 8]
