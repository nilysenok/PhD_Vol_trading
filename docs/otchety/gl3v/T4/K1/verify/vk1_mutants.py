"""Р8c-VK1: мутанты кода автора — подмена функций в памяти процесса (дерево не меняется). `apply(name)` до сбора тестов pytest.

Имена (задание, п. 5): pit (объявление позже d попадает в слой), gap_m1 / gap_p1 (отсечка ±1 сессия, № 34), units (сумма VTBR до консолидации),
agg (агрегаторное событие в строгом наборе), price_tp (g по цене дня t⁺), open_gap (g из фактического ночного разрыва вместо PIT-суммы).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vk1_lib as V  # noqa: E402

NAMES = ("pit", "gap_m1", "gap_p1", "units", "agg", "price_tp", "open_gap")


def _g2_generic(fr, ev, close, pit=True, price_col="date", realized=False):
    f = fr[["date", "ticker", "tp"]].reset_index(drop=True).assign(i=np.arange(len(fr)))
    m = f.merge(ev, left_on=["ticker", "tp"], right_on=["ticker", "gap"])
    if pit:
        m = m[m["announce_pit"] <= m["date"]]
    s = m.groupby("i").agg(dps=("dps", "sum"), date=("date", "first"), tp=("tp", "first"), ticker=("ticker", "first")).reset_index()
    cl = close.set_index(["ticker", "date"])["close"]
    p = np.array([cl.get((t, d), np.nan) for t, d in zip(s["ticker"], s[price_col])], float)
    if realized:                                   # ночной разрыв дня t⁺: ln(open первого бара t⁺ / закрытие основной сессии d)
        op = _opens()
        o = np.array([op.get((t, d), np.nan) for t, d in zip(s["ticker"], s["tp"])], float)
        g = np.log(o / p)
        g2 = np.where(np.isfinite(g), g ** 2, 0.0)
    else:
        x = s["dps"].to_numpy(float) / p
        g2 = np.where(np.isfinite(x) & (x < 1.0), np.log1p(-np.where(np.isfinite(x) & (x < 1.0), x, 0.0)) ** 2, 0.0)
    out = np.zeros(len(fr))
    out[s["i"].to_numpy(int)] = g2
    return out


_OP = {}


def _opens() -> pd.Series:
    if "s" not in _OP:
        out = []
        for t in V.TICK:
            b = pd.read_parquet(V.BARS / f"{t}.parquet", columns=["begin", "open"], filters=[("begin", "<", V.BAR_END["full"])]).sort_values("begin")
            o = b.groupby(b["begin"].dt.normalize())["open"].first()
            out.append(pd.Series(o.to_numpy(float), index=pd.MultiIndex.from_arrays([[t] * len(o), o.index])))
        _OP["s"] = pd.concat(out)
    return _OP["s"]


def apply(name: str) -> None:
    from models_v2.gl3v.t4c5 import events as EV
    from models_v2.gl3v.t4k1 import events as E
    if name == "pit":
        EV.g2_rows = lambda fr, ev, close: _g2_generic(fr, ev, close, pit=False)
    elif name in ("gap_m1", "gap_p1"):
        k = -1 if name == "gap_m1" else 1
        orig = EV.with_gap

        def wg(ev, cal, orig=orig, k=k):
            out = orig(ev, cal)
            j = np.searchsorted(cal, out["gap"].to_numpy("datetime64[ns]")) + k
            ok = (j >= 0) & (j < len(cal))
            return out[ok].assign(gap=pd.DatetimeIndex(cal[j[ok]])).reset_index(drop=True)
        EV.with_gap = wg
    elif name == "units":
        E.fix_units = lambda ev, factors=None: ev
    elif name == "agg":
        E.strict_set = lambda ev, agg: ev.reset_index(drop=True)
    elif name == "price_tp":
        EV.g2_rows = lambda fr, ev, close: _g2_generic(fr, ev, close, price_col="tp")
    elif name == "open_gap":
        EV.g2_rows = lambda fr, ev, close: _g2_generic(fr, ev, close, realized=True)
    else:
        raise SystemExit(f"неизвестный мутант {name!r}")
