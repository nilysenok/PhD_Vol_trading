"""Р5-T4C6R: входы счёта цикла 6 — ключ-кадр, месячные шаги, ряды B0, H, X, L, к1 и входы ступеней h (dev или full). Метрик кандидатов здесь нет.

Ряды берутся из сохранённых файлов цикла 5 (единица dev `T4C5H<h>.unit_h<h>_O.pkl`, снимок входов full `T4C5H<h>.full_in_h<h>.pkl`): B0 — пути рядов, не живой FIX
(FIX переиздаётся параллельно, листом Р5-FIXV). К1-ряд full пересчитывается живой цепочкой цикла 5 только при принятии на dev (`full_c1k`) и сверяется с снимком побитно по ключу и B0.
Контекст `ctx`: h, scope, key (date, ticker, tp, y; RangeIndex, порядок (date, ticker)), steps, b0, comp {H, X, L}, c1k (dev; для full — `full_c1k`), cache, + входы ступеней:
h1 — `feat` (склад N1, G2; бары ≤ границы чтения); h5 — `panel`, `s1` (коэффициенты S1 по шагам), `imp` (импульс D1); h22 — `obs` (наблюдения RV), `b` (сигнал SB), `al` (тревоги).
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.t4 import c1_m10 as M, c1_stage as ST
from models_v2.gl3v.t4c2 import chan as C2
from models_v2.gl3v.t4c5 import run_in as RI5
from models_v2.gl3v.t4c6 import h1_feat as FE, h5_ag as AG, h5_run as R5, h5_s1 as S1, h22_g as G22, h22_lvl as LV, h22_sb as SB

OUT = C2.ROOT / "data/regen/gl3v/T4"
DEV_END = pd.Timestamp("2021-12-31")


def c5_unit(h: int) -> Path:
    return OUT / f"T4C5H{h}.unit_h{h}_O.pkl"


def c5_snap(h: int) -> Path:
    return OUT / f"T4C5H{h}.full_in_h{h}.pkl"


def _load_inputs(h: int, scope: str) -> tuple:
    """(key, {H, X, L, B0, C1k?}) из файлов цикла 5; порядок строк — (date, ticker), иначе отказ."""
    if scope == "dev":
        u = pickle.load(open(c5_unit(h), "rb"))
        key, ser = u["key"], {k: np.asarray(u["series"][k], float) for k in ("H", "X", "L", "B0", "C1k")}
    else:
        key, s = pickle.load(open(c5_snap(h), "rb"))
        ser = {k: np.asarray(s[k], float) for k in ("H", "X", "L", "B0")}
    key = key[["date", "ticker", "tp", "y"]].reset_index(drop=True)
    if not key.sort_values(["date", "ticker"], kind="stable").index.equals(key.index) or key.duplicated(["date", "ticker"]).any():
        raise C2.SpecMismatch("ключ кадра цикла 5: порядок не (date, ticker) или дубль ключа")
    if any(len(v) != len(key) for v in ser.values()):
        raise C2.SpecMismatch("длина рядов не равна ключу")
    return key, ser


def steps_of(key: pd.DataFrame, scope: str) -> list:
    return ST.steps_of(key) if scope == "dev" else list(wf.walk(key, "full", freq="M"))


def full_c1k(h: int, ctx: dict) -> np.ndarray:
    """к1 full: живая цепочка цикла 5 (нужна только принятым); ключ и B0 сверяются с снимком — расхождение отказ."""
    live = RI5.load(h, "full")
    if not live["key"][["date", "ticker", "tp", "y"]].reset_index(drop=True).equals(ctx["key"]) or not np.array_equal(live["b0"], ctx["b0"]):
        raise C2.SpecMismatch(f"h{h}: живой ключ или B0 full не равны снимку цикла 5 (FIX переиздан?)")
    return np.asarray(live["c1k"], float)


def _h5(ctx: dict, scope: str) -> None:
    p = data.load(scope, "diss", fill="median")
    ctx.update(panel=p, s1=S1.s1_models(p, scope)[0], imp=AG.load_impulse(R5.IMP, data.CUT[scope]))


def _h22(ctx: dict) -> None:
    key = ctx["key"]
    obs = LV.rv_obs(key, G22.load_hist(sorted(key["ticker"].unique())))
    al = SB.alarms(SB.mkt_level(obs))
    ctx.update(obs=obs, al=al, b=SB.signal(key["date"].to_numpy("datetime64[ns]"), al))


def load(h: int, scope: str = "dev") -> dict:
    key, ser = _load_inputs(h, scope)
    if scope == "dev" and (key["tp"].max() > DEV_END or key["date"].max() > DEV_END):
        raise C2.SpecMismatch("dev: дата или t⁺ за границей 2021-12-31")
    ctx = dict(h=h, scope=scope, key=key, steps=steps_of(key, scope), b0=ser["B0"], comp={k: ser[k] for k in ("H", "X", "L")}, c1k=ser.get("C1k"), cache={})
    if h == 1:
        ctx["feat"] = FE.features(end=DEV_END if scope == "dev" else M.END)
    elif h == 5:
        _h5(ctx, scope)
    else:
        _h22(ctx)
    return ctx
