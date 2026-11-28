"""Р5-T4C5R: входы счёта цикла 5 — ключ-кадр, месячные шаги, ряд B0, каналы и к1 для h и окна (dev или full). Метрик кандидатов здесь нет.

B0 по карточкам: h1 — D1 над L (цепочка цикла 4, `T4C4K.F`); h5 — H (HAR-C + КЛ1); h22 — L (LightGBM `T3c3.F3`). Ряд пересчитывается из каналов и совпадает побитно с рядом цикла 4
(`tests/test_gl3v_t4c5_run_real.py`). Треки `geo` и `s42` у B0 — один и тот же ряд (одно зерно / один ряд): проверяется здесь, иначе отказ.
Контекст `ctx`: h, scope, key (date, ticker, tp, y; RangeIndex), steps, b0, comp {H, X, L}, c1k, calibrated, err (h5: кадр h1 с lf = B0 h1; иначе None).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4 import c1_final as FIN
from models_v2.gl3v.t4c2 import chan as C2
from models_v2.gl3v.t4c4 import chain as C4C, frame as FR4, ladder as LD4, run as RUN4

B0_CH = {1: "L", 5: "H", 22: "L"}
DEV_END = pd.Timestamp("2021-12-31")


def frame(key: pd.DataFrame, lf) -> pd.DataFrame:
    """Кадр ступеней и слоёв: date, ticker, tp, y, lf (ln F ряда)."""
    return key[["date", "ticker", "tp", "y"]].assign(lf=np.asarray(lf, float))


def check_scope(key: pd.DataFrame, scope: str) -> None:
    if scope == "dev" and (key["tp"].max() > DEV_END or key["date"].max() > DEV_END):
        raise C2.SpecMismatch("dev: дата или t⁺ за границей 2021-12-31")
    if key.duplicated(["date", "ticker"]).any() or not (key["tp"] > key["date"]).all():
        raise C2.SpecMismatch("кадр: дубль ключа или t⁺ ≤ даты")


def load(h: int, scope: str = "dev") -> dict:
    fr, steps, ch, hist = RUN4.prepare(h, scope)
    nm = B0_CH[h]
    if not np.array_equal(ch["geo"][nm], ch["s42"][nm]):
        raise C2.SpecMismatch(f"h{h}: канал {nm} различается на треках geo и s42 — решение по зерну 42 требует отдельного ряда (не реализовано)")
    b0 = C4C.chain_run(fr, steps, ch["geo"], nm, LD4.BASE_CHAIN[h], FR4.aux_of(fr))
    key = fr[["date", "ticker", "tp", "y"]].reset_index(drop=True)
    check_scope(key, scope)
    ctx = dict(h=h, scope=scope, key=key, steps=steps, b0=np.asarray(b0, float), b0_name=nm, comp={k: np.asarray(v, float) for k, v in ch["geo"].items()},
               c1k=np.asarray(FIN.c1_control(fr.reset_index(drop=True), steps, hist), float), calibrated=h == 5, err=None)
    if h == 5:
        c1 = load(1, scope)
        ctx["err"] = frame(c1["key"], c1["b0"])
    return ctx
