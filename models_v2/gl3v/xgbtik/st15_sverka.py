"""Сверки листа Л1 (гейты G1, G2, G4): печатается только максимум модуля разности, никаких метрик качества.

  python3 -m models_v2.gl3v.xgbtik.st15_sverka --w1     Т19у при w = 1 против T12_18gp12 (ŷ, s²-обуч., s²-вал.; остатки валидации — против файла остатков источника)
  python3 -m models_v2.gl3v.xgbtik.st15_sverka --w0     Т19у при w = 0 против T18gp_0
  python3 -m models_v2.gl3v.xgbtik.st15_sverka --o      Т19о: w = 0 — строки источника; w = 1 — ряд общей модели там, где он есть; число строк без общей модели
Допуск 1e-10; превышение — код возврата 1. Ячейки не пишутся.
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data

from . import st6_ostatki as O, st15_gen, st15_stages as S, store
from .consts import ANCHORS, MATRIX
from .st15_cell import assemble, blend, tree_parts

TOL = 1e-10


def _diff(a: pd.DataFrame, b: pd.DataFrame) -> tuple:
    """Максимумы |Δ| по ŷ, s²-обуч., s²-вал.; ключи строк (бумага, дата) должны совпасть."""
    if not (a["ticker"].to_numpy() == b["ticker"].to_numpy()).all() or not (pd.to_datetime(a["date"]).to_numpy() == pd.to_datetime(b["date"]).to_numpy()).all():
        raise AssertionError("строки не совпали по (бумага, дата)")
    return tuple(float(np.abs(a[c].to_numpy(dtype=float) - b[c].to_numpy(dtype=float)).max()) for c in ("yhat", "s2_tr", "s2_val"))


def _cells(ref: str, w: float, hs=S.HS) -> tuple:
    panel, cols = pd.read_parquet(MATRIX), data.feature_cols()
    worst, n = [0.0] * 4, 0
    for y in ANCHORS:
        for h in hs:
            for t in data.TICKERS:
                P = tree_parts(panel, t, h, y, cols)
                rows, res = assemble(P, w)
                d = _diff(rows, pd.read_parquet(store.paths(ref, t, h, y)[0]))
                dr = 0.0
                if ref == S.SOURCE:
                    r0 = pd.read_parquet(O.paths(ref, t, h, y)[0])
                    dr = float(np.abs(res["yhat"].to_numpy() - r0["yhat"].to_numpy()).max())
                worst = [max(a, b) for a, b in zip(worst, (*d, dr))]
                n += 1
    return worst, n


def _o() -> float:
    worst, miss, tot = 0.0, 0, 0
    for h in S.HS:
        gen = st15_gen.load(h)
        g = gen.set_index(["ticker", "date"])["lnf"]
        for y in ANCHORS:
            for t in data.TICKERS:
                src = pd.read_parquet(store.paths(S.SOURCE, t, h, y)[0])
                r0, has0 = blend(src, gen, 0.0)
                r1, has = blend(src, gen, 1.0)
                worst = max(worst, max(_diff(src, r0)))
                want = g.reindex(pd.MultiIndex.from_frame(src[["ticker", "date"]])).to_numpy()
                worst = max(worst, float(np.abs(r1["yhat"].to_numpy()[has] - want[has]).max()), float(np.abs(r1["s2_tr"].to_numpy()[has]).max()))
                tdev = (pd.to_datetime(src["tdate"]) <= pd.Timestamp("2021-12-31")).to_numpy()
                miss += int((~has & tdev).sum())
                tot += int(tdev.sum())
    print(f"Т19о: max|Δ| w=0 (строки источника) и w=1 (ряд общей модели) = {worst:.3g}; строк dev без общей модели: {miss} из {tot}")
    return worst


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--w1", action="store_true")
    g.add_argument("--w0", action="store_true")
    g.add_argument("--o", action="store_true")
    a = ap.parse_args(argv)
    S.register()
    if a.o:
        return int(_o() > TOL)
    ref, w = (S.SOURCE, 1.0) if a.w1 else (S.ZERO, 0.0)
    worst, n = _cells(ref, w)
    print(f"Т19у w={w:g} против {ref}: ячеек {n}; max|Δŷ| = {worst[0]:.3g}; max|Δs2_tr| = {worst[1]:.3g}; max|Δs2_val| = {worst[2]:.3g}; max|Δ остатков| = {worst[3]:.3g}")
    return int(max(worst) > TOL)


if __name__ == "__main__":
    sys.exit(main())
