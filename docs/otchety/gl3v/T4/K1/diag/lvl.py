"""Р8-K1, уровень после K1 (просмотр dev): F = s·F⁰ + g² (K1v), s — глобальный множитель из сетки, выбран на том же dev
(потолок «перекалибровки уровня без дней гэпа»; не ступень). Плюс: какие бумаги не лучше под K1v и вклад по годам.

  python3 -W ignore docs/otchety/gl3v/T4/K1/diag/lvl.py [--write]     (--write -> ../MECH_LVL.csv)
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import k1lib as K
import mech as M
from models_v2.gl3v.t4c5 import events as EV

S_GRID = (0.90, 0.92, 0.94, 0.96, 0.98, 1.0, 1.02)


def main(a: list) -> None:
    if any(x != "--write" for x in a):
        raise SystemExit(__doc__)
    evv, close = M.vtbr_fix(K.events_dev()), K.closes()
    rows = []
    for h in K.HS:
        for name, frames in K.all_series(h).items():
            fr, F = M.series_losses(frames)
            fr = fr.assign(date=pd.to_datetime(fr["date"]), tp=pd.to_datetime(fr["tp"]))
            g2 = EV.g2_rows(fr, evv, close)
            lb = M.loss(fr, F)
            m0 = K.m17_of(fr, lb)
            ms = {s: K.m17_of(fr, M.loss(fr, s * F, g2)) for s in S_GRID}
            mb = {s: K.m17_of(fr, M.loss(fr, s * F)) for s in S_GRID}
            sb, sk = min(mb, key=mb.get), min(ms, key=ms.get)
            lk = M.loss(fr, F, g2)
            tb = pd.Series(lb).groupby(fr["ticker"].to_numpy()).mean()
            tk = pd.Series(lk).groupby(fr["ticker"].to_numpy()).mean()
            rows.append(dict(h=h, series=name, s_best_base=sb, adv_lvl_base_pct=100 * (1 - mb[sb] / m0), s_best_K1v=sk,
                             adv_K1v_pct=100 * (1 - ms[1.0] / m0), adv_lvl_after_K1v_pct=100 * (1 - ms[sk] / ms[1.0]),
                             not_better=";".join(t for t in tb.index if not tk[t] < tb[t])))
    d = pd.DataFrame(rows)
    print(d.to_string())
    if a:
        d.to_csv(K.OUT / "MECH_LVL.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    main(sys.argv[1:])
