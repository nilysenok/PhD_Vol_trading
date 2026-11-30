"""Р8-K1, чувствительность к строгому прочтению Д8 (просмотр dev): K1v без событий, подтверждённых только агрегаторами
(`../INV_SOURCES.csv`, класс «только агрегаторы»), и сверка этих событий с ценой (`../INV_EVENTS_DEV.csv`).

  python3 -W ignore docs/otchety/gl3v/T4/K1/diag/strict.py [--write]     (--write -> ../MECH_STRICT.csv); сначала `inv.py --write`.
"""
from __future__ import annotations

import sys

import pandas as pd

import k1lib as K
import mech as M
from models_v2.gl3v.t4c5 import events as EV


def main(a: list) -> None:
    if any(x != "--write" for x in a):
        raise SystemExit(__doc__)
    src = pd.read_csv(K.OUT / "INV_SOURCES.csv", parse_dates=["record_date"])
    weak = src[src["src2_klass"] == "только агрегаторы"][["ticker", "record_date"]]
    chk = pd.read_csv(K.OUT / "INV_EVENTS_DEV.csv", parse_dates=["record_date"]).merge(weak, on=["ticker", "record_date"])
    print(chk[["ticker", "record_date", "gap", "dps", "g", "r_on_0", "ratio_on_g", "best_shift"]].to_string())
    evv = M.vtbr_fix(K.events_dev())
    key = set(zip(weak["ticker"], weak["record_date"]))
    evs = evv[[(t, r) not in key for t, r in zip(evv["ticker"], evv["record_date"])]].reset_index(drop=True)
    close, rows = K.closes(), []
    for h in K.HS:
        for name, frames in K.all_series(h).items():
            fr, F = M.series_losses(frames)
            fr = fr.assign(date=pd.to_datetime(fr["date"]), tp=pd.to_datetime(fr["tp"]))
            lb = M.loss(fr, F)
            m0 = K.m17_of(fr, lb)
            mv = K.m17_of(fr, M.loss(fr, F, EV.g2_rows(fr, evv, close)))
            g2s = EV.g2_rows(fr, evs, close)
            ms = K.m17_of(fr, M.loss(fr, F, g2s))
            rows.append(dict(h=h, series=name, events_all=len(evv), events_strict=len(evs), adv_K1v_pct=100 * (1 - mv / m0), adv_K1s_pct=100 * (1 - ms / m0),
                             rows_strict=int((g2s > 0).sum())))
    d = pd.DataFrame(rows)
    print(d.to_string())
    if a:
        d.to_csv(K.OUT / "MECH_STRICT.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    main(sys.argv[1:])
