"""К29: внешний валютный и глобальный риск поверх Г22."""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import krug24 as shared, krug26_istochniki as external, metr, znach
from .krug1 import GOR
from .krug24_otchet import save_frame
from .krug26_tabl import persist_tables

OUTPUT = shared.DATA / "krug_26"
KEY = shared.KEY
BASELINE = "G22"
FINAL = "G26"
VARIANTS = (BASELINE,) + tuple(f"G26_{layer}{k}" for layer in external.LAYERS for k in ("", "_k"))


def forecasts(rows, labels):
    p = external.attach(rows, labels).assign(G22=rows["f"])
    for layer in external.LAYERS:
        cell = p[layer]
        lagged = cell.groupby(p["ticker"]).shift(250)
        p[f"G26_{layer}"] = p["f"] * shared.multiplier(p, cell)
        p[f"G26_{layer}_k"] = p["f"] * shared.multiplier(p, lagged)
    return p


def check_future(rows, source, cutoff, result):
    altered_rows = rows.copy()
    altered_rows.loc[altered_rows["tp"].ge(cutoff), "rv"] *= 13
    altered_rows.loc[altered_rows["date"].gt(cutoff), "f"] *= 7
    as_of = cutoff - pd.Timedelta(days=2)
    altered_source = {
        name: values.where(values.index <= as_of, values * 7).drop(
            values.index[(values.index > as_of) & (np.arange(len(values)) % 3 == 0)])
        for name, values in source.items()
    }
    altered = forecasts(altered_rows, external.states(altered_source))
    mask = result["date"].le(cutoff)
    pd.testing.assert_frame_equal(
        result.loc[mask, [*external.LAYERS, *VARIANTS]],
        altered.loc[mask, [*external.LAYERS, *VARIANTS]], check_exact=True)


def load_period(h, period):
    parts = ("pul2026_2017_2025", "Y2026") if period == shared.PERIODS[3] else (period,)
    rows = []
    for part in parts:
        frame, panel = shared.source(h, part)
        rows.append(frame.merge(panel[KEY + ["f_harj"]], on=KEY, how="left", validate="one_to_one"))
    return pd.concat(rows, ignore_index=True).sort_values(KEY, ignore_index=True)


def prepare_inputs(check, source):
    labels = external.states(source)
    scored = {}
    cutoffs = {
        "full": ["2019-05-10", "2022-02-24", "2025-05-15"],
        "T2019": ["2019-05-10"],
        shared.PERIODS[3]: ["2026-01-12"],
    }
    for h in GOR:
        for period, boundaries in cutoffs.items():
            rows = load_period(h, period)
            result = forecasts(rows, labels)
            if check:
                for cutoff in pd.to_datetime(boundaries):
                    check_future(rows, source, cutoff, result)
            scored[h, period] = result
        scored[h, "full_bez2022"] = scored[h, "full"].loc[lambda p: p["date"].dt.year.ne(2022)]
    return scored


def decision(scored, score):
    decisions = []
    for layer in external.LAYERS:
        variant = f"G26_{layer}"
        active = [h for h in GOR if shared.changed(scored[h, "full"][variant], scored[h, "full"][BASELINE])]
        gains = [score[h, "full", BASELINE] - score[h, "full", variant] for h in active]
        bad_full = [h for h, gain in zip(active, gains) if gain <= 0]
        bad_test = [h for h in active if score[h, "T2019", variant] > score[h, "T2019", BASELINE] + shared.TOL]
        bad_control = [h for h in active if score[h, "full", f"{variant}_k"] < score[h, "full", BASELINE]]
        decisions.append(dict(layer=variant, active=" ".join(map(str, active)),
                              bad_full=" ".join(map(str, bad_full)), bad_test=" ".join(map(str, bad_test)),
                              bad_control=" ".join(map(str, bad_control)),
                              accepted=bool(active and not (bad_full or bad_test or bad_control)),
                              sum_gain=sum(gains)))
    winner = max((d for d in decisions if d["accepted"]), key=lambda d: d["sum_gain"],
                 default={"layer": BASELINE})["layer"]
    return winner, pd.DataFrame(decisions)


def summarize(scored):
    score, significance = {}, []
    for (h, period), p in scored.items():
        year = (int(p["date"].dt.year.min()), int(p["date"].dt.year.max()))
        for variant in VARIANTS:
            score[h, period, variant] = metr.m17(p, variant, year)
            significance.append(dict(h=h, period=period, pravilo=variant,
                                     **znach.protiv_harj(p, variant, h, year)))
    winner, decisions = decision(scored, score)
    for (h, period), p in scored.items():
        score[h, period, FINAL] = score[h, period, winner]
        p[FINAL] = p[winner].to_numpy(copy=True)
    significance += [r | {"pravilo": FINAL} for r in significance if r["pravilo"] == winner]
    main_family = [r for r in significance if r["period"] != shared.PERIODS[3]]
    extended = [r for r in significance if r["period"] == shared.PERIODS[3]]
    return score, pd.DataFrame(znach.s_holm(main_family) + extended), decisions, winner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    scored = prepare_inputs(args.check, external.load())
    persist_tables(*summarize(scored), args.check)
    if not args.check:
        OUTPUT.mkdir(parents=True, exist_ok=True)
    for (h, period), p in scored.items():
        if period == "full_bez2022":
            continue
        for variant in VARIANTS + (FINAL,):
            df = p[KEY + ["tp", "rv"]].assign(f=p[variant],
                                               loss=metr.qlike(p[variant], p["rv"]))
            save_frame(df, OUTPUT / f"{variant}_{period}_h{h}.parquet", args.check)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
