"""К27: синхронное и локальное движение, поверх Г22."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import krug17_a, metr, pravila_zn, puti, znach
from .krug1 import GOR

DATA = puti.REPO / "data/regen/gl3v_gibrid"
DOC = puti.REPO / "docs/plany/gibrid/krug_24"
OUTPUT = DATA / "krug_24"
KEY = ["ticker", "date"]
INPUTS = ("full", "T2019", "pul2026_2017_2025", "Y2026")
PERIODS = ("full", "T2019", "full_bez2022", "po_03_02_2026")
LAYERS = ("shv", "sn", "ls")
BASELINE = "G22"
VARIANTS = (BASELINE,) + tuple(f"G24_{s}{k}" for s in LAYERS for k in ("", "_k"))
FINAL = "G24"
TOL = 1e-12
CUTOFF = pd.Timestamp("2026-02-03")
NOTES = "отбор по full и тесту 2019 на уровне семейств"


def source(h, period):
    panel_period = "full" if period == INPUTS[2] else period
    panel_path = DATA / "panel_r7" / f"PANEL_R7_{panel_period}_h{h}.parquet"
    panel = pd.read_parquet(panel_path, columns=KEY + ["s_rang252", "s_skachok", "f_harj"])
    p = pd.read_parquet(DATA / "krug_22" / f"G22_{period}_h{h}.parquet")
    if p["date"].max() > CUTOFF or p["tp"].max() > CUTOFF or panel["date"].max() > CUTOFF:
        raise ValueError(f"выход за границу даты: {period}, h{h}")
    return p, panel


def returns(close, gaps, rows):
    z = close.merge(gaps, on=KEY, how="left", validate="one_to_one").sort_values("date")
    z["date"] = z["date"].astype(rows["date"].dtype)
    z["r"] = z.groupby("ticker")["close"].transform(pravila_zn.doxodnost)
    z["r"] = z["r"].mask(z["gap_izv"].eq(True), 0.0)
    zz = pd.merge_asof(rows[KEY].sort_values("date"), z[KEY + ["r"]], on="date", by="ticker",
                       allow_exact_matches=False)
    return rows.merge(zz, on=KEY, validate="one_to_one")


def breadth(panel, values, min_coverage=12):
    groups = values.groupby(panel["date"])
    return groups.transform("mean").where(groups.transform("count") >= min_coverage)


def classes(panel, close, gaps):
    p = returns(close, gaps, panel)
    has_rank = p["s_rang252"].notna()
    high_rank = p["s_rang252"].ge(0.9).where(has_rank)
    wide = breadth(p, high_rank)
    down = breadth(p, p["r"].lt(0).where(p["r"].notna()))
    local = wide.lt(1 / 3) & high_rank.eq(True) & p["s_skachok"].ge(0.5)
    return p.assign(
        shv=wide.ge(1 / 3).astype(float).where(wide.notna() & has_rank),
        sn=down.ge(2 / 3).astype(float).where(down.notna() & p["r"].notna()),
        ls=pd.Series(1.0, index=p.index).where(local),
    )


def multiplier(p, cell):
    dates = pd.Index(p["tp"].dropna().unique()).sort_values()
    end = dates.searchsorted(p["date"], side="left")
    start = np.maximum(0, end - 252)
    ratios = (p["rv"] / p["f"]).clip(upper=20).where(p["rv"].gt(0))
    result = np.ones(len(p))
    for label in sorted(cell.dropna().unique()):
        per_date = ratios.where(cell.eq(label)).groupby(p["tp"]).agg(["count", "sum"])
        per_date = per_date.reindex(dates, fill_value=0)
        prefix = np.vstack([np.zeros(2), np.cumsum(per_date.to_numpy(), axis=0)])
        n, total = (prefix[end] - prefix[start]).T
        active = cell.eq(label) & (n >= 170)
        result[active] = np.clip((total[active] + 170) / (n[active] + 170), 0.8, 1.5)
    return result


def prepared(rows, features):
    return rows.merge(features[KEY + ["f_harj", *LAYERS]], on=KEY, how="left",
                      validate="one_to_one").sort_values(KEY, ignore_index=True)


def forecasts(p):
    p = p.assign(G22=p["f"])
    for layer in LAYERS:
        original = p[layer]
        control = original.groupby(p["ticker"]).shift(250)
        p[f"G24_{layer}"] = p["f"] * multiplier(p, original)
        p[f"G24_{layer}_k"] = p["f"] * multiplier(p, control)
    return p


def changed(a, b):
    return bool(np.any(np.abs(a.to_numpy() / b.to_numpy() - 1) > TOL))


def decision(scored, scores):
    decisions = []
    for layer in LAYERS:
        name = f"G24_{layer}"
        active = [h for h in GOR if changed(scored[h, "full"][name], scored[h, "full"]["G22"])]
        gains = [scores[h, "full", "G22"] - scores[h, "full", name] for h in active]
        bad_full = [h for h, gain in zip(active, gains) if gain <= 0]
        bad_test = [h for h in active if scores[h, "T2019", name] > scores[h, "T2019", "G22"] + TOL]
        bad_control = [h for h in active if scores[h, "full", f"{name}_k"] < scores[h, "full", "G22"]]
        decisions.append(dict(layer=name, active=" ".join(map(str, active)),
                              bad_full=" ".join(map(str, bad_full)),
                              bad_test=" ".join(map(str, bad_test)),
                              bad_control=" ".join(map(str, bad_control)),
                              accepted=bool(active and not (bad_full or bad_test or bad_control)),
                              sum_gain=sum(gains)))
    winner = max((d for d in decisions if d["accepted"]), key=lambda d: d["sum_gain"],
                 default={"layer": "G22"})["layer"]
    return winner, pd.DataFrame(decisions)


def check_future(rows, panel, close, gaps, cutoff, full_result):
    altered_rows = rows.copy()
    altered_rows.loc[altered_rows["tp"].ge(cutoff), "rv"] *= 13
    altered_rows.loc[altered_rows["date"].gt(cutoff), "f"] *= 7
    altered_panel = panel.copy()
    altered_panel.loc[altered_panel["date"].gt(cutoff), ["s_rang252", "s_skachok"]] = 0.02
    altered_close = close.copy()
    altered_close.loc[altered_close["date"].gt(cutoff), "close"] *= 3
    altered_gaps = gaps[gaps["date"].le(cutoff)]
    altered = forecasts(prepared(altered_rows, classes(altered_panel, altered_close, altered_gaps)))
    mask = full_result["date"].le(cutoff)
    if not np.array_equal(full_result.loc[mask, list(VARIANTS)], altered.loc[mask, list(VARIANTS)]):
        raise AssertionError(f"будущее повлияло на прогноз до {cutoff.date()}")


def prepare_inputs(check):
    close = pravila_zn.zakrytiya()
    gaps = pravila_zn.dni_gap(krug17_a.kontekst17())
    h_inputs = {}
    for h in GOR:
        for period in ("full", "T2019"):
            rows, panel = source(h, period)
            result = forecasts(prepared(rows, classes(panel, close, gaps)))
            if check:
                cutoffs = ("2019-05-10", "2022-02-24", "2025-05-15") if period == "full" else ("2019-05-10",)
                for cutoff in pd.to_datetime(list(cutoffs)):
                    check_future(rows, panel, close, gaps, cutoff, result)
            h_inputs[h, period] = result
        r1, p1 = source(h, INPUTS[2])
        r2, p2 = source(h, "Y2026")
        ext_panel = pd.concat([p1, p2], ignore_index=True)
        ext_rows = pd.concat([r1, r2], ignore_index=True)
        result = forecasts(prepared(ext_rows, classes(ext_panel, close, gaps)))
        if check:
            check_future(ext_rows, ext_panel, close, gaps, pd.Timestamp("2026-01-12"), result)
        h_inputs[h, PERIODS[3]] = result
        h_inputs[h, PERIODS[2]] = h_inputs[h, "full"].loc[lambda p: p["date"].dt.year.ne(2022)]
    return h_inputs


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
    main_family = [r for r in significance if r["period"] != PERIODS[3]]
    extended = [r for r in significance if r["period"] == PERIODS[3]]
    return score, pd.DataFrame(znach.s_holm(main_family) + extended), decisions, winner


if __name__ == "__main__":
    from .krug24_otchet import main

    raise SystemExit(main())
