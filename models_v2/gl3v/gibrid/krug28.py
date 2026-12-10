"""К31: python3 -m models_v2.gl3v.gibrid.krug28 [--check]."""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import krug7_g7, metr, puti, znach
from .krug1 import CELI, GOR
from .krug25 import YEARS, panel
from .krug28_core import (
    BASE, KEYS, PERIODS, RULES, by_outcome, event_matches, outcomes,
    prove_mutation, read_rows, rules, source_frame,
)
from .svod_reestrov import OTK_COLS, POP_COLS, novye_otkrytiya

DOCS = puti.REPO / "docs/plany/gibrid/krug_28"
DATA = puti.REPO / "data/regen/gl3v_gibrid/krug_28"
CONTROLS = tuple(f"{name}_k" for name in RULES)
VARIANTS = (BASE, *RULES, *CONTROLS)
HIST = "pul2026_2017_2025"


def predictions():
    source = {p: source_frame(p) for p in PERIODS}
    extended = pd.concat([source[HIST], source["Y2026"]], ignore_index=True)
    all_extended = rules(extended)
    preds = {p: rules(source[p]) for p in ("full", "T2019")}
    preds[HIST] = all_extended.iloc[:len(source[HIST])].reset_index(drop=True)
    preds["Y2026"] = all_extended.iloc[len(source[HIST]):].reset_index(drop=True)
    for p, cutoff in (("full", "2022-02-24"), ("T2019", "2019-05-10")):
        prove_mutation(source[p], preds[p], cutoff)
    prove_mutation(extended, all_extended, "2025-12-15")
    events = outcomes()
    hits = {p: event_matches(source[p], events) for p in PERIODS}
    matching = pd.concat([t.assign(period=p) for p, t in hits.items()], ignore_index=True)
    changes = [by_outcome(preds[p], hits[p], p) for p in PERIODS]
    changes.append(by_outcome(all_extended, pd.concat([hits[HIST], hits["Y2026"]]), "extended"))
    changes.append(by_outcome(preds["full"].loc[preds["full"]["date"].dt.year.ne(2022)],
                              hits["full"].loc[hits["full"]["date"].dt.year.ne(2022)],
                              "full_bez2022"))
    rows = {(name, p, 22): df[KEYS].assign(f=df[name]) for p, df in preds.items() for name in VARIANTS}
    for p in PERIODS:
        for h in (1, 5):
            frame = read_rows(25, BASE, p, h)
            for name in VARIANTS:
                rows[name, p, h] = frame
    return rows, preds, matching, pd.concat(changes, ignore_index=True)


def evaluate(rows):
    comparable = {(p, h): krug7_g7.pan7(p, h)[KEYS[:3] + ["f_harj"]]
                  for p in ("full", "T2019", "Y2026") for h in GOR}
    scores, tests = [], []
    for p, years in YEARS.items():
        for h in GOR:
            baseline = metr.m17(panel(rows, BASE, p, h, comparable), "f", years)
            for name in VARIANTS:
                frame = panel(rows, name, p, h, comparable)
                value = metr.m17(frame, "f", years)
                scores.append(dict(pravilo=name, period=p, h=h, m17=value,
                                   delta=value-baseline, n=len(frame), cel=CELI.get((p, h))))
                tests.append(dict(pravilo=name, period=p, h=h,
                                  **znach.protiv_harj(frame, "f", h, years)))
    table = pd.DataFrame(tests)
    for _, group in table.groupby(["pravilo", "period"]):
        table.loc[group.index, "p2_holm3"] = znach.holm(group["p2"])
    for _, group in table.loc[table["period"] != "extended"].groupby("pravilo"):
        table.loc[group.index, "p2_holm9"] = znach.holm(group["p2"])
    return pd.DataFrame(scores), table


def selection(score, preds):
    index = score.set_index(["h", "period", "pravilo"])
    decisions = []
    for name in RULES:
        a, b, control = (index.loc[(22, p, n), "delta"] for p, n in
                         (("full", name), ("T2019", name), ("full", f"{name}_k")))
        active = np.max(np.abs(preds["full"][name] / preds["full"][BASE] - 1)) > 1e-12
        reasons = []
        if not active:
            reasons.append("пуст")
        if not a < 0:
            reasons.append("full")
        if b > 1e-12:
            reasons.append("т2019")
        if control < 0:
            reasons.append("контроль")
        decisions.append(dict(pravilo=name, active=bool(active), prinyat=not reasons,
                              delta_full=a, delta_t2019=b, delta_control=control,
                              prichina=", ".join(reasons)))
    surviving = [r for r in decisions if r["prinyat"]]
    winner = min(surviving, key=lambda x: x["delta_full"])["pravilo"] if surviving else BASE
    return pd.DataFrame(decisions).assign(vybran=lambda x: x["pravilo"] == winner), winner


def ledger(scores):
    pop = scores.loc[scores["pravilo"] != BASE].reset_index(drop=True).rename(columns={"h": "gorizont"})
    pop = pop.assign(nomer=np.arange(1, len(pop) + 1), krug=28, kartochka="K31",
                     pometka="отбор по full и тесту 2019 на уровне семейств")
    opened = pop.loc[pop["period"].isin(("full", "T2019"))].copy()
    opened["vid"] = np.where(opened["pravilo"].isin(CONTROLS), "контроль", "основное")
    otk = novye_otkrytiya(opened, pd.DataFrame(columns=POP_COLS), pd.DataFrame(columns=OTK_COLS))
    return {"POPYTKI_k28": pop[POP_COLS], "OTKRYTIYA_k28": otk}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows, preds, matching, contributions = predictions()
    score, dm = evaluate(rows)
    delta = score.set_index(["period", "pravilo", "h"])["delta"]
    summed = contributions.groupby(["period", "pravilo"])["delta_m17"].sum()
    key = [(p, v) for p, v in summed.index if p in YEARS]
    np.testing.assert_allclose(summed.loc[key], [delta[p, v, 22] for p, v in key], atol=1e-12)
    decisions, winner = selection(score, preds)
    for p in PERIODS:
        for h in GOR:
            rows["G28", p, h] = rows[winner, p, h]
    tables = {"REZ": score, "ZNACH": dm, "RESHENIE": decisions,
              "EVENTS": matching, "VKLAD": contributions} | ledger(score)
    if not args.check:
        DOCS.mkdir(exist_ok=True, parents=True)
        DATA.mkdir(exist_ok=True, parents=True)
    for name, frame in tables.items():
        path = DOCS / f"{name}.csv"
        if args.check:
            saved = pd.read_csv(path, parse_dates=list(frame.select_dtypes(include="datetime").columns))
            for col in ("prichina",):
                if col in saved:
                    saved[col] = saved[col].fillna("")
            pd.testing.assert_frame_equal(saved, frame, check_dtype=False, atol=1e-12, rtol=1e-12)
        else:
            frame.to_csv(path, index=False)
    for (name, p, h), frame in rows.items():
        if name == BASE:
            continue
        path = DATA / f"{name}_{p}_h{h}.parquet"
        if args.check:
            pd.testing.assert_frame_equal(pd.read_parquet(path), frame)
        else:
            frame.to_parquet(path, index=False)
    for p, frame in preds.items():
        path = DATA / f"DR_{p}_h22.parquet"
        values = frame[KEYS + ["T", "T_k"]]
        if args.check:
            pd.testing.assert_frame_equal(pd.read_parquet(path), values)
        else:
            values.to_parquet(path, index=False)
    print(decisions.to_string(index=False))
    print("Основной ряд:", winner)


if __name__ == "__main__":
    main()
