"""К28: python3 -m models_v2.gl3v.gibrid.krug25 [--check]."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from . import krug7_g7, metr, puti, znach
from .krug1 import CELI, GOR
from .krug25_core import KEYS, VARIANTS, original_rows, period_jobs

DOCS = puti.REPO / "docs/plany/gibrid/krug_25"
DATA = puti.REPO / "data/regen/gl3v_gibrid/krug_25"
PERIODS = ("full", "T2019", "Y2026")
YEARS = {"full": (2017, 2025), "T2019": (2019, 2019),
         "full_bez2022": (2017, 2025), "extended": (2017, 2026)}


def calculations(check):
    jobs = [(p, v, check) for v in VARIANTS for p in PERIODS]
    rows = {}
    compositions, audits = [], []
    with ProcessPoolExecutor(max_workers=3) as executor:
        for period, variant, result, composition, audit in executor.map(period_jobs, jobs):
            print(period, variant, "проверен", flush=True)
            rows.update({(variant, p, 22): df for p, df in result.items()})
            compositions.append(composition)
            audits.extend(audit)
    for h in (1, 5):
        for p in (*PERIODS, "pul2026_2017_2025"):
            df = original_rows(p, h)[KEYS + ["f"]]
            rows.update({(v, p, h): df for v in VARIANTS})
    return rows, pd.DataFrame(compositions), pd.DataFrame(audits)


def panel(rows, variant, period, h, bases):
    if period == "extended":
        data = pd.concat([rows[variant, "pul2026_2017_2025", h],
                          rows[variant, "Y2026", h]], ignore_index=True)
    else:
        source = "full" if period == "full_bez2022" else period
        data = rows[variant, source, h]
        if period == "full_bez2022":
            data = data[data["date"].dt.year != 2022]
    base = bases["T2019" if period == "T2019" else "full", h]
    if period == "extended":
        base = pd.concat([base, bases["Y2026", h]], ignore_index=True)
    result = data.merge(base, on=KEYS[:3], how="left", validate="one_to_one")
    if result["f_harj"].isna().any():
        raise ValueError("Нет ключей замороженной HAR-J")
    return result


def reports(rows):
    results, dm, contributions = [], [], []
    bases = {(p, h): krug7_g7.pan7(p, h)[KEYS[:3] + ["f_harj"]]
             for p in PERIODS for h in GOR}
    for v in VARIANTS:
        for h in GOR:
            for p, years in YEARS.items():
                data = panel(rows, v, p, h, bases)
                base = panel(rows, "G22", p, h, bases)
                m17 = metr.m17(data, "f", years)
                delta = m17 - metr.m17(base, "f", years)
                results.append(dict(pravilo=v, h=h, period=p, m17=m17,
                                    delta=delta, cel=CELI.get((p, h)),
                                    n=len(data)))
                dm.append(dict(pravilo=v, period=p, h=h,
                               **znach.protiv_harj(data, "f", h, years)))
                delta_row = metr.qlike(data["f"], data["rv"]) - metr.qlike(base["f"], base["rv"])
                contrib = data.assign(
                    delta=delta_row, year=data["date"].dt.year
                ).groupby(["year", "ticker"])["delta"].agg(["size", "sum", "mean"])
                n_paper = data.groupby("ticker")["date"].size()
                contrib["m17_delta"] = (
                    contrib["sum"] / contrib.index.get_level_values("ticker").map(n_paper) / 17
                )
                contributions.append(contrib.reset_index().assign(pravilo=v, h=h, period=p))
    groups = [r for r in dm if r["period"] != "extended"]
    ext = pd.DataFrame([r for r in dm if r["period"] == "extended"])
    for _, g in ext.groupby("pravilo"):
        ext.loc[g.index, "p2_holm3"] = znach.holm(g["p2"])
    significance = pd.concat([pd.DataFrame(znach.s_holm(groups)), ext], ignore_index=True)
    return dict(REZ=pd.DataFrame(results), ZNACH=significance,
                VKLAD=pd.concat(contributions, ignore_index=True))


def ledger(results):
    tested = results[results["pravilo"] != "G22"].rename(columns={"h": "gorizont"})
    tested = tested.assign(krug=25, kartochka="K28", nomer=range(1, len(tested) + 1),
                           pometka="проверка происхождения; разработка")
    attempts = tested[["nomer", "krug", "kartochka", "pravilo", "gorizont",
                       "period", "m17", "pometka"]]
    opened = tested[tested["period"].isin(("full", "T2019"))].copy()
    opened["vid"] = opened["pravilo"].map(
        {"G25a": "основное", "G25b": "чувствительность", "G25v": "чувствительность"}
    )
    opened["nomer"] = range(1, len(opened) + 1)
    for period in ("full", "T2019"):
        mask = opened["period"] == period
        opened[f"nakop_pary_{period}"] = (mask & ~opened.duplicated(["pravilo", "period"])).cumsum()
        opened[f"nakop_chisla_{period}"] = mask.cumsum()
    cols = ["nomer", "krug", "pravilo", "vid", "period", "gorizont",
            "nakop_pary_full", "nakop_pary_T2019", "nakop_chisla_full", "nakop_chisla_T2019"]
    return {"POPYTKI_k25": attempts, "OTKRYTIYA_k25": opened[cols]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows, compositions, audits = calculations(args.check)
    tables = reports(rows) | {"SOSTAV": compositions}
    tables |= ledger(tables["REZ"])
    if args.check:
        for name, table in tables.items():
            pd.testing.assert_frame_equal(table.reset_index(drop=True),
                                          pd.read_csv(DOCS / f"{name}.csv"),
                                          check_dtype=False, atol=1e-12, rtol=1e-12)
        for (v, p, h), df in rows.items():
            pd.testing.assert_frame_equal(df, pd.read_parquet(DATA / f"{v}_{p}_h{h}.parquet"))
        print(audits.to_string(index=False), flush=True)
    else:
        DOCS.mkdir(parents=True, exist_ok=True)
        DATA.mkdir(parents=True, exist_ok=True)
        for name, table in tables.items():
            table.to_csv(DOCS / f"{name}.csv", index=False)
        for (v, p, h), frame in rows.items():
            frame.to_parquet(DATA / f"{v}_{p}_h{h}.parquet", index=False)


if __name__ == "__main__":
    main()
