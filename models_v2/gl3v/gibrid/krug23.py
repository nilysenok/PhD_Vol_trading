"""Круг 23 (К26): калибровка Г22 на последних зрелых целях."""
from __future__ import annotations

import argparse

import pandas as pd

from . import metr, puti
from .krug1 import GOR
from .krug23_kalibr import KONTROLI, SLOI, kalibrovat, proverka_budushchego
from .krug23_tabl import BASE, dm, reestry, reshenie, rez

DATA = puti.REPO / "data/regen/gl3v_gibrid"
OUT = puti.REPO / "docs/plany/gibrid/krug_23"
KEYS = ["ticker", "date", "tp"]
OLD = "pul2026_2017_2025"
RULES = (BASE,) + SLOI + KONTROLI
CUTOFF = pd.Timestamp("2026-02-03")


def load(period: str, h: int, end: pd.Timestamp) -> pd.DataFrame:
    """Узкие входы из разрешённых срезов гибрида."""
    last = pd.Timestamp("2026-02-27")
    raw = pd.read_parquet(
        DATA / f"krug_22/G22_{period}_h{h}.parquet",
        columns=KEYS + ["f", "rv"],
        filters=[("date", "<=", end), ("tp", "<=", last)],
    )
    if period == "Y2026":
        raw = raw.loc[raw["tp"] <= CUTOFF]
    source = "full" if period == OLD else period
    closed = pd.read_parquet(
        DATA / f"panel_r7/PANEL_R7_{source}_h{h}.parquet",
        columns=KEYS + ["f_harj"],
        filters=[("date", "<=", end), ("tp", "<=", last)],
    )
    return raw.merge(closed, on=KEYS, how="left", validate="one_to_one")


def panels(check: bool) -> dict:
    out = {}
    for h in GOR:
        for period, end in (("full", "2025-12-31"), ("T2019", "2019-12-31")):
            raw = load(period, h, pd.Timestamp(end))
            out[period, h] = kalibrovat(raw)
            if check:
                proverka_budushchego(raw, out[period, h])
        full = out["full", h]
        out["full_bez2022", h] = full[full["date"].dt.year != 2022]
        raw = pd.concat([load(OLD, h, pd.Timestamp("2025-12-31")),
                         load("Y2026", h, CUTOFF)], ignore_index=True)
        extended = kalibrovat(raw)
        out["do2026", h] = extended
        out[OLD, h] = extended[extended["date"].dt.year < 2026]
        out["Y2026", h] = extended[extended["date"].dt.year == 2026]
        if check:
            proverka_budushchego(raw, extended)
    return out


def write_or_check(path, df, check: bool) -> None:
    if check:
        previous = pd.read_csv(path, keep_default_na=False, na_values=[""]) if path.suffix == ".csv" else pd.read_parquet(path)
        pd.testing.assert_frame_equal(df.reset_index(drop=True), previous,
                                      check_dtype=False, atol=1e-12, rtol=1e-12)
    elif path.suffix == ".csv":
        df.to_csv(path, index=False)
    else:
        df.to_parquet(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    p = panels(args.check)
    raw_scores = rez(p, RULES)
    winner, acceptance = reshenie(raw_scores, p)
    p = {key: df.assign(G23=df[winner]) for key, df in p.items()}
    rules = RULES + ("G23",)
    scores = rez(p, rules)
    tables = {"REZ": scores, "ZNACH": dm(p, rules), "PRINYATIE": acceptance,
              **reestry(scores)}
    if not args.check:
        OUT.mkdir(exist_ok=True, parents=True)
        (DATA / "krug_23").mkdir(exist_ok=True)
    for name, table in tables.items():
        write_or_check(OUT / f"{name}.csv", table, args.check)
    for (period, h), df in p.items():
        if period == "full_bez2022":
            continue
        path = DATA / f"krug_23/PROGNOZY_{period}_h{h}.parquet"
        write_or_check(path, df, args.check)
        selected = df[KEYS + ["rv"]].assign(f=df["G23"])
        selected["loss"] = metr.qlike(selected["f"], selected["rv"])
        path = DATA / f"krug_23/G23_{period}_h{h}.parquet"
        write_or_check(path, selected, args.check)
    print(acceptance.to_string(index=False))
    print(f"Г23 = {winner}; сверка {'прошла' if args.check else 'записана'}")


if __name__ == "__main__":
    main()
