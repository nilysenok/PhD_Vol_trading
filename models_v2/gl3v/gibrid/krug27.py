"""К30: фиксированный перенос. Сначала --select, затем отдельный прогон."""
from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from . import metr, znach
from .krug1 import GOR
from .krug24_otchet import save_frame
from .krug27_tabl import persist
from .krug27_vybor import CARD, DATA, DOC, KEY, SELECTION, freeze, panel, predict, selection

OUTPUT = DATA / "krug_27"
PERIODS = ("full", "T2019", "full_bez2022", "po_03_02_2026")
CUTOFF = pd.Timestamp("2026-02-03")


def evaluation_rows(h, period):
    parts = ("pul2026_2017_2025", "Y2026") if period == PERIODS[3] else (period,)
    rows = []
    for part in parts:
        source = "full" if part == "pul2026_2017_2025" else part
        p = pd.read_parquet(DATA / "krug_25" / f"G25a_{part}_h{h}.parquet")
        f = panel(h, source, KEY + ["s_rang252", "f_harj"], [("date", "<=", CUTOFF)])
        if p["date"].max() > CUTOFF or p["tp"].max() > CUTOFF:
            raise ValueError(f"записанный ряд вне окна: {part}/h{h}")
        rows.append(p.merge(f, how="left", on=KEY, validate="one_to_one"))
    return pd.concat(rows, ignore_index=True).sort_values(KEY, ignore_index=True)


def check_future(data, rule, params, forecast, cutoff):
    other = data.copy()
    other.loc[other["date"].gt(cutoff), "f"] *= 7
    other.loc[other["date"].gt(cutoff), "s_rang252"] = 0.95
    other.loc[other["tp"].ge(cutoff), "rv"] *= 13
    seen = data["date"].le(cutoff)
    if not np.array_equal(forecast[seen], predict(other, rule, params, "f")[seen]):
        raise AssertionError(f"подмена повлияла на прогноз к {cutoff.date()}")


def evaluate(artifact, check):
    results = {}
    for h in GOR:
        for period in ("full", "T2019", PERIODS[3]):
            choice = artifact["periods"]["T2019" if period == "T2019" else "full"]
            data = evaluation_rows(h, period)
            rule, params = choice["rule"], choice["parameters"][str(h)]
            estimate = predict(data, rule, params, "f")
            if check:
                cutoffs = {
                    "full": ["2019-05-10", "2022-02-24", "2025-05-15"],
                    "T2019": ["2019-05-10"], PERIODS[3]: ["2026-01-12"],
                }
                for cutoff in pd.to_datetime(cutoffs[period]):
                    check_future(data, rule, params, estimate, cutoff)
            results[h, period] = data.assign(G27=estimate)
        results[h, "full_bez2022"] = results[h, "full"].loc[lambda p: p["date"].dt.year.ne(2022)]
    return results


def scores(results):
    rows, significance = [], []
    for (h, period), p in results.items():
        window = (int(p["date"].dt.year.min()), int(p["date"].dt.year.max()))
        rows.append(dict(h=h, period=period, pravilo="G27", m17=metr.m17(p, "G27", window)))
        significance.append(dict(h=h, period=period, pravilo="G27",
                                 **znach.protiv_harj(p, "G27", h, window)))
    main = [r for r in significance if r["period"] != PERIODS[3]]
    extra = [r for r in significance if r["period"] == PERIODS[3]]
    return pd.DataFrame(rows), pd.DataFrame(znach.s_holm(main) + extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--select", action="store_true")
    modes.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.select:
        choices = freeze()["periods"]
        print("Выбор записан:", {p: d["rule"] for p, d in choices.items()})
        return 0
    decision = json.loads((DOC / SELECTION).read_text())
    if decision["card_sha256"] != hashlib.sha256(CARD.read_bytes()).hexdigest():
        raise ValueError("изменилась карточка К30")
    if args.check:
        artifact, validation = selection()
        if artifact != decision:
            raise AssertionError("ранний выбор не воспроизвёлся")
        save_frame(validation, DOC / "VALIDACIYA.csv", True)
    elif (DOC / "REZ.csv").exists():
        raise FileExistsError("оценка уже открыта; для повтора использовать --check")
    results = evaluate(decision, args.check)
    persist(*scores(results), decision, args.check)
    if not args.check:
        OUTPUT.mkdir(parents=True, exist_ok=True)
    for (h, period), p in results.items():
        if period == "full_bez2022":
            continue
        df = p[KEY + ["tp", "rv"]].assign(f=p["G27"], loss=metr.qlike(p["G27"], p["rv"]))
        save_frame(df, OUTPUT / f"G27_{period}_h{h}.parquet", args.check)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
