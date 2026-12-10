"""К32: абсолютное слагаемое валютного и глобального хвоста."""
from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from . import krug26_istochniki as ext, krug27 as early_eval, metr, znach
from .krug1 import GOR
from .krug24_otchet import save_frame
from .krug29_tabl import persist
from .krug29_vybor import CARD, DOC, SELECTION, freeze, predict, selection, source_hash

OUTPUT = early_eval.DATA / "krug_29"
PERIODS, KEY = early_eval.PERIODS, early_eval.KEY


def check_future(data, source, rule, params, forecast, cutoff):
    other = data.copy()
    other.loc[other["date"].gt(cutoff), "f"] *= 7
    other.loc[other["tp"].ge(cutoff), "rv"] *= 13
    as_of = cutoff - pd.Timedelta(days=2)
    revised = {
        name: values.where(values.index <= as_of, values * 7).drop(
            values.index[(values.index > as_of) & (np.arange(len(values)) % 3 == 0)])
        for name, values in source.items()
    }
    altered = ext.attach(other, ext.states(revised))
    seen = data["date"].le(cutoff)
    pd.testing.assert_frame_equal(data.loc[seen, list(ext.LAYERS)],
                                  altered.loc[seen, list(ext.LAYERS)], check_exact=True)
    if not np.array_equal(forecast[seen], predict(altered, rule, params, "f")[seen]):
        raise AssertionError(f"подмена повлияла на прогноз к {cutoff.date()}")


def evaluate(artifact, source, check):
    results = {}
    labels = ext.states(source)
    for h in GOR:
        for period in ("full", "T2019", PERIODS[3]):
            choice = artifact["periods"]["T2019" if period == "T2019" else "full"]
            data = ext.attach(early_eval.evaluation_rows(h, period), labels)
            rule, params = choice["rule"], choice["parameters"][str(h)]
            estimate = predict(data, rule, params, "f")
            if check:
                cutoffs = {
                    "full": ["2019-05-10", "2022-02-24", "2025-05-15"],
                    "T2019": ["2019-05-10"], PERIODS[3]: ["2026-01-12"],
                }
                for cutoff in pd.to_datetime(cutoffs[period]):
                    check_future(data, source, rule, params, estimate, cutoff)
            results[h, period] = data.assign(G29=estimate)
        results[h, "full_bez2022"] = results[h, "full"].loc[lambda p: p["date"].dt.year.ne(2022)]
    return results


def scores(results):
    rows, significance = [], []
    for (h, period), p in results.items():
        window = (int(p["date"].dt.year.min()), int(p["date"].dt.year.max()))
        rows.append(dict(h=h, period=period, pravilo="G29", m17=metr.m17(p, "G29", window)))
        significance.append(dict(h=h, period=period, pravilo="G29",
                                 **znach.protiv_harj(p, "G29", h, window)))
    main = [r for r in significance if r["period"] != PERIODS[3]]
    extra = [r for r in significance if r["period"] == PERIODS[3]]
    return pd.DataFrame(rows), pd.DataFrame(znach.s_holm(main) + extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--select", action="store_true")
    modes.add_argument("--check", action="store_true")
    args = parser.parse_args()
    source = ext.load()
    if args.select:
        choices = freeze(source)["periods"]
        print("Выбор записан:", {p: d["rule"] for p, d in choices.items()})
        return 0
    decision = json.loads((DOC / SELECTION).read_text())
    if (decision["card_sha256"] != hashlib.sha256(CARD.read_bytes()).hexdigest()
            or decision["source_manifest_sha256"] != source_hash()):
        raise ValueError("изменилась карточка К32 или манифест источников")
    if args.check:
        artifact, validation = selection(source)
        if artifact != decision:
            raise AssertionError("ранний выбор не воспроизвёлся")
        save_frame(validation, DOC / "VALIDACIYA.csv", True)
    elif (DOC / "REZ.csv").exists():
        raise FileExistsError("оценка уже открыта; для повтора использовать --check")
    results = evaluate(decision, source, args.check)
    persist(*scores(results), decision, args.check)
    if not args.check:
        OUTPUT.mkdir(parents=True, exist_ok=True)
    for (h, period), p in results.items():
        if period == "full_bez2022":
            continue
        df = p[KEY + ["tp", "rv"]].assign(f=p["G29"], loss=metr.qlike(p["G29"], p["rv"]))
        save_frame(df, OUTPUT / f"G29_{period}_h{h}.parquet", args.check)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
