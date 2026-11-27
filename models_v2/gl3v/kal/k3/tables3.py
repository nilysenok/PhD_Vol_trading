"""Счёт Р3-KAL3: правило (24) на самом ряде простой версии; перенесённая КЛ — отдельной справочной строкой (`PROTOKOL_KAL3.md`)."""
from __future__ import annotations

import dataclasses

import pandas as pd

from .. import calc, evalu, tables
from . import spec3

TABLES3 = ("KAL3_DEV.csv", "KAL3_FULL.csv", "KAL3_FULL_TICK.csv", "KAL3_FULL_YEAR.csv", "KAL3_C.csv", "KAL3_SEL.csv", "KAL3_OSN.csv")
HARC3B = dataclasses.replace(spec3.HARC, label="HAR-C T1-C3B-HARC-F (алиас T1-C3-HARC-F)", key="T1-C3B-HARC-F")
MODE_RULE, MODE_REF = "выбор по правилу (24)", "справочно (КЛ перенесена)"


def select(rows: list) -> str:
    """Выбор КЛ по правилу (24) на строках dev САМОГО этого ряда; КЛ точной версии не используется."""
    return evalu.choose({r["variant"]: r for r in rows})


def build_cell(model: str, c, raw: list) -> tuple:
    """(строки dev, выбранный вариант, таблицы L по вариантам, ряды {(h, вариант): кадры по зёрнам}) одной ячейки."""
    R = {(c.h, "KL0"): raw} | {(c.h, v): [calc.calibrate(df, v, c) for df in raw] for v in c.variants}
    Ls = {v: evalu.pair_L(raw, R[(c.h, v)]) for v in c.variants}
    rows = [{"model": model, "h": c.h, "variant": v} | evalu.check(Ls[v], c.h, "dev") for v in c.variants]
    pick = select(rows)
    for r in rows:
        r["accepted"], r["selected"] = evalu.accepted(r), r["variant"] == pick
    return rows, pick, Ls, R


def _cells() -> list:
    """[(модель, ячейка, исходные кадры)]: три простых ряда и HAR-C h5 (алиас: файлы равны побайтно — доказано до счёта)."""
    spec3.alias_proof()
    out = [(c.model, c, spec3.load_frames3(c.key, c.h)) for c in spec3.CELLS3]
    return out + [("HARC", HARC3B, calc.load_frames(spec3.HARC.key, 5))]


def build() -> tuple:
    """(таблицы-DataFrame по имени файла, ряды новых моделей {(модель, h, вариант): кадры})."""
    acc = {k: [] for k in ("dev", "full", "tick", "year", "c", "sel", "osn")}
    series = {}
    for model, c, raw in _cells():
        rows, pick, Ls, R = build_cell(model, c, raw)
        if model != "HARC":
            series |= {(model,) + k: v for k, v in R.items()}
        f, t, y = tables._full_rows(model, c, Ls, pick)
        carried = spec3.CARRIED[model]
        for k, v in (("dev", rows), ("full", f), ("tick", t), ("year", y), ("c", tables._c_rows(model, c, R))):
            acc[k] += v
        acc["sel"].append({"model": model, "label": c.label, "h": c.h, "series": c.key, "selected": pick, "carried": carried, "same_as_carried": pick == carried,
                           "note": "по правилу dev" if pick != "KL0" else "ни один вариант не принят"})
        for mode, v in ((MODE_RULE, pick), (MODE_REF, carried)):
            acc["osn"].append({"mode": mode} | tables._osn_row(model, c, R, Ls, v))
    return {n: pd.DataFrame(acc[k]) for n, k in zip(TABLES3, acc)}, series
