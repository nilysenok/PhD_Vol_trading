"""Круг 11 (лист К11-Л1): таблица dev восьми опор без деревьев (`OPORY_K11_dev.csv/.md`): семь новых и справка `st` (круг 10).

М17 dev — штатным кодом круга 10 (`st31_dev.dev_values`: `ocenka.metrics`, окно `ocenka.DEV` — годы даты прогноза 2017–2021, цель не позже 31.12.2021; формы `ocenka.FORMS`, s² — по остаткам прошлых строк);
ничего позже 2021 года не считается и не печатается. Строки сравнения — общие: у всех восьми опор и у K14 (`p1`) значение конечно. Показаны лучшая по dev форма («luch»), «как есть» (exp) и отношения к dev HAR-J K14."""
from __future__ import annotations

import csv

import numpy as np
import pandas as pd

from . import st25_ryad as R25, st31_dev as D, st34_engine as E, st34_ryad as R
from .consts import DOC, HORIZONS

OUT = DOC / "krug_11"
REFS = E.NAMES + ("st",)
KNOWN_K = D.KNOWN_K


def table_rows(m: dict) -> list:
    rows = [["pokazatel", "h1", "h5", "h22", "sred"], ["K14 dev"] + [f"{m['p1'][h]['exp']:.4f}" for h in HORIZONS] + [""]]
    for n in REFS:
        bf = {h: D.best(m[n][h]) for h in HORIZONS}
        r_b = [bf[h][1] / m["p1"][h]["exp"] for h in HORIZONS]
        r_e = [m[n][h]["exp"] / m["p1"][h]["exp"] for h in HORIZONS]
        rows += [[f"{n} exp"] + [f"{m[n][h]['exp']:.4f}" for h in HORIZONS] + [""], [f"{n} luch"] + [f"{bf[h][1]:.4f}" for h in HORIZONS] + [""],
                 [f"{n} forma"] + [bf[h][0] for h in HORIZONS] + [""], [f"{n} / K14"] + [f"{x:.4f}" for x in r_b] + [f"{float(np.mean(r_b)):.4f}"],
                 [f"{n} exp/K14"] + [f"{x:.4f}" for x in r_e] + [f"{float(np.mean(r_e)):.4f}"]]
    return rows


def write_table(rows: list, root=OUT) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "OPORY_K11_dev.csv", "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    w = [max(len(r[i]) for r in rows) for i in range(5)]
    line = lambda r: "| " + " | ".join(c.ljust(w[i]) for i, c in enumerate(r)) + " |"  # noqa: E731
    md = ["# 8 опор без деревьев: М17 dev", "", "Цель не позже 31.12.2021; меньше — лучше.", "luch — лучшая форма, exp — как есть,", "/ K14 — отношение к HAR-J K14 (dev).", "", line(rows[0]),
          "|" + "|".join("-" * (x + 2) for x in w) + "|"]
    md += [line(r) for r in rows[1:]]
    (root / "OPORY_K11_dev.md").write_text("\n".join(md) + "\n")


def dev_table(p: pd.DataFrame) -> bool:
    series = {n: {h: R.load_opora(n, h) for h in HORIZONS} for n in REFS}
    series["p1"] = {h: R25.load_opora("p1", h) for h in HORIZONS}
    m = D.dev_values(p, series)
    rows = table_rows(m)
    write_table(rows)
    for r in rows:
        print(" | ".join(r))
    good = all(round(m["p1"][h]["exp"], 4) == KNOWN_K[h] for h in HORIZONS)
    print(f"K14 совпадает с известными dev (0,2928 / 0,3834 / 0,5216): {good}")
    return good
