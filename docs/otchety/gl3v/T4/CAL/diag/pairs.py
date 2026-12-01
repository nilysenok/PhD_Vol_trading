"""Р8c-CAL: перечень Г-пар просмотра (114) для регистрации задним числом кодером → `G_PAIRS_CAL.csv`; stdout — число пар по h.

Пара = каждое число М17-сравнения, увиденное архитектором на dev до регистрации:
- `mech.py` (`MECH_CAL.csv`): механизм × {or — оракул класса, pit — PIT-слой (среднее ln), pita — PIT (отношение средних), pitn — PIT без условия известности}, где число конечно;
  HG1.pit; ALL.or, ALL.pit;
- `rob.py` (`ROB_CAL.csv`): BRKon, BRKday (формулы без параметров); срезы (годы, без 2020-03-10, без 2020-02…04) — те же пары на подмножествах, отдельных пар не дают;
- `mech.py` (`WIN_CAL.csv`): W.<механизм>.j<j>.or — оракул класса «событие на t⁺ − j», j >= 1, h5 и h22.
Id: `T4CALH{h}.G.<...>`; в столбцах — путь скрипта и sha256 скрипта (первые 16 знаков).
Запуск: python3 -W ignore docs/otchety/gl3v/T4/CAL/diag/pairs.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parent
OUT = D.parent
REL = "docs/otchety/gl3v/T4/CAL/diag/"


def sha(name: str) -> str:
    return hashlib.sha256((D / name).read_bytes()).hexdigest()[:16]


def main():
    rows = []
    mc = pd.read_csv(OUT / "MECH_CAL.csv")
    for r in mc.itertuples(index=False):
        for var, col in (("or", "orc_pct"), ("pit", "pit_pct"), ("pita", "pit_a_pct"), ("pitn", "pit_nopit_pct")):
            v = getattr(r, col)
            if pd.notna(v) and np.isfinite(v):
                rows.append(dict(id=f"T4CALH{r.h}.G.{r.mech}.{var}", h=r.h, script=REL + "mech.py", script_sha16=sha("mech.py"), value_pct=round(float(v), 4)))
    rb = pd.read_csv(OUT / "ROB_CAL.csv")
    for r in rb[(rb["row"].isin(["BRKon", "BRKday"])) & (rb["cut"] == "всё dev")].itertuples(index=False):
        rows.append(dict(id=f"T4CALH{r.h}.G.{r.row}", h=r.h, script=REL + "rob.py", script_sha16=sha("rob.py"), value_pct=round(float(r.pit_pct), 4)))
    wn = pd.read_csv(OUT / "WIN_CAL.csv")
    for r in wn[(wn["j"] >= 1) & wn["orc_pct"].notna()].itertuples(index=False):
        rows.append(dict(id=f"T4CALH{r.h}.G.W.{r.mech}.j{r.j}.or", h=r.h, script=REL + "mech.py", script_sha16=sha("mech.py"), value_pct=round(float(r.orc_pct), 4)))
    g = pd.DataFrame(rows)
    if g["id"].duplicated().any():
        raise RuntimeError("дубли id")
    g.to_csv(OUT / "G_PAIRS_CAL.csv", index=False)
    print(g.groupby("h").size().to_dict(), "всего", len(g))


if __name__ == "__main__":
    main()
