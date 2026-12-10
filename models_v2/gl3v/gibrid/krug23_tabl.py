"""Решение К26, М17, DM и отдельные листы реестра."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metr, znach
from .krug1 import CELI, GOR
from .krug23_kalibr import KONTROLI, SLOI
from .svod_reestrov import OTK_COLS, POP_COLS, novye_otkrytiya

BASE = "G22"
GODY = {"full": (2017, 2025), "full_bez2022": (2017, 2025),
        "T2019": (2019, 2019), "do2026": (2017, 2026), "Y2026": (2026, 2026),
        "pul2026_2017_2025": (2017, 2025)}
TOL = 1e-12


def rez(panel: dict, rules: tuple) -> pd.DataFrame:
    rows = []
    for (period, h), df in panel.items():
        scores = {name: metr.m17(df, name, GODY[period]) for name in rules}
        for name, score in scores.items():
            cel = CELI.get((period, h), np.nan)
            rows.append(dict(period=period, h=h, pravilo=name, m17=score,
                             delta=score-scores[BASE], cel=cel, ot_celi=score-cel,
                             n=len(df)))
    return pd.DataFrame(rows)


def reshenie(table: pd.DataFrame, panels: dict) -> tuple[str, pd.DataFrame]:
    delta = table.set_index(["period", "h", "pravilo"])["delta"]
    rows = []
    for name in SLOI:
        active = []
        problems = []
        for h in GOR:
            p = panels["full", h]
            if np.max(np.abs(p[name] / p[BASE] - 1)) <= TOL:
                continue
            active.append(h)
            if delta["full", h, name] >= 0:
                problems.append(f"full h{h}")
            if delta["T2019", h, name] > TOL:
                problems.append(f"T2019 h{h}")
            if delta["full", h, f"{name}_k"] < 0:
                problems.append(f"контроль h{h}")
        gain = -sum(delta["full", h, name] for h in GOR)
        rows.append(dict(pravilo=name, prinyat=bool(active) and not problems,
                         aktivnye=",".join(map(str, active)), prichina=", ".join(problems),
                         vyigrysh_full=gain))
    decision = pd.DataFrame(rows)
    passed = decision[decision["prinyat"]]
    return (BASE if passed.empty else passed.loc[passed["vyigrysh_full"].idxmax(), "pravilo"]), decision


def dm(panel: dict, rules: tuple) -> pd.DataFrame:
    rows = []
    for (period, h), df in panel.items():
        if period not in ("full", "full_bez2022", "T2019", "do2026"):
            continue
        if df["f_harj"].isna().any():
            raise ValueError(f"HAR-J отсутствует на части строк {period} h{h}")
        for name in rules:
            rows.append(dict(pravilo=name, period=period, h=h,
                             **znach.protiv_harj(df, name, h, god=GODY[period])))
    table = pd.DataFrame(rows)
    table["p2_holm3"] = np.nan
    table["p2_holm9"] = np.nan
    for _, g in table.groupby(["pravilo", "period"]):
        table.loc[g.index, "p2_holm3"] = znach.holm(g["p2"])
    for _, g in table[table["period"] != "do2026"].groupby("pravilo"):
        table.loc[g.index, "p2_holm9"] = znach.holm(g["p2"])
    return table


def reestry(table: pd.DataFrame) -> dict:
    scores = table.loc[table["pravilo"] != BASE].reset_index(drop=True)
    pop = scores.rename(columns={"h": "gorizont"}).assign(
        nomer=np.arange(1, len(scores) + 1), krug=23, kartochka="K26",
        pometka="отбор по full и тесту 2019 на уровне семейств",
    )
    opened = pop.loc[pop["period"].isin(("full", "T2019"))].copy()
    opened["vid"] = np.where(opened["pravilo"].isin(KONTROLI), "контроль", "основное")
    prior = pd.DataFrame(columns=POP_COLS)
    previous = pd.DataFrame(columns=OTK_COLS)
    otk = novye_otkrytiya(opened, prior, previous)
    return {"POPYTKI_k23": pop[POP_COLS], "OTKRYTIYA_k23": otk}
