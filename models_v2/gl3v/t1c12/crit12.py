"""T1 цикл 12: правило принятия A1 / A2 на dev (карточка, разд. 4) и контроли CL, CM, CU — общий код цикла 9 (`t1c9.c9_vars`), построение — как `t1c10.c10_ctrl`.

Принят, если: (1) (24) против J1b (снижение М17 dev ≥ 0,5 %, лет лучше ≥ 3 из 5, односторонний DM p < 0,10); (2) М17 ниже, чем у CL; (3) ниже, чем у CM своего варианта; (4) p по перестановкам CU < 0,10.
Из принятых — простейший (A2 < A1), если не более чем на TIE % хуже лучшего принятого."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.kal import evalu
from models_v2.gl3v.t1c10 import c10_ctrl as C10
from models_v2.gl3v.t1c8.c8_tables import m17_dev
from models_v2.gl3v.t1c9 import c9_vars as V

from . import spec as S

P_PERM_MAX, TIE = C10.P_PERM_MAX, evalu.TIE


def controls(base: pd.DataFrame, vs: dict) -> dict:
    """{CL, CM-v}: CL — J1b × c (КЛ3); CM-v — ln F_J1b + δ̄ варианта v."""
    return {"CL": V.cl(base)} | {f"CM-{v}": V.cm(base, var) for v, var in vs.items()}


def draws(n_dates: int, base: pd.DataFrame, vs: dict) -> pd.DataFrame:
    """Контроль CU: М17 dev при разрушенной привязке ко времени, S.N_DRAWS лагов из [LAG_MARGIN; n − LAG_MARGIN] на вариант (одни и те же лаги у всех)."""
    lg, rows = V.lags(n_dates, S.N_DRAWS, S.SEED), []
    for v, var in vs.items():
        for j, lag in enumerate(lg):
            rows.append({"variant": v, "draw": j, "lag": int(lag), "M17": m17_dev(base, V.cu(base, var, int(lag)))})
    return pd.DataFrame(rows)


def decide_rows(rows: list, dr: pd.DataFrame, order: tuple = S.VARIANTS) -> list:
    """`rows` — строки `evalu.check` с ключом `variant` (варианты, CL, CM-v) против J1b; `dr` — реализации CU. Дописывает показатели условий и выбор."""
    by = {r["variant"]: r for r in rows}
    for v in order:
        r = by[v]
        x = dr[dr["variant"] == v]["M17"].to_numpy()
        k, p = C10.p_perm(x, r["M17"])
        r |= {"M17_CL": by["CL"]["M17"], "M17_CM": by[f"CM-{v}"]["M17"], "ctrl_min": x.min(), "ctrl_median": float(np.median(x)), "ctrl_max": x.max(), "k_le": k, "p_perm": p}
        r |= {"ok24": evalu.accepted(r), "beats_CL": bool(r["M17"] < r["M17_CL"]), "beats_CM": bool(r["M17"] < r["M17_CM"]), "perm_ok": bool(p < P_PERM_MAX)}
        r["accepted"] = bool(r["ok24"] and r["beats_CL"] and r["beats_CM"] and r["perm_ok"])
    ok = {v: by[v] for v in order if by[v]["accepted"]}
    best = min((r["M17"] for r in ok.values()), default=None)
    pick = next((v for v in order if v in ok and ok[v]["M17"] <= best * (1 + TIE / 100)), None)
    for r in rows:
        r["selected"] = r["variant"] == pick
    return rows
